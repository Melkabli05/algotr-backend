"""Offline research candidates only. No broker, order, or model-promotion interfaces."""

import hashlib
from importlib.metadata import version

import numpy as np
import pandas as pd

PANEL_MODELS = ("elastic-net", "lightgbm", "lightgbm-quantiles", "lambdamart", "catboost")
FEATURE_PREFIX = "feature_"


def timestamps(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    frame = frame.copy()
    for col in columns:
        # Naive timestamps cannot establish when a feature or label became available.
        if not frame[col].astype(str).str.contains(r"(?:Z|[+-]\d\d:\d\d)$", regex=True).all():
            raise ValueError(f"{col} requires explicit UTC offsets")
        frame[col] = pd.to_datetime(frame[col], utc=True, errors="raise", format="mixed")
        if frame[col].isna().any():
            raise ValueError(f"{col} contains missing timestamps")
    return frame


def validate_panel(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    columns = ("decision_at", "feature_available_at", "label_available_at")
    frame = timestamps(raw, columns)
    features = sorted(c for c in frame if c.startswith(FEATURE_PREFIX) and c not in columns)
    if not features:
        raise ValueError("Provide at least one feature_ column")
    if frame["symbol"].isna().any() or frame.duplicated(["decision_at", "symbol"]).any():
        raise ValueError("Missing or duplicate decision/symbol keys")
    if not pd.api.types.is_bool_dtype(frame["eligible"]) or frame["eligible"].isna().any():
        raise ValueError("eligible must be a point-in-time boolean")
    if (frame["feature_available_at"] > frame["decision_at"]).any():
        raise ValueError("Feature becomes available after decision")
    if (frame["label_available_at"] <= frame["decision_at"]).any():
        raise ValueError("Label must become available strictly after decision")
    frame = frame.loc[frame["eligible"]].copy()
    frame[features] = frame[features].apply(pd.to_numeric, errors="raise")
    frame["forward_excess_return"] = pd.to_numeric(frame["forward_excess_return"], errors="raise")
    if not np.isfinite(frame["forward_excess_return"]).all():
        raise ValueError("Non-finite or missing realised labels")
    if np.isinf(frame[features].to_numpy(dtype=float)).any():
        raise ValueError("Infinite features")
    frame = frame.sort_values(["decision_at", "symbol"]).reset_index(drop=True)
    return frame, features


def folds(frame: pd.DataFrame, since: str, lookback_days: int, embargo_days: int):
    """Monthly forward test blocks; every training label must be resolved before the embargo."""
    start = pd.Timestamp(since, tz="UTC")
    decisions = frame["decision_at"]
    months = decisions[decisions >= start].dt.strftime("%Y-%m")
    for month in months.unique():
        test = frame.loc[(decisions >= start) & (decisions.dt.strftime("%Y-%m") == month)]
        origin = test["decision_at"].min()
        cutoff = origin - pd.Timedelta(days=embargo_days)
        train = frame.loc[
            (decisions >= origin - pd.Timedelta(days=lookback_days))
            & (decisions < cutoff)
            & (frame["label_available_at"] < cutoff)
        ]
        if len(train) >= 100 and train["decision_at"].nunique() >= 20:
            yield train, test


def new_model(name: str, seed: int, quantile: float = 0.5):
    if name == "elastic-net":
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import ElasticNet
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=5000, random_state=seed),
        )
    if name in ("lightgbm", "lambdamart", "lightgbm-quantiles"):
        from lightgbm import LGBMRanker, LGBMRegressor

        settings = {
            "n_estimators": 100,
            "learning_rate": 0.05,
            "num_leaves": 15,
            "max_depth": 4,
            "min_child_samples": 20,
            "random_state": seed,
            "n_jobs": 1,
            "verbosity": -1,
            "deterministic": True,
            "force_col_wise": True,
        }
        if name == "lambdamart":
            return LGBMRanker(objective="lambdarank", **settings)
        if name == "lightgbm-quantiles":
            return LGBMRegressor(objective="quantile", alpha=quantile, **settings)
        return LGBMRegressor(objective="regression", **settings)
    if name == "catboost":
        from catboost import CatBoostRegressor

        return CatBoostRegressor(
            iterations=100,
            depth=4,
            learning_rate=0.05,
            random_seed=seed,
            thread_count=1,
            verbose=False,
            allow_writing_files=False,
        )
    raise ValueError(f"Unknown panel model: {name}")


def fit_panel(model, name: str, train: pd.DataFrame, features: list[str]) -> None:
    labels = train["forward_excess_return"]
    if name == "lambdamart":
        grouped = train.groupby("decision_at", sort=False)
        # Relevance labels are cross-sectional realised-return quintiles, not price forecasts.
        relevance = grouped["forward_excess_return"].rank(pct=True, method="average") * 5 - 1e-9
        model.fit(train[features], relevance.astype(int), group=grouped.size().tolist())
    else:
        model.fit(train[features], labels)


def ranking_metrics(frame: pd.DataFrame, regression: bool) -> dict:
    ics = []
    for _, day in frame.groupby("decision_at"):
        if (
            len(day) >= 3
            and day["score"].nunique() > 1
            and day["forward_excess_return"].nunique() > 1
        ):
            ics.append(float(day["score"].corr(day["forward_excess_return"], method="spearman")))
    error = frame["score"] - frame["forward_excess_return"]
    return {
        "rows": len(frame),
        "decisions": int(frame["decision_at"].nunique()),
        "rank_ic_days": len(ics),
        "mean_rank_ic": float(np.mean(ics)) if ics else None,
        "mae": float(error.abs().mean()) if regression else None,
        "zero_forecast_mae": float(frame["forward_excess_return"].abs().mean())
        if regression
        else None,
    }


def panel(job: dict) -> dict:
    params = job["params"]
    name = params["model"]
    frame, features = validate_panel(pd.read_csv(job["files"]["data"]))
    if name not in PANEL_MODELS:
        raise ValueError("Unsupported panel model")
    predictions, windows = [], []
    for train, test in folds(
        frame, params["since"], params["lookback_days"], params["embargo_days"]
    ):
        quantiles = (0.1, 0.5, 0.9) if name == "lightgbm-quantiles" else (0.5,)
        outputs = {}
        for quantile in quantiles:
            model = new_model(name, params["seed"], quantile)
            fit_panel(model, name, train, features)
            scores = np.asarray(model.predict(test[features]), dtype=float)
            if not np.isfinite(scores).all():
                raise ValueError("Non-finite predictions")
            outputs[f"p{int(quantile * 100)}"] = scores
        columns = ["decision_at", "symbol", "forward_excess_return"]
        if "feature_return_21" in features:
            columns.append("feature_return_21")
        predicted = test[columns].assign(score=outputs["p50"])
        if name == "lightgbm-quantiles":
            predicted = predicted.assign(**outputs)
        predictions.append(predicted)
        windows.append(
            {
                "train_rows": len(train),
                "latest_training_label": train["label_available_at"].max().isoformat(),
                "first_test_decision": test["decision_at"].min().isoformat(),
                "test_rows": len(test),
            }
        )
    if not predictions:
        raise ValueError(
            "Blocked by data: no monthly fold has 100 resolved training rows / 20 decisions"
        )
    result = pd.concat(predictions, ignore_index=True)
    package = {
        "elastic-net": "scikit-learn",
        "lightgbm": "lightgbm",
        "lightgbm-quantiles": "lightgbm",
        "lambdamart": "lightgbm",
        "catboost": "catboost",
    }[name]
    metrics = ranking_metrics(result, name != "lambdamart")
    scored = result[["decision_at", "symbol", "forward_excess_return"]].sort_values(
        ["decision_at", "symbol"]
    )
    metrics["scored_sample_sha256"] = hashlib.sha256(
        scored.to_csv(index=False).encode()
    ).hexdigest()
    if "feature_return_21" in result:
        # Report the model and momentum comparator on identical, observable rows.
        matched = result.loc[result["feature_return_21"].notna()]
        if not matched.empty:
            metrics["matched_momentum_comparison"] = {
                "model": ranking_metrics(matched, name != "lambdamart"),
                "momentum": ranking_metrics(
                    matched.assign(score=matched["feature_return_21"]), False
                ),
            }
    if name == "lightgbm-quantiles":
        actual = result["forward_excess_return"]
        crossed = (result["p10"] > result["p50"]) | (result["p50"] > result["p90"])
        metrics["crossed_quantile_rate"] = float(crossed.mean())
        # Crossings are failures, not silently sorted into apparently valid intervals.
        metrics["interval_80_coverage"] = float(
            (~crossed & actual.between(result["p10"], result["p90"])).mean()
        )
        metrics["pinball_loss"] = {
            col: float(
                np.maximum(q * (actual - result[col]), (q - 1) * (actual - result[col])).mean()
            )
            for q, col in ((0.1, "p10"), (0.5, "p50"), (0.9, "p90"))
        }
    return {
        "model": name,
        "package_version": version(package),
        "features": features,
        "windows": windows,
        "metrics": metrics,
        "predictions": result.assign(
            decision_at=result["decision_at"].map(lambda x: x.isoformat())
        ).to_dict("records"),
        "trading_eligible": False,
    }


def close_panel(raw: pd.DataFrame) -> pd.DataFrame:
    if raw["date"].isna().any() or raw["tic"].isna().any() or raw.duplicated(["date", "tic"]).any():
        raise ValueError("Missing or duplicate date/ticker keys")
    raw = raw.copy()
    raw["date"] = pd.to_datetime(raw["date"], format="%Y-%m-%d", errors="raise")
    raw["close"] = pd.to_numeric(raw["close"], errors="raise")
    closes = raw.pivot(index="date", columns="tic", values="close").sort_index()
    if not np.isfinite(closes.to_numpy()).all() or (closes <= 0).any().any():
        raise ValueError(
            "Forecast input must contain aligned, positive adjusted closes; no infilling"
        )
    return closes


def forecast_model(name: str, path: str):
    """Load operator-supplied, hash-verified weights without fetching anything."""
    if name.startswith("chronos-3-"):
        from chronos import Chronos3Pipeline

        pipeline = Chronos3Pipeline.from_pretrained(
            path, device_map="cpu", local_files_only=True, use_safetensors=True
        )

        def predict(values, horizon):
            import torch

            quantiles, _ = pipeline.predict_quantiles(
                [torch.tensor(values, dtype=torch.float32)],
                prediction_length=horizon,
                quantile_levels=[0.1, 0.5, 0.9],
            )
            return np.asarray(quantiles[0][0].detach().cpu())[:horizon]

        return predict
    if name == "timesfm-2.5":
        import torch
        from transformers import TimesFm2_5ModelForPrediction

        model = TimesFm2_5ModelForPrediction.from_pretrained(
            path, local_files_only=True, use_safetensors=True
        ).eval()

        def predict(values, horizon):
            with torch.inference_mode():
                outputs = model(past_values=[torch.tensor(values, dtype=torch.float32)])
            # TimesFM's full forecasts use the first channel for the point forecast,
            # then quantiles 0.1 ... 0.9. Only these three quantiles are used.
            return outputs.full_predictions[0, :horizon, [1, 5, 9]].detach().cpu().numpy()

        return predict
    raise ValueError(f"Unsupported forecasting model: {name}")


def forecast(job: dict, load=forecast_model) -> dict:
    params = job["params"]
    closes = close_panel(pd.read_csv(job["files"]["data"]))
    since = pd.Timestamp(params["since"])
    cutoff = pd.Timestamp(params["artifact_cutoff"])
    if since <= cutoff:
        raise ValueError("Evaluation must begin strictly after the declared artifact cutoff")
    horizon, context = params["horizon"], params["context"]
    origins = [
        origin
        for origin in range(context - 1, len(closes) - horizon, horizon)
        if closes.index[origin] >= since
    ]
    if not origins:
        raise ValueError("Blocked by data: no completed post-cutoff forecast horizons")
    predictions = []
    predict = load(params["model"], params["model_path"])
    for origin in origins:
        for symbol in closes.columns:
            values = closes[symbol].iloc[origin - context + 1 : origin + 1].to_numpy()
            quantiles = np.asarray(predict(values, horizon), dtype=float)
            if quantiles.shape != (horizon, 3) or not np.isfinite(quantiles).all():
                raise ValueError("Forecast adapter returned malformed quantiles")
            low, median, high = quantiles[-1] / values[-1] - 1
            if not low <= median <= high:
                raise ValueError("Crossed prediction quantiles")
            actual = closes[symbol].iloc[origin + horizon] / values[-1] - 1
            predictions.append(
                {
                    "date": closes.index[origin].date().isoformat(),
                    "symbol": str(symbol),
                    "label_date": closes.index[origin + horizon].date().isoformat(),
                    "p10": float(low),
                    "p50": float(median),
                    "p90": float(high),
                    "actual": float(actual),
                }
            )
    if not predictions:
        raise ValueError("Blocked by data: no completed post-cutoff forecast horizons")
    result = pd.DataFrame(predictions)
    loss = {}
    for q, col in ((0.1, "p10"), (0.5, "p50"), (0.9, "p90")):
        error = result["actual"] - result[col]
        loss[col] = float(np.maximum(q * error, (q - 1) * error).mean())
    return {
        "model": params["model"],
        "horizon": horizon,
        "predictions": predictions,
        "metrics": {
            "rows": len(result),
            "mae": float((result["actual"] - result["p50"]).abs().mean()),
            "zero_return_mae": float(result["actual"].abs().mean()),
            "interval_80_coverage": float(
                result["actual"].between(result["p10"], result["p90"]).mean()
            ),
            "pinball_loss": loss,
        },
        "trading_eligible": False,
    }


EVENTS = (
    "earnings_beat",
    "earnings_miss",
    "guidance_raise",
    "guidance_cut",
    "offering",
    "legal_regulatory",
    "merger_acquisition",
    "bankruptcy_distress",
    "other",
)


def event_split(raw: pd.DataFrame, since: str, cutoff: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = timestamps(raw, ("published_at", "label_available_at"))
    if frame["event_id"].isna().any() or frame["event_id"].duplicated().any():
        raise ValueError("Missing or duplicate event IDs")
    if frame["text"].isna().any() or (frame["text"].str.strip() == "").any():
        raise ValueError("Missing event text")
    if not frame["label"].isin(EVENTS).all():
        raise ValueError("Unsupported event label")
    if (frame["label_available_at"] < frame["published_at"]).any():
        raise ValueError("Event label precedes publication")
    start = pd.Timestamp(since, tz="UTC")
    release = pd.Timestamp(cutoff, tz="UTC") + pd.Timedelta(days=1)
    if start < release:
        raise ValueError("Test period must follow base model cutoff")
    # Use only texts published after the base model cutoff even for fine-tuning.
    frame = frame.sort_values("published_at").assign(
        normalized=frame["text"].str.strip().str.casefold()
    )
    frame = frame.drop_duplicates("normalized", keep="first")
    train = frame.loc[
        (frame["published_at"] >= release)
        & (frame["published_at"] < start)
        & (frame["label_available_at"] < start)
    ]
    test = frame.loc[frame["published_at"] >= start]
    train_text = set(train["text"].str.strip().str.casefold())
    test = test.loc[~test["text"].str.strip().str.casefold().isin(train_text)]
    if len(train) < 100 or len(test) < 20 or train["label"].nunique() < 2:
        raise ValueError(
            "Blocked by data: at least 100 labelled train and 20 distinct test events required"
        )
    return train, test


def events(job: dict) -> dict:
    import torch
    from sklearn.metrics import accuracy_score, f1_score
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    params = job["params"]
    if not params.get("training_data_license"):
        raise ValueError("Training data licensing must be explicitly documented")
    train, test = event_split(
        pd.read_csv(job["files"]["data"]),
        params["since"],
        params["artifact_cutoff"],
    )
    torch.manual_seed(params["seed"])
    labels = sorted(train["label"].unique())
    tokenizer = AutoTokenizer.from_pretrained(params["model_path"], local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        params["model_path"],
        local_files_only=True,
        use_safetensors=True,
        num_labels=len(labels),
        id2label=dict(enumerate(labels)),
        label2id={label: i for i, label in enumerate(labels)},
    )
    if model.config.model_type != "modernbert":
        raise ValueError("Expected ModernBERT base architecture")
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    model.train()
    for start in range(0, len(train), 8):
        batch = train.iloc[start : start + 8]
        inputs = tokenizer(
            batch["text"].tolist(),
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        targets = torch.tensor([labels.index(label) for label in batch["label"]])
        optimizer.zero_grad()
        model(**inputs, labels=targets).loss.backward()
        optimizer.step()
    actual, predicted, predictions = [], [], []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(test), 8):
            batch = test.iloc[start : start + 8]
            inputs = tokenizer(
                batch["text"].tolist(),
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            probs = model(**inputs).logits.softmax(-1).cpu().numpy()
            chosen = [labels[i] for i in probs.argmax(axis=1)]
            actual.extend(batch["label"].tolist())
            predicted.extend(chosen)
            predictions.extend(
                {"event_id": str(event_id), "label": label, "confidence": float(conf)}
                for event_id, label, conf in zip(
                    batch["event_id"], chosen, probs.max(axis=1), strict=True
                )
            )
    majority = train["label"].mode().iloc[0]
    return {
        "model": params["model"],
        "package_version": version("transformers"),
        "labels": labels,
        "predictions": predictions,
        "train_rows": len(train),
        "test_rows": len(test),
        "metrics": {
            "accuracy": float(accuracy_score(actual, predicted)),
            "macro_f1": float(f1_score(actual, predicted, average="macro", zero_division=0)),
            "majority_accuracy": float(accuracy_score(actual, [majority] * len(actual))),
        },
        "trading_eligible": False,
    }


def causal_prices(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    closes = close_panel(raw)
    moves = closes.pct_change()
    features = pd.concat(
        {
            **{f"return_{n}": closes.pct_change(n) for n in (1, 5, 20, 60)},
            "vol_20": moves.rolling(20).std(),
            "trend_60": closes / closes.rolling(60).mean() - 1,
        },
        axis=1,
    ).dropna()
    return features, moves.loc[features.index]


def recurrent_rollout(agent, features, moves, cost, held):
    from weights_env import WeightsEnv

    env = WeightsEnv(features, moves, cost, initial=held)
    observation, _ = env.reset()
    state, first, done = None, np.array([True]), False
    nets, weights = [], []
    while not done:
        action, state = agent.predict(
            observation, state=state, episode_start=first, deterministic=True
        )
        observation, _, done, _, info = env.step(action)
        first = np.array([done])
        nets.append(info["net"])
        weights.append(info["weights"].tolist())
    return nets, weights, env.held


def recurrent(job: dict) -> dict:
    from sb3_contrib import RecurrentPPO
    from weights_env import WeightsEnv

    params = job["params"]
    features, moves = causal_prices(pd.read_csv(job["files"]["data"]))
    if moves.shape[1] < 2:
        raise ValueError("At least two aligned assets required")
    cost = params["cost_bps"] / 10000
    days = features.index
    test_days = days[days >= pd.Timestamp(params["since"])]
    starts = [
        int(days.searchsorted(day)) for day in test_days[~test_days.to_period("M").duplicated()]
    ]
    held = np.eye(moves.shape[1] + 1)[-1]
    dates, returns, weights = [], [], []
    for start, end in zip(starts, [*starts[1:], len(days)] if starts else [], strict=True):
        stop = int(days.searchsorted(days[start] - pd.Timedelta(days=params["embargo_days"])))
        first = int(days.searchsorted(days[start] - pd.Timedelta(days=params["lookback_days"])))
        if stop - first < 252 or start == 0:
            continue
        train = features.iloc[first:stop]
        mean, std = train.mean(), train.std().replace(0, 1)
        standardized = (train - mean) / std
        env = WeightsEnv(
            standardized.to_numpy(),
            moves.iloc[first:stop].to_numpy(),
            cost,
            episode_days=252,
        )
        agent = RecurrentPPO(
            "MlpLstmPolicy",
            env,
            seed=params["seed"],
            device="cpu",
            verbose=0,
            n_steps=512,
            batch_size=64,
        )
        agent.learn(total_timesteps=params["timesteps"])
        block = slice(start - 1, end)
        net, chosen, held = recurrent_rollout(
            agent,
            ((features.iloc[block] - mean) / std).to_numpy(),
            moves.iloc[block].to_numpy(),
            cost,
            held,
        )
        dates.extend(days[start:end].strftime("%Y-%m-%d"))
        returns.extend(net)
        weights.extend(chosen)
    if not returns:
        raise ValueError("Blocked by data: no fold has 252 training sessions")
    return {
        "model": params["model"],
        "package_version": version("sb3-contrib"),
        "dates": dates,
        "returns": returns,
        "weights": weights,
        "assets": list(moves.columns),
        "metrics": {
            "sessions": len(returns),
            "net_return": float(np.prod(1 + np.asarray(returns)) - 1),
        },
        "trading_eligible": False,
    }


def ensemble(job: dict) -> dict:
    """Full-information fixed-share on precomputed net strategy returns, not executable P&L."""
    frame = pd.read_csv(job["files"]["data"])
    if frame["date"].duplicated().any():
        raise ValueError("Duplicate return dates")
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="raise")
    frame = frame.set_index("date").sort_index()
    frame = frame.loc[frame.index >= pd.Timestamp(job["params"]["since"])]
    values = frame.to_numpy(dtype=float)
    if (
        values.shape[0] < 30
        or values.shape[1] < 2
        or not np.isfinite(values).all()
        or (values <= -1).any()
    ):
        raise ValueError(
            "Require 30 aligned sessions and at least two finite net strategy-return columns"
        )
    weights = np.full(values.shape[1], 1 / values.shape[1])
    nets, equal, allocations = [], [], []
    for row in values:
        allocations.append(weights.tolist())
        nets.append(float(weights @ row))
        equal.append(float(row.mean()))
        # Update after the realised return. Small fixed share avoids permanent lockout.
        reward = np.clip(row, -0.1, 0.1)
        updated = weights * np.exp(5.0 * reward)
        weights = 0.95 * updated / updated.sum() + 0.05 / len(weights)
    return {
        "model": "fixed-share",
        "dates": frame.index.strftime("%Y-%m-%d").tolist(),
        "strategies": list(frame.columns),
        "weights": allocations,
        "returns": nets,
        "equal_returns": equal,
        "metrics": {
            "sessions": len(nets),
            "hypothetical_net_return": float(np.prod(1 + np.asarray(nets)) - 1),
            "equal_hypothetical_net_return": float(np.prod(1 + np.asarray(equal)) - 1),
        },
        "note": "Net strategy returns; blend-level trading costs are not modelled.",
        "trading_eligible": False,
    }
