"""Research-only, point-in-time panel construction from licensed historical inputs."""

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.quant import regime_engine


@dataclass(frozen=True)
class Panel:
    frame: pd.DataFrame
    manifest: dict[str, object]


def _timestamps(frame: pd.DataFrame, names: tuple[str, ...]) -> pd.DataFrame:
    frame = frame.copy()
    for name in names:
        if not frame[name].astype(str).str.contains(r"(?:Z|[+-]\d\d:\d\d)$").all():
            raise ValueError(f"{name} requires explicit UTC offsets")
        frame[name] = pd.to_datetime(frame[name], utc=True, format="mixed", errors="raise")
        if frame[name].isna().any():
            raise ValueError(f"Missing {name}")
    return frame


def _unique(frame: pd.DataFrame, keys: list[str]) -> None:
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError(f"Missing or duplicate keys: {keys}")


def _hash(frame: pd.DataFrame) -> str:
    return hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()


def build_panel(
    bars: pd.DataFrame,
    membership: pd.DataFrame,
    *,
    benchmark: str,
    horizon: int,
    provenance: str,
    fundamentals: pd.DataFrame | None = None,
    fundamental_ttl_days: int = 450,
    regime_features: bool = False,
) -> Panel:
    """One row per historically eligible security/decision; never drop missing labels.

    The benchmark defines the exchange session calendar. Prices must be comparable
    point-in-time total-return prices, including corporate actions and delisting outcomes.
    The caller must supply complete dated eligibility snapshots, not today's constituents.
    """
    if horizon not in (1, 5, 21) or not provenance.strip() or fundamental_ttl_days < 1:
        raise ValueError("Invalid horizon, provenance or feature TTL")
    hashes = {"bars": _hash(bars), "membership": _hash(membership)}
    bars = _timestamps(bars, ("open_at", "close_at", "available_at"))
    membership = _timestamps(membership, ("decision_at", "available_at"))
    _unique(bars, ["security_id", "open_at"])
    _unique(membership, ["decision_at", "security_id"])
    if (
        not pd.api.types.is_bool_dtype(membership["eligible"])
        or membership["eligible"].isna().any()
        or (membership["available_at"] > membership["decision_at"]).any()
        or (bars["open_at"] >= bars["close_at"]).any()
        or (bars["close_at"] > bars["available_at"]).any()
    ):
        raise ValueError("Invalid eligibility or bar availability")
    for col in ("open", "close", "volume"):
        bars[col] = pd.to_numeric(bars[col], errors="raise")
        if not np.isfinite(bars[col]).all():
            raise ValueError(f"Nonfinite {col}")
    if (bars[["open", "close"]] <= 0).any().any() or (bars["volume"] < 0).any():
        raise ValueError("Invalid prices or volume")
    market = bars.loc[bars["security_id"] == benchmark].sort_values("open_at")
    if market.empty:
        raise ValueError("Blocked by data: missing benchmark calendar")
    calendar = pd.DatetimeIndex(market["open_at"])
    if (market["close_at"].iloc[:-1].to_numpy() >= calendar[1:].to_numpy()).any():
        raise ValueError("Overlapping benchmark sessions")
    if not bars["open_at"].isin(calendar).all():
        raise ValueError("Bars outside benchmark calendar")
    closes = market.set_index("open_at")["close_at"]
    if not bars["close_at"].eq(bars["open_at"].map(closes)).all():
        raise ValueError("Bar close differs from benchmark session")
    by_security = {
        key: group.set_index("open_at").reindex(calendar)
        for key, group in bars.groupby("security_id")
    }
    index = market.set_index("open_at")
    fundamental_groups = {}
    feature_names: list[str] = []
    if fundamentals is not None:
        hashes["fundamentals"] = _hash(fundamentals)
        fundamentals = _timestamps(fundamentals, ("available_at",))
        _unique(fundamentals, ["security_id", "available_at"])
        if "observation_date" in fundamentals:
            fundamentals["observation_date"] = pd.to_datetime(
                fundamentals["observation_date"], utc=True, format="mixed", errors="raise"
            )
            if (
                fundamentals["observation_date"].isna().any()
                or (fundamentals["observation_date"] > fundamentals["available_at"]).any()
            ):
                raise ValueError("Invalid fundamental observation dates")
        feature_names = sorted(c for c in fundamentals if c.startswith("feature_fund_"))
        if not feature_names:
            raise ValueError("Fundamentals need feature_fund_ columns")
        fundamentals[feature_names] = fundamentals[feature_names].apply(
            pd.to_numeric, errors="raise"
        )
        if np.isinf(fundamentals[feature_names].to_numpy(dtype=float)).any():
            raise ValueError("Infinite fundamental features")
        fundamental_groups = {
            key: group.sort_values("available_at").set_index("available_at")
            for key, group in fundamentals.groupby("security_id")
        }

    rows = []
    for decision, snapshot in membership.groupby("decision_at", sort=True):
        entry = int(calendar.searchsorted(decision, side="right"))
        exit_ = entry + horizon
        if entry == 0 or exit_ >= len(calendar):
            raise ValueError("Blocked by data: incomplete entry/exit calendar")
        if index.iloc[entry - 1]["available_at"] > decision:
            raise ValueError("Decision precedes benchmark close availability")
        market_history = index.iloc[:entry]
        market_history = market_history.loc[market_history["available_at"] <= decision]
        market_return = index.iloc[exit_]["open"] / index.iloc[entry]["open"] - 1
        regime_columns: dict[str, float] = {}
        if regime_features:
            regime_columns = dict.fromkeys(
                (
                    "feature_regime_trending",
                    "feature_regime_ranging",
                    "feature_regime_volatile",
                    "feature_regime_uncertainty",
                    "feature_regime_trend",
                    "feature_regime_volatility_percentile",
                ),
                float("nan"),
            )
            # Reuse the causal production research engine, but only on the benchmark
            # history available at this decision. Do not compress missing sessions.
            history_slice = market_history["close"].reindex(calendar[:entry]).iloc[-252:]
            if len(history_slice) >= regime_engine.MIN_HMM_OBS and history_slice.notna().all():
                regime = regime_engine.detect_regime(history_slice)
                regime_columns.update(
                    {
                        f"feature_regime_{name}": float(probability)
                        for name, probability in regime.probabilities.items()
                    }
                )
                regime_columns.update(
                    {
                        "feature_regime_uncertainty": regime.uncertainty,
                        "feature_regime_trend": regime.trend_strength,
                        "feature_regime_volatility_percentile": regime.volatility_percentile,
                    }
                )
        for member in snapshot.loc[snapshot["eligible"]].itertuples(index=False):
            security = member.security_id
            series = by_security.get(security)
            if series is None:
                raise ValueError(f"Blocked by data: no bars for {security}")
            label_bars = series.iloc[[entry, exit_]]
            if label_bars["open"].isna().any():
                raise ValueError(f"Blocked by data: unresolved label for {security} at {decision}")
            history = series.iloc[:entry].copy()
            history.loc[history["available_at"] > decision, ["close", "volume"]] = np.nan
            if pd.isna(history.iloc[-1]["close"]):
                raise ValueError(f"Blocked by data: missing current close for {security}")
            close = history["close"]
            returns = close.pct_change(fill_method=None)
            # Full contiguous windows; gaps and pre-listing history remain missing.
            row = {
                "decision_at": decision,
                "symbol": security,
                "eligible": True,
                "feature_available_at": decision,
                "label_available_at": max(
                    label_bars["available_at"].max(),
                    index.iloc[[entry, exit_]]["available_at"].max(),
                ),
                "forward_excess_return": (
                    label_bars["open"].iloc[1] / label_bars["open"].iloc[0] - 1 - market_return
                ),
                "feature_return_5": close.pct_change(5, fill_method=None)
                .where(close.rolling(6).count() == 6)
                .iloc[-1],
                "feature_return_21": close.pct_change(21, fill_method=None)
                .where(close.rolling(22).count() == 22)
                .iloc[-1],
                "feature_volatility_21": returns.rolling(21).std().iloc[-1],
                "feature_dollar_volume_21": (close * history["volume"]).rolling(21).mean().iloc[-1],
                "feature_market_volatility_21": (
                    market_history["close"]
                    .reindex(calendar[:entry])
                    .pct_change(fill_method=None)
                    .rolling(21)
                    .std()
                    .iloc[-1]
                ),
            }
            row.update(regime_columns)
            for name in feature_names:
                row[name] = np.nan
            if security in fundamental_groups:
                facts = fundamental_groups[security].loc[:decision]
                if not facts.empty and facts.index[-1] >= decision - pd.Timedelta(
                    days=fundamental_ttl_days
                ):
                    last = facts.iloc[-1]
                    observed = last.get("observation_date", facts.index[-1])
                    if observed >= decision - pd.Timedelta(days=fundamental_ttl_days):
                        row.update(last[feature_names].to_dict())
            rows.append(row)
    if not rows:
        raise ValueError("Blocked by data: no historically eligible rows")
    frame = pd.DataFrame(rows).sort_values(["decision_at", "symbol"]).reset_index(drop=True)
    if np.isinf(frame.select_dtypes(include="number").to_numpy(dtype=float)).any():
        raise ValueError("Infinite calculated feature or label")
    return Panel(
        frame=frame,
        manifest={
            "schema_version": 1,
            "provenance": provenance,
            "benchmark": benchmark,
            "horizon_sessions": horizon,
            "fundamental_ttl_days": fundamental_ttl_days,
            "regime_features": regime_engine.MODEL_VERSION if regime_features else None,
            "source_sha256": hashes,
            "panel_sha256": _hash(frame),
            "decisions": int(frame["decision_at"].nunique()),
            "rows": len(frame),
            "trading_eligible": False,
        },
    )
