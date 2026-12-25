"""Tests run without pretrained weights; tabular candidates train on a synthetic fixture."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import challengers
import numpy as np
import pandas as pd


def panel_data():
    rows = []
    rng = np.random.default_rng(42)
    for day in pd.date_range("2025-01-01", periods=100, tz="UTC"):
        for symbol in ("A", "B", "C", "D", "E"):
            value = rng.normal()
            rows.append(
                {
                    "decision_at": day.isoformat(),
                    "feature_available_at": day.isoformat(),
                    "label_available_at": (day + pd.Timedelta(days=5)).isoformat(),
                    "symbol": symbol,
                    "eligible": True,
                    "feature_momentum": value,
                    "feature_quality": rng.normal(),
                    "forward_excess_return": value * 0.02 + rng.normal() * 0.001,
                }
            )
    return pd.DataFrame(rows)


def bars():
    return pd.DataFrame(
        [
            {"date": d.date().isoformat(), "tic": symbol, "close": 100 + i + off}
            for i, d in enumerate(pd.bdate_range("2026-10-01", periods=100))
            for symbol, off in (("A", 0), ("B", 10))
        ]
    )


class Research(unittest.TestCase):
    def job(self, frame, **params):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "data.csv"
        frame.to_csv(path, index=False)
        return {"files": {"data": str(path)}, "params": params}

    def test_strict_point_in_time_and_eligibility(self):
        raw = panel_data()
        raw.loc[0, "eligible"] = False
        frame, names = challengers.validate_panel(raw)
        self.assertEqual(len(frame), len(raw) - 1)
        self.assertEqual(names, ["feature_momentum", "feature_quality"])
        for train, test in challengers.folds(frame, "2025-03-01", 1095, 5):
            cutoff = test["decision_at"].min() - pd.Timedelta(days=5)
            self.assertLess(train["label_available_at"].max(), cutoff)
        raw.loc[1, "feature_available_at"] = "2026-01-01T00:00:00Z"
        with self.assertRaisesRegex(ValueError, "after decision"):
            challengers.validate_panel(raw)

    def test_duplicate_naive_and_invalid_labels_rejected(self):
        raw = panel_data()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            challengers.validate_panel(pd.concat([raw, raw.iloc[:1]]))
        bad = raw.copy()
        bad.loc[0, "decision_at"] = "2025-01-01"
        with self.assertRaisesRegex(ValueError, "UTC offsets"):
            challengers.validate_panel(bad)
        bad = raw.copy()
        bad.loc[0, "label_available_at"] = bad.loc[0, "decision_at"]
        with self.assertRaisesRegex(ValueError, "strictly after"):
            challengers.validate_panel(bad)

    def test_real_tabular_candidates(self):
        for model, dependency in (
            ("elastic-net", "sklearn"),
            ("lightgbm", "lightgbm"),
            ("lambdamart", "lightgbm"),
            ("catboost", "catboost"),
        ):
            with self.subTest(model=model):
                if importlib.util.find_spec(dependency) is None:
                    self.skipTest(f"Install optional {dependency} research package")
                job = self.job(
                    panel_data(),
                    model=model,
                    since="2025-03-01",
                    seed=1,
                    lookback_days=1095,
                    embargo_days=5,
                )
                result = challengers.panel(job)
                self.assertFalse(result["trading_eligible"])
                self.assertGreater(result["metrics"]["mean_rank_ic"], 0.5)
                self.assertTrue(result["windows"])
                if model == "lambdamart":
                    self.assertIsNone(result["metrics"]["mae"])

    def test_momentum_comparison_matches_observable_rows(self):
        if importlib.util.find_spec("sklearn") is None:
            self.skipTest("Install optional sklearn research package")
        frame = panel_data()
        frame["feature_return_21"] = frame["feature_momentum"]
        frame.loc[frame["symbol"] == "A", "feature_return_21"] = np.nan
        job = self.job(
            frame,
            model="elastic-net",
            since="2025-03-01",
            seed=1,
            lookback_days=1095,
            embargo_days=5,
        )
        result = challengers.panel(job)
        matched = result["metrics"]["matched_momentum_comparison"]
        self.assertEqual(matched["model"]["rows"], matched["momentum"]["rows"])
        self.assertLess(matched["model"]["rows"], result["metrics"]["rows"])
        self.assertFalse(result["trading_eligible"])

    def test_quantile_regression_reports_interval_and_crossing_metrics(self):
        if importlib.util.find_spec("lightgbm") is None:
            self.skipTest("Install optional lightgbm research package")
        job = self.job(
            panel_data(),
            model="lightgbm-quantiles",
            since="2025-03-01",
            seed=1,
            lookback_days=1095,
            embargo_days=5,
        )
        result = challengers.panel(job)
        self.assertFalse(result["trading_eligible"])
        self.assertIn("crossed_quantile_rate", result["metrics"])
        self.assertEqual(set(result["metrics"]["pinball_loss"]), {"p10", "p50", "p90"})

    def test_forecast_uses_only_origin_context_and_post_cutoff_labels(self):
        job = self.job(
            bars(),
            model="chronos-3-mini",
            model_path="/unused",
            since="2026-12-07",
            artifact_cutoff="2026-12-06",
            horizon=5,
            context=20,
        )

        def fake_loader(name, path):
            def predict(values, horizon):
                self.assertEqual(len(values), 20)
                return np.tile([values[-1] * 0.95, values[-1], values[-1] * 1.1], (horizon, 1))

            return predict

        result = challengers.forecast(job, load=fake_loader)
        self.assertFalse(result["trading_eligible"])
        self.assertEqual(result["metrics"]["interval_80_coverage"], 1.0)
        self.assertAlmostEqual(result["metrics"]["mae"], result["metrics"]["zero_return_mae"])
        for row in result["predictions"]:
            self.assertGreaterEqual(row["date"], "2026-12-07")
            self.assertGreater(row["label_date"], row["date"])
        job["params"]["since"] = "2026-12-06"
        with self.assertRaisesRegex(ValueError, "after"):
            challengers.forecast(job, load=fake_loader)

    def test_missing_bar_is_not_backfilled(self):
        with self.assertRaisesRegex(ValueError, "no infilling"):
            challengers.close_panel(bars().iloc[1:])

    def test_causal_rl_features_do_not_change_when_future_changes(self):
        raw = bars()
        features, _ = challengers.causal_prices(raw)
        raw.loc[raw["date"] == raw["date"].max(), "close"] *= 2
        changed, _ = challengers.causal_prices(raw)
        pd.testing.assert_frame_equal(features.iloc[:-1], changed.iloc[:-1])

    def test_ensemble_updates_only_after_observing_returns(self):
        frame = pd.DataFrame(
            {
                "date": pd.bdate_range("2026-01-01", periods=32).strftime("%Y-%m-%d"),
                "one": 0.03,
                "two": -0.02,
            }
        )
        result = challengers.ensemble(self.job(frame, since="2026-01-01"))
        self.assertEqual(result["weights"][0], [0.5, 0.5])
        self.assertGreater(result["weights"][1][0], 0.5)
        self.assertFalse(result["trading_eligible"])

    def test_event_split_removes_duplicate_text_and_late_labels(self):
        rows = []
        for i, day in enumerate(pd.date_range("2025-01-01", periods=150, tz="UTC")):
            rows.append(
                {
                    "published_at": day.isoformat(),
                    "label_available_at": (day + pd.Timedelta(days=1)).isoformat(),
                    "event_id": str(i),
                    "text": f"event {i}",
                    "label": "guidance_cut" if i % 2 else "other",
                }
            )
        rows[-1]["text"] = rows[0]["text"]
        train, test = challengers.event_split(pd.DataFrame(rows), "2025-05-01", "2024-12-19")
        self.assertLess(train["label_available_at"].max(), test["published_at"].min())
        self.assertNotIn(rows[0]["text"], test["text"].tolist())
