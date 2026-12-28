"""Regression tests for data contract, forecasting protocol and API."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from gridpulse.api import create_app
from gridpulse.series import Scenario, generate
from gridpulse.model import (
    FEATURES, build_features, choose_cutoffs, baseline_predictions, residual_quantile,
    validate_series, check_target_date,
)
from gridpulse.evaluation import forecast_metrics, detection_metrics, run_experiment, run_multiseed


class SignalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.obs = generate(Scenario(days=100, seed=17))
        cls.features = build_features(cls.obs)

    def test_seed_reproducibility(self):
        pd.testing.assert_frame_equal(self.obs, generate(Scenario(days=100, seed=17)))

    def test_seed_change_changes_load(self):
        other = generate(Scenario(days=100, seed=18))
        self.assertFalse(np.array_equal(self.obs.load_mw, other.load_mw))

    def test_no_anomaly_scenario(self):
        obs = generate(Scenario(days=84, seed=1, anomaly_rate=0))
        self.assertEqual(int(obs.anomaly_truth.sum()), 0)

    def test_scenario_validation(self):
        with self.assertRaises(ValueError):
            Scenario(days=30)
        with self.assertRaises(ValueError):
            Scenario(anomaly_rate=.20)

    def test_contract_rejects_missing_hour(self):
        with self.assertRaises(ValueError):
            validate_series(self.obs.drop(self.obs.index[27]))

    def test_contract_rejects_nan(self):
        copy = self.obs.copy()
        copy.iloc[0, 0] = np.nan
        with self.assertRaises(ValueError):
            validate_series(copy)

    def test_contract_rejects_naive_timezone(self):
        copy = self.obs.copy()
        copy.index = copy.index.tz_localize(None)
        with self.assertRaises(ValueError):
            validate_series(copy)

    def test_feature_contract(self):
        self.assertEqual(tuple(self.features.columns), FEATURES)
        self.assertNotIn("anomaly_truth", self.features)
        self.assertNotIn("load_mw", self.features)
        self.assertNotIn("temp_actual_c", self.features)

    def test_lag_invariant(self):
        t = self.features.index[0]
        self.assertEqual(self.features.loc[t, "lag_24h"], self.obs.loc[t-pd.Timedelta(hours=24), "load_mw"])
        self.assertEqual(self.features.loc[t, "lag_168h"], self.obs.loc[t-pd.Timedelta(hours=168), "load_mw"])

    def test_day_ahead_future_demand_invariance(self):
        """Changing any actual demand or observed weather after issue time cannot affect that day's features."""
        origin = self.obs.index[24 * 60]
        end = origin + pd.Timedelta(days=1)
        altered = self.obs.copy()
        altered.loc[origin:, "load_mw"] *= 3.0
        altered.loc[origin:, "temp_actual_c"] -= 85
        altered.loc[origin:, "anomaly_truth"] = True
        f2 = build_features(altered)
        mask = (self.features.index >= origin) & (self.features.index < end)
        pd.testing.assert_frame_equal(self.features.loc[mask], f2.loc[mask])

    def test_previous_day_demand_changes_features(self):
        origin = self.obs.index[24 * 60]
        prev = origin - pd.Timedelta(hours=24)
        altered = self.obs.copy()
        altered.loc[prev, "load_mw"] += 10
        f2 = build_features(altered)
        self.assertAlmostEqual(
            f2.loc[origin, "lag_24h"] - self.features.loc[origin, "lag_24h"], 10.0
        )

    def test_splits_contiguous_nonoverlapping(self):
        cutoffs = choose_cutoffs(self.obs)
        a, b, c = cutoffs.partition(self.features)
        self.assertLess(a.index[-1], b.index[0])
        self.assertLess(b.index[-1], c.index[0])
        self.assertEqual(b.index[0].hour, 0)
        self.assertEqual(c.index[0].hour, 0)
        self.assertEqual(len(a) + len(b) + len(c), len(self.features))
        self.assertEqual(len(c) % 24, 0)

    def test_baselines_actual_lags(self):
        p = baseline_predictions(self.features)
        np.testing.assert_allclose(p["daily_naive"], self.features["lag_24h"].to_numpy())
        np.testing.assert_allclose(p["weekly_naive"], self.features["lag_168h"].to_numpy())
        np.testing.assert_allclose(p["daily_weekly_blend"], .5*(p["daily_naive"]+p["weekly_naive"]))

    def test_calibrated_quantile_finite_sample(self):
        residuals = np.arange(1, 10, dtype=float)
        self.assertEqual(residual_quantile(residuals, np.zeros(9), .20), 8.0)
        self.assertEqual(residual_quantile(residuals, np.zeros(9), .01), 9.0)
        with self.assertRaises(ValueError):
            residual_quantile([], [], .1)
        with self.assertRaises(ValueError):
            residual_quantile([1], [1], 0)


class MetricsTests(unittest.TestCase):
    def test_forecast_error_arithmetic(self):
        m = forecast_metrics(np.array([10., 20.]), np.array([11., 17.]))
        self.assertEqual(m["mae_mw"], 2.0)
        self.assertAlmostEqual(m["rmse_mw"], np.sqrt(5), places=4)
        self.assertAlmostEqual(m["wape_pct"], 100 * 4 / 30, places=4)
        self.assertEqual(m["bias_mw"], -1.0)

    def test_detection_counts(self):
        m = detection_metrics([True, True, False, False], [True, False, True, False])
        self.assertEqual([m["true_positive"], m["false_negative"], m["false_positive"], m["true_negative"]],
                         [1, 1, 1, 1])
        for key in ["precision", "recall", "f1"]:
            self.assertEqual(m[key], .5)

    def test_detection_empty_positive_class(self):
        m = detection_metrics([False, False], [False, False])
        self.assertEqual(m["precision"], 0)
        self.assertEqual(m["recall"], 0)

    def test_multiseed_validation(self):
        with self.assertRaises(ValueError):
            run_multiseed([])
        with self.assertRaises(ValueError):
            run_multiseed([1, 1])

    def test_shape_errors(self):
        with self.assertRaises(ValueError):
            forecast_metrics([1], [1, 2])
        with self.assertRaises(ValueError):
            detection_metrics([False], [False, True])


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.experiment = run_experiment()
        cls.client = TestClient(create_app(lambda: cls.experiment))

    def test_default_experiment_metrics(self):
        r = self.experiment.report
        self.assertEqual(r["protocol"]["split"]["test"]["hours"], 73 * 24)
        self.assertGreater(r["forecast_metrics_all"]["boosted_model"]["mae_mw"], 0)
        self.assertGreater(r["relative_mae_improvement_vs_best_naive_pct"], 0)
        self.assertTrue(.75 < r["intervals"]["observed_test_coverage"] < .99)
        self.assertEqual(r["anomaly_detection"]["true_positive"] + r["anomaly_detection"]["false_negative"],
                         int(self.experiment.scored.anomaly_truth.sum()))

    def test_calibration_excludes_test_labels_and_load(self):
        """Independently recompute threshold from calibration rows only."""
        e = self.experiment
        f = build_features(e.observations)
        _, cal, test = choose_cutoffs(e.observations).partition(f)
        pred = e.model.predict(cal)
        true = e.observations.loc[cal.index, "load_mw"].to_numpy()
        self.assertAlmostEqual(
            residual_quantile(true, pred, .1), e.report["intervals"]["calibration_radius_mw"], places=4)
        self.assertAlmostEqual(
            residual_quantile(true, pred, .01), e.report["anomaly_detection"]["alert_threshold_mw"], places=4)
        self.assertLess(cal.index[-1], test.index[0])

    def test_days_are_complete_and_heldout(self):
        d = self.experiment.dates
        self.assertEqual(len(d), 73)
        self.assertEqual(len(self.experiment.day(d[0])["rows"]), 24)
        self.assertEqual(len(self.experiment.day(d[-1])["rows"]), 24)
        self.assertEqual(self.experiment.day(d[0])["issue_time"], d[0]+"T00:00:00+00:00")

    def test_invalid_date_rejected(self):
        for value in ("2024-01-01", "tomorrow", "2024-1-1", "2026-01-01"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.experiment.day(value)

    def test_interval_order_and_alerts(self):
        scored = self.experiment.scored
        self.assertTrue((scored.lower_mw <= scored.predicted_mw).all())
        self.assertTrue((scored.predicted_mw <= scored.upper_mw).all())
        self.assertTrue((scored.lower_mw >= 0).all())
        threshold = self.experiment.report["anomaly_detection"]["alert_threshold_mw"]
        np.testing.assert_array_equal(scored.anomaly_alert, scored.absolute_residual_mw > threshold)

    def test_group_sensitivity_present(self):
        names = {v["group"] for v in self.experiment.report["group_sensitivity"]}
        self.assertEqual(names, {"calendar", "weather", "historical_load"})

    def test_default_day_contains_alert_when_available(self):
        if self.experiment.scored.anomaly_alert.any():
            self.assertGreater(self.experiment.day(self.experiment.default_date)["alert_count"], 0)

    def test_api_health(self):
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["mode"], "offline synthetic backtest")

    def test_api_summary(self):
        r = self.client.get("/api/summary")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["forecast_metrics_all"], self.experiment.report["forecast_metrics_all"])

    def test_api_dates_and_day(self):
        dates = self.client.get("/api/dates").json()
        day = self.client.get("/api/forecast", params={"date": dates["default_date"]})
        self.assertEqual(day.status_code, 200)
        self.assertEqual(len(day.json()["rows"]), 24)
        self.assertEqual(day.json()["target_date"], dates["default_date"])
        self.assertEqual(day.json()["mode"], "synthetic holdout backtest")

    def test_api_invalid_date(self):
        r = self.client.get("/api/forecast", params={"date": "hello"})
        self.assertEqual(r.status_code, 422)
        self.assertIn("YYYY-MM-DD", r.json()["detail"])

    def test_api_static_assets(self):
        for path, needle in (("/", "Demand Intelligence Lab"),
                             ("/assets/app.js", "renderSummary"), ("/assets/style.css", ".chart-wrap")):
            with self.subTest(path=path):
                r = self.client.get(path)
                self.assertEqual(r.status_code, 200)
                self.assertIn(needle, r.text)


if __name__ == "__main__":
    unittest.main()
