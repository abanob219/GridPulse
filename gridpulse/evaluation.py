"""Reproducible held-out evaluation, anomaly scoring and report construction."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .series import Scenario, generate
from .model import (
    FEATURES, FEATURE_GROUPS, LoadForecaster, baseline_predictions, build_features,
    choose_cutoffs, check_target_date, residual_quantile,
)


def forecast_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    y, p = np.asarray(actual), np.asarray(predicted)
    if y.shape != p.shape or not y.size:
        raise ValueError("actual and predicted must have the same non-empty shape")
    ae = np.abs(y - p)
    return {
        "mae_mw": round(float(ae.mean()), 5),
        "rmse_mw": round(float(np.sqrt(np.mean((y - p) ** 2))), 5),
        "wape_pct": round(float(ae.sum() / np.abs(y).sum() * 100), 5),
        "bias_mw": round(float((p - y).mean()), 5),
    }


def detection_metrics(truth: np.ndarray, flags: np.ndarray) -> dict[str, Any]:
    y, p = np.asarray(truth, bool), np.asarray(flags, bool)
    if y.shape != p.shape or not y.size:
        raise ValueError("truth and flags must have the same non-empty shape")
    tp = int((y & p).sum())
    fp = int((~y & p).sum())
    tn = int((~y & ~p).sum())
    fn = int((y & ~p).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "true_positive": tp, "false_positive": fp, "true_negative": tn, "false_negative": fn,
        "precision": round(precision, 5), "recall": round(recall, 5),
        "f1": round(2 * precision * recall / (precision + recall), 5) if precision + recall else 0.0,
    }


def group_sensitivity(model: LoadForecaster, x: pd.DataFrame, y: np.ndarray, seed: int) -> list[dict[str, Any]]:
    """Grouped, held-out block-permutation sensitivity (descriptive, not causal).

    Shuffle each group in day-sized blocks, preserving within-day sequence.
    This measures how much test error changes if group alignment is disturbed.
    Correlated features and distribution shift limit any interpretation.
    """
    rng = np.random.default_rng(seed)
    initial = forecast_metrics(y, model.predict(x))["mae_mw"]
    out = []
    n_days = len(x) // 24
    for group, cols in FEATURE_GROUPS.items():
        order = rng.permutation(n_days)
        positions = (order[:, None] * 24 + np.arange(24)).reshape(-1)
        changed = x.copy()
        changed.loc[:, list(cols)] = x.iloc[positions].loc[:, list(cols)].to_numpy()
        changed_mae = forecast_metrics(y, model.predict(changed))["mae_mw"]
        out.append({"group": group, "permuted_mae_mw": changed_mae,
                    "mae_increase_mw": round(changed_mae - initial, 5)})
    return sorted(out, key=lambda v: v["mae_increase_mw"], reverse=True)


def _split_details(frame: pd.DataFrame) -> dict[str, Any]:
    return {"hours": int(len(frame)), "first": frame.index[0].isoformat(), "last": frame.index[-1].isoformat()}


@dataclass
class Experiment:
    scenario: Scenario
    observations: pd.DataFrame
    model: LoadForecaster
    test_features: pd.DataFrame
    scored: pd.DataFrame
    report: dict[str, Any]

    @property
    def dates(self) -> list[str]:
        return sorted({v.strftime("%Y-%m-%d") for v in self.scored.index.normalize()})

    @property
    def default_date(self) -> str:
        """Prefer a recent day with an alert so the demo exposes the review workflow."""
        alerts = self.scored[self.scored.anomaly_alert]
        return alerts.index[-1].strftime("%Y-%m-%d") if len(alerts) else self.dates[-1]

    def day(self, date: str) -> dict[str, Any]:
        target = check_target_date(date, self.test_features)
        day = self.scored.loc[(self.scored.index >= target) &
                              (self.scored.index < target + pd.Timedelta(days=1))]
        rows = []
        for i, row in day.iterrows():
            rows.append({
                "timestamp": i.isoformat(),
                "actual_mw": round(float(row.actual_mw), 3),
                "predicted_mw": round(float(row.predicted_mw), 3),
                "lower_mw": round(float(row.lower_mw), 3),
                "upper_mw": round(float(row.upper_mw), 3),
                "daily_naive_mw": round(float(row.daily_naive_mw), 3),
                "weekly_naive_mw": round(float(row.weekly_naive_mw), 3),
                "temp_forecast_c": float(row.temp_forecast_c),
                "absolute_residual_mw": round(float(row.absolute_residual_mw), 3),
                "anomaly_alert": bool(row.anomaly_alert),
                "anomaly_truth": bool(row.anomaly_truth),
            })
        return {
            "issue_time": target.isoformat(),
            "target_date": date,
            "mode": "synthetic holdout backtest",
            "model_metrics": forecast_metrics(day.actual_mw.to_numpy(), day.predicted_mw.to_numpy()),
            "alert_count": int(day.anomaly_alert.sum()),
            "rows": rows,
        }


def run_experiment(scenario: Scenario = Scenario(), interval_alpha: float = .10,
                   alert_alpha: float = .01) -> Experiment:
    """Run a fixed split once; test block is reserved for final reporting."""
    obs = generate(scenario)
    features = build_features(obs)
    chronology = choose_cutoffs(obs)
    train, cal, test = chronology.partition(features)
    estimator = LoadForecaster(scenario.seed).fit(train, obs.loc[train.index, "load_mw"])
    y_cal = obs.loc[cal.index, "load_mw"].to_numpy()
    p_cal = estimator.predict(cal)
    radius = residual_quantile(y_cal, p_cal, interval_alpha)
    alert_threshold = residual_quantile(y_cal, p_cal, alert_alpha)

    y = obs.loc[test.index, "load_mw"].to_numpy()
    y_truth = obs.loc[test.index, "anomaly_truth"].to_numpy(bool)
    pred = estimator.predict(test)
    all_preds = {"boosted_model": pred, **baseline_predictions(test)}
    scores = {k: forecast_metrics(y, p) for k, p in all_preds.items()}
    clean_scores = {k: forecast_metrics(y[~y_truth], p[~y_truth]) for k, p in all_preds.items()}
    residuals = np.abs(y - pred)
    alerts = residuals > alert_threshold
    lower = np.maximum(0, pred - radius)
    upper = pred + radius
    covered = (y >= lower) & (y <= upper)

    scored = pd.DataFrame({
        "actual_mw": y, "predicted_mw": pred, "lower_mw": lower, "upper_mw": upper,
        "daily_naive_mw": all_preds["daily_naive"], "weekly_naive_mw": all_preds["weekly_naive"],
        "temp_forecast_c": test["temp_forecast_c"], "absolute_residual_mw": residuals,
        "anomaly_alert": alerts, "anomaly_truth": y_truth,
    }, index=test.index)
    best = min((k for k in scores if k != "boosted_model"), key=lambda k: scores[k]["mae_mw"])
    base_mae = scores[best]["mae_mw"]
    improvement = (base_mae - scores["boosted_model"]["mae_mw"]) / base_mae * 100
    by_hour = []
    for hour in range(24):
        mask = test.index.hour == hour
        by_hour.append({
            "hour_utc": hour,
            "model_mae_mw": forecast_metrics(y[mask], pred[mask])["mae_mw"],
            "daily_naive_mae_mw": forecast_metrics(y[mask], all_preds["daily_naive"][mask])["mae_mw"],
        })

    report = {
        "project": "GridPulse",
        "data": {"source": "deterministic synthetic scenario; not real utility data",
                 "days": scenario.days, "seed": scenario.seed, "hours": len(obs),
                 "injected_anomalies": int(obs.anomaly_truth.sum()), "anomaly_rate_parameter": scenario.anomaly_rate},
        "features": list(FEATURES),
        "protocol": {
            "issue_time": "midnight UTC; forecasts the next 24 hourly targets",
            "model": "HistGradientBoostingRegressor, absolute-error loss",
            "split": {"train": _split_details(train), "calibration": _split_details(cal), "test": _split_details(test)},
            "uses_future_actual_demand": False,
            "anomaly_labels_used_for_fit": False,
            "calibration_source": "held-out chronological calibration block only",
        },
        "forecast_metrics_all": scores,
        "forecast_metrics_clean_targets": clean_scores,
        "best_naive_baseline": best,
        "relative_mae_improvement_vs_best_naive_pct": round(improvement, 4),
        "intervals": {
            "nominal_coverage": 1 - interval_alpha, "calibration_radius_mw": round(radius, 5),
            "observed_test_coverage": round(float(covered.mean()), 5),
            "observed_clean_test_coverage": round(float(covered[~y_truth].mean()), 5),
            "mean_interval_width_mw": round(float((upper - lower).mean()), 5),
            "method": "split conformal absolute residual quantile; no time-series coverage guarantee",
        },
        "anomaly_detection": {
            "calibration_upper_tail": alert_alpha, "alert_threshold_mw": round(alert_threshold, 5),
            "method": "post-observation absolute forecast residual threshold",
            **detection_metrics(y_truth, alerts),
        },
        "hourly_error": by_hour,
        "group_sensitivity": group_sensitivity(estimator, test, y, scenario.seed + 1),
    }
    return Experiment(scenario, obs, estimator, test, scored, report)


def run_multiseed(seeds: list[int], days: int = 365, anomaly_rate: float = .006) -> dict[str, Any]:
    """Repeat the fixed protocol over multiple scenario seeds, without tuning on test outcomes."""
    if not seeds or len(set(seeds)) != len(seeds) or len(seeds) > 20:
        raise ValueError("provide 1–20 distinct seeds")
    rows = []
    for seed in seeds:
        r = run_experiment(Scenario(days=days, seed=seed, anomaly_rate=anomaly_rate)).report
        rows.append({
            "seed": seed,
            "test_hours": r["protocol"]["split"]["test"]["hours"],
            "model_mae_mw": r["forecast_metrics_all"]["boosted_model"]["mae_mw"],
            "best_naive_baseline": r["best_naive_baseline"],
            "relative_mae_improvement_pct": r["relative_mae_improvement_vs_best_naive_pct"],
            "interval_coverage": r["intervals"]["observed_test_coverage"],
            "alert_precision": r["anomaly_detection"]["precision"],
            "alert_recall": r["anomaly_detection"]["recall"],
        })
    numeric = ("model_mae_mw", "relative_mae_improvement_pct", "interval_coverage",
               "alert_precision", "alert_recall")
    aggregate = {}
    for key in numeric:
        values = [row[key] for row in rows]
        aggregate[key] = {"mean": round(float(np.mean(values)), 5), "min": min(values), "max": max(values)}
    return {
        "description": "fixed forecasting protocol repeated across distinct synthetic scenario seeds",
        "days_per_scenario": days,
        "anomaly_rate_parameter": anomaly_rate,
        "runs": rows,
        "aggregate": aggregate,
    }
