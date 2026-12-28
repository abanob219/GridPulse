"""Feature contract, calendar cutoffs and rolling-origin model training."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

REQUIRED_COLUMNS = ("load_mw", "temp_forecast_c")
FEATURE_GROUPS = {
    "calendar": ("hour_sin", "hour_cos", "dow_sin", "dow_cos", "weekend", "year_sin", "year_cos"),
    "weather": ("temp_forecast_c", "heating_degree", "cooling_degree"),
    "historical_load": ("lag_24h", "lag_48h", "lag_168h", "lag_336h", "previous_week_mean"),
}
FEATURES = tuple(v for group in FEATURE_GROUPS.values() for v in group)


def validate_series(observations: pd.DataFrame) -> None:
    """Require complete hourly UTC data so row-lags have unambiguous meaning."""
    idx = observations.index
    if not isinstance(idx, pd.DatetimeIndex) or str(idx.tz) != "UTC":
        raise ValueError("expected a UTC DatetimeIndex")
    if idx.has_duplicates or not idx.is_monotonic_increasing or len(idx) < 24 * 84:
        raise ValueError("expected at least 84 days of unique sorted hourly data")
    if idx[0] != idx[0].normalize() or len(idx) % 24:
        raise ValueError("expected complete UTC days beginning at midnight")
    expected = pd.date_range(idx[0], periods=len(idx), freq="h", tz="UTC")
    if not idx.equals(expected):
        raise ValueError("missing or non-hourly observations are not supported")
    if any(c not in observations for c in REQUIRED_COLUMNS):
        raise ValueError(f"expected columns {REQUIRED_COLUMNS}")
    if not np.isfinite(observations.loc[:, list(REQUIRED_COLUMNS)].to_numpy()).all():
        raise ValueError("required input columns must be finite")
    if (observations["load_mw"] <= 0).any():
        raise ValueError("load_mw must be positive")


def build_features(observations: pd.DataFrame) -> pd.DataFrame:
    """Build only information available at midnight before each UTC target day.

    For target t = issue midnight + h (0 <= h < 24), t-24h is before
    midnight. All load-derived features are lagged by at least 24 hours.
    Weather input is a designated *forecast*, never actual target weather.
    """
    validate_series(observations)
    i = observations.index
    hour, dow, yday = i.hour.to_numpy(), i.dayofweek.to_numpy(), i.dayofyear.to_numpy()
    f = pd.DataFrame(index=i)
    for name, values, period in (("hour", hour, 24), ("dow", dow, 7), ("year", yday, 365.25)):
        f[name + "_sin"] = np.sin(2 * np.pi * values / period)
        f[name + "_cos"] = np.cos(2 * np.pi * values / period)
    f["weekend"] = (dow >= 5).astype(float)
    f["temp_forecast_c"] = observations["temp_forecast_c"]
    f["heating_degree"] = np.maximum(9 - f["temp_forecast_c"], 0)
    f["cooling_degree"] = np.maximum(f["temp_forecast_c"] - 21, 0)
    load = observations["load_mw"]
    for lag in (24, 48, 168, 336):
        f[f"lag_{lag}h"] = load.shift(lag)
    f["previous_week_mean"] = load.shift(24).rolling(168, min_periods=168).mean()
    return f.loc[:, list(FEATURES)].dropna()


@dataclass(frozen=True)
class Chronology:
    train_end: pd.Timestamp
    calibration_end: pd.Timestamp

    def partition(self, x: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        a = x[x.index < self.train_end]
        b = x[(x.index >= self.train_end) & (x.index < self.calibration_end)]
        c = x[x.index >= self.calibration_end]
        if min(len(a), len(b), len(c)) < 24 * 7:
            raise ValueError("each split must include at least a week after warm-up")
        return a, b, c


def choose_cutoffs(observations: pd.DataFrame) -> Chronology:
    """Use contiguous full-day 60%/20%/20% chronological partitions."""
    n_days = len(observations) // 24
    start = observations.index[0]
    return Chronology(
        start + pd.Timedelta(days=int(n_days * .60)),
        start + pd.Timedelta(days=int(n_days * .80)),
    )


class LoadForecaster:
    """Robust boosting model; training never sees calibration or test y."""

    def __init__(self, seed: int = 42):
        self.model = HistGradientBoostingRegressor(
            loss="absolute_error",
            learning_rate=.08,
            max_iter=160,
            max_leaf_nodes=23,
            min_samples_leaf=24,
            l2_regularization=.15,
            early_stopping=False,
            random_state=seed,
        )

    def fit(self, x: pd.DataFrame, y: pd.Series) -> "LoadForecaster":
        if not x.index.equals(y.index):
            raise ValueError("features and target must be aligned")
        with threadpool_limits(limits=1):
            self.model.fit(x.loc[:, list(FEATURES)], y)
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        with threadpool_limits(limits=1):
            return np.maximum(self.model.predict(x.loc[:, list(FEATURES)]), 0)


def residual_quantile(y: np.ndarray, pred: np.ndarray, alpha: float) -> float:
    """Finite-sample split conformal residual quantile (higher order statistic).

    This is a calibration procedure, not an exchangeability guarantee for
    autocorrelated time series. Evaluate actual coverage on the final block.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if len(y) != len(pred) or not len(y):
        raise ValueError("expected nonempty aligned residuals")
    residuals = np.sort(np.abs(np.asarray(y) - np.asarray(pred)))
    rank = min(len(residuals), int(np.ceil((len(residuals) + 1) * (1 - alpha))))
    return float(residuals[rank - 1])


def baseline_predictions(features: pd.DataFrame) -> dict[str, np.ndarray]:
    """Two seasonal-naive baselines plus a blended weekly-daily reference."""
    return {
        "daily_naive": features["lag_24h"].to_numpy(),
        "weekly_naive": features["lag_168h"].to_numpy(),
        "daily_weekly_blend": (.5 * features["lag_24h"] + .5 * features["lag_168h"]).to_numpy(),
    }


def check_target_date(value: str, features: pd.DataFrame) -> pd.Timestamp:
    """Resolve a complete available day, rejecting ambiguous date inputs."""
    try:
        target = pd.to_datetime(value, format="%Y-%m-%d", utc=True, errors="raise")
        if target.strftime("%Y-%m-%d") != value:
            raise ValueError("noncanonical date")
    except (ValueError, TypeError) as exc:
        raise ValueError("date must be YYYY-MM-DD") from exc
    n = ((features.index >= target) & (features.index < target + pd.Timedelta(days=1))).sum()
    if n != 24:
        raise ValueError("date is outside the complete held-out forecast days")
    return target
