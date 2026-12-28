"""Deterministic synthetic hourly power-load observations.

The series is a simulation, not utility data. The weather forecast column is
assumed available before the target day. No label is used to train a model.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Scenario:
    days: int = 365
    seed: int = 42
    anomaly_rate: float = 0.006

    def __post_init__(self) -> None:
        if self.days < 84:
            raise ValueError("at least 84 full days are needed for lag features and splits")
        if not 0 <= self.anomaly_rate <= 0.05:
            raise ValueError("anomaly_rate must be between 0 and 0.05")


def _ar_noise(rng: np.random.Generator, n: int, scale: float, persistence: float) -> np.ndarray:
    shocks = rng.normal(0.0, scale, n)
    out = np.zeros(n)
    for i in range(1, n):
        out[i] = persistence * out[i - 1] + shocks[i]
    return out


def generate(scenario: Scenario = Scenario()) -> pd.DataFrame:
    """Return a continuous UTC hourly index and scenario-specific signals."""
    rng = np.random.default_rng(scenario.seed)
    n = scenario.days * 24
    index = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    h = index.hour.to_numpy()
    day = np.arange(n) / 24
    weekday = index.dayofweek.to_numpy() < 5

    # Cold January, warm July. Daily and hourly weather disturbances are correlated.
    seasonal = 14 + 13 * np.sin(2 * np.pi * (day - 105) / 365.25)
    diurnal = 3.2 * np.sin(2 * np.pi * (h - 9) / 24)
    daily_weather = np.repeat(_ar_noise(rng, scenario.days, 1.8, .68), 24)
    temp_actual = seasonal + diurnal + daily_weather + _ar_noise(rng, n, .35, .65)
    # Forecast error is synthetic, with a daily component known at issue time.
    temp_forecast = temp_actual + np.repeat(rng.normal(0, 1.25, scenario.days), 24)
    temp_forecast += rng.normal(0, .5, n)

    # Twin demand peaks, off-peak load, weekday effects and weather-sensitive HVAC.
    morning = 10 * np.exp(-.5 * ((h - 8) / 2.3) ** 2)
    evening = 18 * np.exp(-.5 * ((h - 18) / 3.0) ** 2)
    hvac = 1.35 * np.maximum(9 - temp_actual, 0) + 2.25 * np.maximum(temp_actual - 21, 0)
    daily_activity = np.repeat(_ar_noise(rng, scenario.days, .8, .4), 24)
    load = (51 + morning + evening + 6.5 * weekday + hvac
            + 0.010 * day + daily_activity + _ar_noise(rng, n, .8, .57))
    measured = load.copy()
    anomalous = np.zeros(n, dtype=bool)
    count = int(round(n * scenario.anomaly_rate))
    # Inject isolated sensor excursions, including both high and low readings.
    if count:
        places = rng.choice(np.arange(24, n), size=count, replace=False)
        direction = rng.choice([-1.0, 1.0], size=count)
        measured[places] += direction * rng.uniform(15, 32, count)
        anomalous[places] = True
    return pd.DataFrame(
        {
            "load_mw": np.round(np.maximum(measured, 1.0), 3),
            "temp_actual_c": np.round(temp_actual, 3),
            "temp_forecast_c": np.round(temp_forecast, 3),
            "anomaly_truth": anomalous,
        },
        index=index.rename("timestamp"),
    )
