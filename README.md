# GridPulse · Demand Intelligence Lab

> Forecast tomorrow's electricity demand. Quantify uncertainty. Explain the exceptions.

GridPulse is an **AI-assisted educational engineering prototype**, built around a reproducible synthetic hourly power-load scenario. It combines feature engineering, time-series backtesting, a robust machine-learning regressor, calibrated prediction intervals, interpretable error analysis, and a local FastAPI dashboard. It does not use utility records, proprietary models, live feeds, or external APIs. The generated measurements are intentionally fictional and all reported results apply only to this simulator.

## Architecture

```mermaid
flowchart TD
    A[Seeded synthetic demand + weather forecast] --> B[UTC hourly schema validation]
    B --> C[Calendar / forecast weather / load lags >= 24h]
    C --> D[Contiguous chronological splits]
    D --> E[Training: robust histogram gradient boosting]
    D --> F[Calibration: residual order statistics]
    E --> F
    D --> G[Final holdout: rolling midnight origins]
    E --> G
    F --> G
    G --> H[Forecast and intervals]
    G --> I[Post-observation anomaly alerts]
    G --> J[Naive baseline comparison + feature-group sensitivity]
    H --> K[FastAPI / local dashboard / JSON artifacts]
    I --> K
    J --> K
```

### What is implemented

- A deterministic synthetic demand generator with hourly and weekly cycles, seasonal temperature, heating/cooling load, autocorrelated disturbances, and labeled isolated sensor excursions.
- Strict UTC hourly data contract; target-day features from calendar variables, a designated weather forecast, 24/48/168/336-hour lagged demand, and a trailing historical mean.
- A fixed **day-ahead** forecast protocol: each UTC midnight, forecast its next 24 hours using historical information available before issue time.
- A histogram gradient-boosting regressor optimized for absolute error, compared against daily-naive, weekly-naive and blended seasonal references.
- A chronological training/calibration/test split, finite-sample conformal-style absolute residual quantiles, measured holdout coverage and per-hour errors.
- An anomaly alert evaluation after observations become available, including precision, recall, F1 and explicit false-positive/false-negative counts.
- Block-permutation sensitivity across calendar, forecast-weather and historical-load feature groups.
- Fixed-protocol stress runs across alternate scenario seeds, revealing uncertainty and alert-performance variation rather than hiding unfavorable outcomes.
- A responsive offline dashboard, REST API, reproducible CLI, JSON artifacts and automated tests.

## Quick start

Python 3.11 or newer is recommended. From this **GridPulse folder**:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Train, calibrate, evaluate and regenerate the sample dashboard data
python -m gridpulse benchmark

# Start the offline web app (bound to localhost)
python -m gridpulse serve
```

Open **http://127.0.0.1:8766**. The first summary request trains the small synthetic model in memory; subsequent requests reuse it. Select a held-out date to inspect its 24 hourly forecasts, previous-day reference, interval, observed load, residual alerts, and injected labels. The initial date is a recent day with an alert when available, so the review workflow is easy to demonstrate; it is not chosen to establish overall benchmark performance.

For Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. Use `Ctrl+C` to stop the server. The OpenAPI docs are available at **http://127.0.0.1:8766/docs**. No API key or internet connection is required after dependencies have been installed.

```bash
# Alternate scenarios; pass --save-series to export generated CSVs
python -m gridpulse benchmark --days 180 --seed 17 --out /tmp/gridpulse

# Stress the fixed forecasting protocol across three fictional scenarios
python -m gridpulse stress --seeds 17 42 99

# Automated regression/API tests
python -m unittest discover -s tests -v
node --check static/app.js
```

The example GitHub Actions configuration in `ci/github-actions-example.yml` can be placed at `.github/workflows/test.yml` in a standalone repository. It is a template, not an active workflow inside a portfolio subdirectory.

## Forecasting protocol / leakage safeguards

The default dataset contains 8,760 hours across 365 consecutive UTC days, starting January 1, 2024. During feature warmup, the first 14 days are excluded. The split uses full UTC day boundaries at 60% and 80% of the raw time span:

| Block | Dates (UTC) | Hours | Purpose |
|---|---|---:|---|
| Train | Jan 15 – Aug 6, 2024 | 4,920 | Fit gradient boosting only |
| Calibration | Aug 7 – Oct 18, 2024 | 1,752 | Estimate residual-based interval and alert thresholds |
| Final holdout | Oct 19 – Dec 30, 2024 | 1,752 | Score model, baselines, coverage and diagnostic alerts |

For each target hour `t` in a day issued at midnight `d`, `t - 24h < d` holds. Every load-derived feature accesses observations at least 24 hours behind its target, so even the forecast for the last hour of a day uses only demand from before its issue time. The trailing historical mean first shifts by 24 hours before aggregating. This models *rolling-origin day-ahead forecasts*, where test-period history may become available on subsequent days; it is not a single long-horizon forecast issued at the start of the holdout.

Weather features use the simulator's **forecast** variable, never the target-hour observed temperature. That forecast is constructed by adding synthetic error to simulated realized temperature, so it is only an approximation to an issue-time weather forecast. The anomaly truth flags are unavailable to the estimator; they are used for retrospective diagnostic scoring only.

A regression test changes actual load, actual weather and anomaly labels **at and after an issue time**, and checks that all 24 feature rows for that day's forecast remain exactly unchanged. A separate test checks that the preceding day's value affects the expected lag.

## Verified sample run

Executed with Python 3.12, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, FastAPI 0.141.1 and httpx 0.28.1. Fixed model configuration; scenario seed `42`. **31 automated regression/API tests passed**, and the browser JavaScript syntax check passed. Results may vary slightly with numerical library versions.

### Forecast error across all final holdout observations

| Model | MAE (MW) ↓ | RMSE (MW) ↓ | WAPE (%) ↓ |
|---|---:|---:|---:|
| Robust boosted trees | **2.481** | **3.557** | **3.477** |
| Daily naive | 3.686 | 5.155 | 5.165 |
| Weekly naive | 2.897 | 4.323 | 4.060 |
| Daily/weekly blend | 2.700 | 3.901 | 3.782 |

On this synthetic scenario, the model's MAE is **8.09% lower** than the strongest of the three seasonal baselines. Mean signed bias (prediction minus actual) is **−1.454 MW**, an important underforecasting tendency to investigate. Results for non-injected targets are reported separately in the JSON.

### Uncertainty and residual alerts

The interval radius is a finite-sample order statistic of absolute calibration residuals: `k = ceil((n + 1)(1 - alpha))`, clipped to the available sample count. The default `alpha=0.10` yields a radius of 5.147 MW and actual holdout coverage of **89.78%**, compared with a nominal 90%. This procedure is inspired by split conformal calibration; serial dependence, seasonal shift and non-exchangeability mean its theoretical coverage guarantee does **not** apply directly.

Anomalies are not predicted before they occur. Once a measurement is available, its absolute forecast residual is compared with the frozen calibration 99th-percentile threshold (9.181 MW). In the default test block:

| Outcome | Count |
|---|---:|
| True positives | 11 |
| False positives | 11 |
| True negatives | 1,730 |
| False negatives | 0 |

Precision is **50%**, recall **100%**, and F1 **0.667** on these large synthetic sensor excursions. False alerts remain significant; real fault detection would require operational definitions, human review, and validation on multiple types of events.

### Stress across simulated scenarios

| Seed | Model MAE (MW) | Improvement vs best reference | Interval coverage | Alert precision |
|---|---:|---:|---:|---:|
| 17 | 2.693 | 11.45% | 80.14% | 27.66% |
| 42 | 2.481 | 8.09% | 89.78% | 50.00% |
| 99 | 2.793 | 10.70% | 85.67% | 64.29% |

Mean MAE improvement was 10.08% across these three synthetic seeds. **Coverage underperforms the nominal level in alternate scenarios**, and the range of false-alert behavior highlights why this cannot be deployed as a validated operational system.

See `artifacts/report.json`, `artifacts/sample_day.json` and `artifacts/multiseed_report.json` for actual reproducible outputs. The stress scenarios share a generator family, so the runs are not independent real-world datasets or evidence of production performance.

## API contracts

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Local dashboard |
| GET | `/api/health` | Static service liveness |
| GET | `/api/summary` | Protocol, metrics, coverage, anomaly counts, group sensitivity |
| GET | `/api/dates` | Held-out dates and an illustrative default |
| GET | `/api/forecast?date=2024-11-01` | 24 aligned hourly forecasts, intervals, actuals and residual alerts |

Dates must be exact YYYY-MM-DD strings within complete held-out days. Invalid dates return HTTP 422. The API is an offline backtest viewer, not a prediction service for live operational input.

Example:

```bash
curl 'http://127.0.0.1:8766/api/forecast?date=2024-11-01'
```

## Repository structure

```text
gridpulse/
  series.py        Seeded scenario and data contract
  model.py         Cutoffs, lag features, baselines, model and calibration
  evaluation.py    Held-out metrics, sensitivity and repeated-seed runs
  api.py           FastAPI dashboard endpoints
  __main__.py      Benchmark, stress and serve CLI commands
static/
  index.html       Forecast dashboard
  style.css        Responsive visual system
  app.js           Offline SVG chart, metric cards and hourly audit
tests/             Data contract / leakage / metrics / API regression suite
artifacts/         Checked-in generated JSON outputs
ci/                Standalone-repository workflow template
```

## Design limitations and next steps

- The simulator contains one aggregate series, simplified temperature effects, and deliberately large injected outliers; it is not a substitute for historical grid telemetry.
- Weather forecast error is simulated from target weather; real forecast archives would be needed to validate actual issue-time covariates.
- No model tuning is performed against the final holdout. A future extension could use expanding-window validation within the training block and compare additional models (e.g., generalized additive or probabilistic temporal models).
- A global absolute-residual radius and global alert threshold do not adapt to peak load, drift, or differing weather regimes. Per-hour/regime calibration, online recalibration, and backtesting on a longer history should be investigated.
- Grouped day-block permutation indicates model sensitivity to disturbed feature alignment; correlated predictors and distribution shifts complicate interpretation. It is not causality or per-prediction attribution.
- The small in-memory demo has no authentication, persistent telemetry, production deployment, or live data ingestion. It runs on localhost. A real deployment would require data-quality checks, monitorable models, operational access controls, documented incident workflows, and independent validation.
- The browser static bundle uses native DOM/SVG and has no CDN dependencies. Browser assets and request contracts are exercised by API tests; visual cross-browser rendering is not claimed.

Dependencies use their respective licenses. This project is an AI-assisted portfolio prototype for learning and discussion, not a claim of commercial AI engineering experience or independent human authorship.

## Interview discussion prompts

1. Why is a random train/test split unsafe for hourly forecasting, and what information is available at a midnight issue time?
2. Why compare against seasonal-naive baselines instead of reporting an isolated model error?
3. What changes between one-day forecasts with rolling origins and a single seven-day forecast?
4. Why do calibrated intervals under-cover in some stress runs, and how would you evaluate recalibration?
5. What do the false-positive count and underforecasting bias tell you about operational deployment?
