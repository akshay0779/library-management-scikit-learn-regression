# [Day 7 · Task 1] Scikit-Learn Regression: Library Management System

**Level 7 — Externalized Environment Configuration (`.env`)**

This project applies **Scikit-Learn Simple Linear Regression** and **MSE evaluation** to a **Library Management System (LMS)** branch-planning module: estimating neighborhood housing prices (`price_k`) across library branch catchments (`BR-01` through `BR-04`) to support library expansion and patron-area analysis.

In accordance with **Level 7**, all runtime settings (dataset path, feature/target/branch columns, split ratio, random seed, intercept option, default prediction input, MSE threshold, and report output path) are moved out of the application code into **environment variables** (`.env` / OS environment).

---

## Project Structure
- `.env` & `.env.example` — Environment variable configuration (`.env` is gitignored; `.env.example` documents all required keys).
- `data/library_housing_prices.csv` — 36 housing records across 4 LMS library branches (`branch_id`, `branch_name`, `area_sqft`, `bedrooms`, `bathrooms`, `age_years`, `distance_to_library_km`, `price_k`).
- `src/settings.py` — Zero-dependency `.env` parser, OS-env override merger, strict type/range validator, and `ConfigError`.
- `src/housing_regression.py` — Input validation (`InputValidationError`), `LinearRegression` training, MSE/RMSE/MAE/R² metrics, branch catchment summary, and JSON metrics export.
- `scripts/run_regression.py` — CLI entry point reading settings from `.env` / environment variables with optional flag overrides and structured exit codes (`0` success, `1` input error, `2` config error).
- `tests/test_housing_regression.py` — Automated unit and edge-case tests (`unittest` / `pytest`).
- `DESIGN_NOTES.md` — Architectural and modeling design notes.

---

## Environment Variables (`.env`)

| Variable | Description | Example |
|---|---|---|
| `LMS_APP_NAME` | Display title for the LMS module | `"Library Management System - Branch Housing Valuation"` |
| `LMS_DATA_PATH` | Path to the CSV housing dataset | `data/library_housing_prices.csv` |
| `LMS_FEATURE_COLS` | Comma-separated feature columns (`area_sqft` for simple regression) | `area_sqft` |
| `LMS_TARGET_COL` | Numeric target column | `price_k` |
| `LMS_BRANCH_COL` | Library branch identifier column | `branch_id` |
| `LMS_TEST_SIZE` | Test split fraction strictly in `(0, 1)` | `0.2` |
| `LMS_RANDOM_STATE` | Non-negative random seed | `42` |
| `LMS_FIT_INTERCEPT` | Whether `LinearRegression` fits an intercept (`true`/`false`) | `true` |
| `LMS_DEFAULT_PREDICT_VALUES` | Comma-separated sample values matching `LMS_FEATURE_COLS` | `2000` |
| `LMS_MAX_ACCEPTABLE_MSE` | Maximum MSE threshold for health check (`> 0`) | `150.0` |
| `LMS_SAVE_REPORT` | Save JSON metrics report automatically (`true`/`false`) | `false` |
| `LMS_OUTPUT_REPORT_PATH` | Output path for the JSON metrics report | `output/regression_metrics.json` |

---

## How to Run

### 1. Configure Environment Variables
```bash
cp .env.example .env
```
*(A pre-populated `.env` is already included locally for immediate runs; edit `.env` or export variables in your shell to override any setting.)*

### 2. Run Linear Regression & Measure MSE
```bash
python scripts/run_regression.py
```

Override settings via OS environment variables (no code edits needed):
```bash
# PowerShell
$env:LMS_FEATURE_COLS="area_sqft,bedrooms,distance_to_library_km"
$env:LMS_DEFAULT_PREDICT_VALUES="2200,4,1.1"
python scripts/run_regression.py
```

Or pass one-off CLI flags:
```bash
python scripts/run_regression.py --features area_sqft --predict 2200 --save-report
```

### 3. Error-Handling Examples
```bash
# Missing dataset -> exits with code 1 and [INPUT ERROR]
python scripts/run_regression.py --input data/missing.csv

# Invalid negative area prediction -> exits with code 1 and [INPUT ERROR]
python scripts/run_regression.py --predict -500

# Missing .env / unset required env vars -> exits with code 2 and [CONFIG ERROR]
python scripts/run_regression.py --env-file missing.env
```

### 4. Run Automated & Edge-Case Tests
```bash
pytest -v
# or
python -m unittest discover -s tests -v
```

---

## Design Notes Summary
See [`DESIGN_NOTES.md`](DESIGN_NOTES.md) for full details:
1. **Strict Externalized Settings (`src/settings.py`):** No dataset paths, column names, split ratios, or prediction defaults are hardcoded inside application logic; `RegressionSettings.from_env()` fails loudly with `ConfigError` if any required environment variable is missing or malformed.
2. **Simple Linear Regression + MSE Metrics:** Defaults to `area_sqft -> price_k` for interpretable simple linear regression (`price_k = coef * area_sqft + intercept`) and evaluates Train/Test **MSE** alongside RMSE, MAE, R², and a configurable `LMS_MAX_ACCEPTABLE_MSE` threshold.
3. **Clear Error Boundaries:** Configuration mistakes return exit code `2` (`[CONFIG ERROR]`), while dataset/prediction input mistakes return exit code `1` (`[INPUT ERROR]`), preventing raw tracebacks on expected failures.
