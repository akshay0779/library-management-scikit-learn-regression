# Design Notes — Day 7 LMS Housing Regression

## 1. Externalized Configuration (Level 7)
- **Requirement:** Move settings out of the code into environment variables (`.env` only).
- **Approach:** `src/settings.py` implements a self-contained `.env` parser (`parse_env_file`) and typed `RegressionSettings.from_env()` loader without third-party dependencies (`python-dotenv` is not required).
- **Precedence:** OS environment variables (`os.environ`) override `.env` entries, matching 12-factor app behavior so CI/CD or shell overrides work without modifying `.env`.
- **Fail-Fast Validation:** Missing keys, malformed `KEY=VALUE` lines, unmatched quotes, invalid booleans, out-of-range `LMS_TEST_SIZE`, mismatched `LMS_DEFAULT_PREDICT_VALUES` lengths, and overlapping feature/target columns all raise `ConfigError` before model training begins.

## 2. Library Management System (LMS) Domain Integration
- Public library systems evaluate neighborhood real-estate valuations (`price_k`) around branch catchments (`BR-01 Central Library`, `BR-02 Northgate Branch`, `BR-03 Riverside Branch`, `BR-04 Oakridge Branch`) alongside branch proximity (`distance_to_library_km`).
- `summarize_by_branch()` produces a branch-level catchment summary while keeping the core Scikit-Learn regression pipeline clean and modular.

## 3. Model & Metrics Choice
- **Simple Linear Regression (`LinearRegression`):** By setting `LMS_FEATURE_COLS=area_sqft`, the pipeline fits a transparent 1-feature linear regression model (`price_k ≈ slope * area_sqft + intercept`). Switching `LMS_FEATURE_COLS` to multiple features works without changing code.
- **MSE Primary Metric:** Mean Squared Error (`mean_squared_error`) is reported on both train and test splits (to check generalization vs. overfitting) and checked against `LMS_MAX_ACCEPTABLE_MSE`. RMSE, MAE, and R² complement MSE for interpretability in `$k` units.

## 4. Error Handling & Edge Cases Covered
- **Distinct Exit Codes:** CLI returns `2` (`[CONFIG ERROR]`) for environment/configuration failures and `1` (`[INPUT ERROR]`) for file/schema/prediction validation errors.
- **Edge Cases Tested:**
  - Empty CSV files, header-only CSVs, directories passed as CSV paths, non-`.csv` extensions.
  - Tiny datasets (`< 4` rows), zero-variance (constant) features, NaN/Inf/boolean columns, duplicate feature columns, negative target or area `<= 0`.
  - Malformed `.env` syntax, missing keys, invalid ranges, and OS environment overrides.
