"""Library Management System — Branch Neighborhood Housing Regression & MSE Evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


class InputValidationError(ValueError):
    """Raised when housing datasets, columns, parameters, or prediction inputs are invalid."""


@dataclass(frozen=True)
class RegressionReport:
    """Evaluation summary for a fitted linear regression model."""

    feature_cols: Tuple[str, ...]
    target_col: str
    train_rows: int
    test_rows: int
    coefficients: Dict[str, float]
    intercept: float
    train_mse: float
    test_mse: float
    test_rmse: float
    test_mae: float
    test_r2: float
    within_mse_threshold: bool


def load_housing_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load and validate a CSV housing dataset."""
    path = Path(csv_path)
    if not path.exists():
        raise InputValidationError(
            f"Input file not found: '{path}'. Provide a valid path to a CSV housing dataset."
        )
    if not path.is_file():
        raise InputValidationError(
            f"Input path '{path}' is a directory, not a CSV file."
        )
    if path.suffix.lower() != ".csv":
        raise InputValidationError(
            f"Unsupported file format '{path.suffix}' for '{path.name}'. Expected a '.csv' file."
        )
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise InputValidationError(
            f"Input CSV '{path.name}' is completely empty (no headers or data)."
        ) from exc
    except Exception as exc:
        raise InputValidationError(
            f"Could not read CSV '{path.name}': {exc}"
        ) from exc

    if df.empty:
        raise InputValidationError(
            f"Input CSV '{path.name}' has headers {list(df.columns)} but 0 data rows."
        )
    return df


def validate_regression_inputs(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str,
    test_size: float,
    max_acceptable_mse: float = 150.0,
) -> List[str]:
    """Validate DataFrame schema, numeric finite values, variance, and split configuration."""
    if not isinstance(df, pd.DataFrame):
        raise InputValidationError(
            f"Expected a pandas DataFrame, got {type(df).__name__}."
        )
    if df.empty:
        raise InputValidationError(
            "Input DataFrame is empty (0 rows). Provide at least 4 rows for regression."
        )

    features = list(feature_cols)
    if not features:
        raise InputValidationError("At least one feature column must be specified.")
    if len(set(features)) != len(features):
        raise InputValidationError(f"Duplicate feature columns are not allowed: {features}.")
    if target_col in features:
        raise InputValidationError(
            f"Target column '{target_col}' cannot also be included in feature_cols."
        )

    missing = [col for col in [*features, target_col] if col not in df.columns]
    if missing:
        raise InputValidationError(
            f"Missing required column(s): {missing}. Available columns: {list(df.columns)}."
        )

    for col in [*features, target_col]:
        if pd.api.types.is_bool_dtype(df[col]) or not pd.api.types.is_numeric_dtype(df[col]):
            raise InputValidationError(
                f"Column '{col}' must be numeric (non-boolean), got dtype '{df[col].dtype}'."
            )
        if df[col].isna().any():
            nan_count = int(df[col].isna().sum())
            raise InputValidationError(
                f"Column '{col}' contains {nan_count} missing (NaN) value(s). Clean or drop missing values first."
            )
        arr = df[col].to_numpy(dtype=np.float64)
        if not np.isfinite(arr).all():
            raise InputValidationError(
                f"Column '{col}' contains infinite (inf/-inf) values."
            )

    for col in features:
        if df[col].nunique(dropna=True) < 2:
            raise InputValidationError(
                f"Feature column '{col}' is constant (zero variance) and cannot support linear regression."
            )
        if col == "area_sqft" and (df[col] <= 0).any():
            raise InputValidationError(
                "Column 'area_sqft' contains non-positive values (<= 0)."
            )

    if (df[target_col] < 0).any():
        raise InputValidationError(
            f"Target column '{target_col}' contains negative values (< 0)."
        )

    if (
        isinstance(test_size, bool)
        or not isinstance(test_size, (int, float))
        or not np.isfinite(float(test_size))
        or not (0.0 < float(test_size) < 1.0)
    ):
        raise InputValidationError(
            f"Invalid test_size={test_size}. Must be strictly between 0 and 1 (e.g., 0.2)."
        )

    if (
        isinstance(max_acceptable_mse, bool)
        or not isinstance(max_acceptable_mse, (int, float))
        or not np.isfinite(float(max_acceptable_mse))
        or float(max_acceptable_mse) <= 0.0
    ):
        raise InputValidationError(
            f"Invalid max_acceptable_mse={max_acceptable_mse}. Must be a finite number > 0."
        )

    n_rows = len(df)
    n_test = int(np.ceil(n_rows * float(test_size)))
    n_train = n_rows - n_test
    if n_rows < 4 or n_train < 2 or n_test < 1:
        raise InputValidationError(
            f"Dataset has {n_rows} row(s), which is too small for test_size={test_size}. "
            "Provide at least 4 rows so train (>=2) and test (>=1) sets are valid."
        )

    return features


def train_and_evaluate(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str,
    test_size: float,
    random_state: int,
    fit_intercept: bool = True,
    max_acceptable_mse: float = 150.0,
) -> Tuple[LinearRegression, RegressionReport, pd.DataFrame]:
    """Fit Scikit-Learn LinearRegression and compute MSE, RMSE, MAE, and R2 metrics."""
    features = validate_regression_inputs(
        df=df,
        feature_cols=feature_cols,
        target_col=target_col,
        test_size=test_size,
        max_acceptable_mse=max_acceptable_mse,
    )

    x_data = df[features].to_numpy(dtype=np.float64)
    y_data = df[target_col].to_numpy(dtype=np.float64)

    x_train, x_test, y_train, y_test = train_test_split(
        x_data,
        y_data,
        test_size=float(test_size),
        random_state=random_state,
    )

    model = LinearRegression(fit_intercept=fit_intercept)
    model.fit(x_train, y_train)

    y_train_pred = model.predict(x_train)
    y_test_pred = model.predict(x_test)

    train_mse = float(mean_squared_error(y_train, y_train_pred))
    test_mse = float(mean_squared_error(y_test, y_test_pred))
    test_rmse = float(np.sqrt(test_mse))
    test_mae = float(mean_absolute_error(y_test, y_test_pred))
    test_r2 = float(r2_score(y_test, y_test_pred)) if len(y_test) >= 2 else float("nan")

    coef_map = {col: float(coef) for col, coef in zip(features, model.coef_)}
    report = RegressionReport(
        feature_cols=tuple(features),
        target_col=target_col,
        train_rows=len(x_train),
        test_rows=len(x_test),
        coefficients=coef_map,
        intercept=float(model.intercept_),
        train_mse=train_mse,
        test_mse=test_mse,
        test_rmse=test_rmse,
        test_mae=test_mae,
        test_r2=test_r2,
        within_mse_threshold=(test_mse <= float(max_acceptable_mse)),
    )

    eval_table = pd.DataFrame(x_test, columns=features)
    eval_table["actual_price_k"] = y_test
    eval_table["predicted_price_k"] = np.round(y_test_pred, 3)
    eval_table["squared_error"] = np.round((y_test - y_test_pred) ** 2, 3)
    return model, report, eval_table


def predict_housing_price(
    model: LinearRegression,
    feature_values: Sequence[float],
    feature_cols: Sequence[str],
) -> float:
    """Validate single-sample features and predict housing price."""
    if isinstance(feature_values, (str, bytes)) or not isinstance(feature_values, Sequence):
        raise InputValidationError(
            "Prediction feature values must be a sequence of numeric values."
        )
    if len(feature_values) != len(feature_cols):
        raise InputValidationError(
            f"Expected {len(feature_cols)} feature value(s) for {list(feature_cols)}, "
            f"got {len(feature_values)}."
        )
    if any(isinstance(v, bool) for v in feature_values):
        raise InputValidationError("Prediction feature values cannot be booleans.")
    try:
        arr = np.asarray(feature_values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InputValidationError(
            f"Prediction feature values must be numeric: {exc}"
        ) from exc

    if not np.isfinite(arr).all():
        raise InputValidationError("Prediction feature values must be finite numbers (no NaN/inf).")
    if "area_sqft" in feature_cols:
        area_idx = list(feature_cols).index("area_sqft")
        if arr[area_idx] <= 0:
            raise InputValidationError(
                f"Invalid area_sqft={arr[area_idx]}. House area must be strictly positive (> 0)."
            )
    if (arr < 0).any():
        raise InputValidationError(
            f"Prediction features cannot be negative, got {list(feature_values)}."
        )

    return float(model.predict(arr.reshape(1, -1))[0])


def summarize_by_branch(
    df: pd.DataFrame,
    branch_col: str,
    target_col: str,
) -> pd.DataFrame | None:
    """Aggregate average neighborhood housing prices per library branch if branch_col exists."""
    if branch_col not in df.columns:
        return None
    if df[branch_col].isna().any():
        raise InputValidationError(
            f"Branch column '{branch_col}' contains missing (NaN) values."
        )
    group_cols = [branch_col]
    if "branch_name" in df.columns and branch_col != "branch_name":
        group_cols.append("branch_name")
    summary = (
        df.groupby(group_cols, as_index=False)[target_col]
        .agg(listing_count="count", avg_price_k="mean", min_price_k="min", max_price_k="max")
        .sort_values(branch_col)
    )
    return summary.round(2)


def write_metrics_report(report: RegressionReport, output_path: Path | str) -> Path:
    """Persist regression evaluation metrics to JSON safely."""
    path = Path(output_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(report)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError as exc:
        raise InputValidationError(f"Unable to write metrics report to '{path}': {exc}") from exc
    return path
