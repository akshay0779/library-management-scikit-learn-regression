"""CLI runner for Day 7 Task 1: LMS Neighborhood Housing Price Linear Regression."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.housing_regression import (
    InputValidationError,
    load_housing_csv,
    predict_housing_price,
    summarize_by_branch,
    train_and_evaluate,
    write_metrics_report,
)
from src.settings import ConfigError, RegressionSettings


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments; defaults come from .env / environment variables."""
    parser = argparse.ArgumentParser(
        description="Train a Scikit-Learn LinearRegression model for LMS branch housing valuation."
    )
    parser.add_argument(
        "--env-file",
        default=None,
        help="Path to .env file (defaults to LMS_ENV_FILE or <project_root>/.env).",
    )
    parser.add_argument("--input", default=None, help="Override LMS_DATA_PATH.")
    parser.add_argument("--features", nargs="+", default=None, help="Override LMS_FEATURE_COLS.")
    parser.add_argument("--target", default=None, help="Override LMS_TARGET_COL.")
    parser.add_argument("--test-size", type=float, default=None, help="Override LMS_TEST_SIZE.")
    parser.add_argument("--seed", type=int, default=None, help="Override LMS_RANDOM_STATE.")
    parser.add_argument(
        "--predict",
        nargs="+",
        type=float,
        default=None,
        help="Override LMS_DEFAULT_PREDICT_VALUES for a sample house prediction.",
    )
    parser.add_argument(
        "--save-report",
        action="store_true",
        default=None,
        help="Force saving metrics JSON report to LMS_OUTPUT_REPORT_PATH.",
    )
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    """Load environment settings, train regression, report MSE metrics, and predict."""
    args = parse_args(argv)
    env_file = args.env_file or os.environ.get("LMS_ENV_FILE") or str(ROOT / ".env")

    try:
        settings = RegressionSettings.from_env(project_root=ROOT, env_file=env_file)
    except ConfigError as exc:
        print(f"[CONFIG ERROR] {exc}", file=sys.stderr)
        return 2

    data_path = Path(args.input) if args.input is not None else settings.data_path
    feature_cols = tuple(args.features) if args.features is not None else settings.feature_cols
    target_col = args.target if args.target is not None else settings.target_col
    test_size = args.test_size if args.test_size is not None else settings.test_size
    random_state = args.seed if args.seed is not None else settings.random_state
    save_report = settings.save_report if args.save_report is None else True

    if args.predict is not None:
        sample_values = tuple(args.predict)
    elif feature_cols == settings.feature_cols:
        sample_values = settings.default_predict_values
    else:
        sample_values = None

    try:
        df = load_housing_csv(data_path)
        model, report, eval_table = train_and_evaluate(
            df=df,
            feature_cols=feature_cols,
            target_col=target_col,
            test_size=test_size,
            random_state=random_state,
            fit_intercept=settings.fit_intercept,
            max_acceptable_mse=settings.max_acceptable_mse,
        )
        branch_summary = summarize_by_branch(df, settings.branch_col, target_col)
        sample_pred = (
            predict_housing_price(model, sample_values, report.feature_cols)
            if sample_values is not None
            else None
        )
        saved_path = (
            write_metrics_report(report, settings.output_report_path) if save_report else None
        )
    except InputValidationError as exc:
        print(f"[INPUT ERROR] {exc}", file=sys.stderr)
        return 1

    print(f"=== {settings.app_name} ===")
    print(f"Dataset          : {data_path}")
    print(f"Features         : {list(report.feature_cols)}")
    print(f"Target           : {report.target_col}")
    print(f"Fit Intercept    : {settings.fit_intercept}")
    print(f"Train / Test     : {report.train_rows} / {report.test_rows} rows")
    print(f"Coefficients     : { {k: round(v, 4) for k, v in report.coefficients.items()} }")
    print(f"Intercept        : {report.intercept:.4f}")
    print(f"Train MSE        : {report.train_mse:.4f}")
    print(f"Test MSE         : {report.test_mse:.4f} (threshold <= {settings.max_acceptable_mse:.2f}: {'PASS' if report.within_mse_threshold else 'EXCEEDED'})")
    print(f"Test RMSE        : {report.test_rmse:.4f}")
    print(f"Test MAE         : {report.test_mae:.4f}")
    print(f"Test R2          : {report.test_r2:.6f}")

    if branch_summary is not None:
        print("\nLibrary Branch Catchments:")
        print(branch_summary.to_string(index=False))

    print("\nTest Set Predictions:")
    print(eval_table.to_string(index=False))

    if sample_pred is not None and sample_values is not None:
        print(
            f"\nSample Prediction for {dict(zip(report.feature_cols, sample_values))}: "
            f"${sample_pred:.2f}k"
        )
    if saved_path is not None:
        print(f"Saved Metrics    : {saved_path}")

    print("\nREGRESSION CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
