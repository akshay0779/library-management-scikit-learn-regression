"""Automated main and edge-case tests for Day 7 LMS Housing Linear Regression."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.run_regression import main as cli_main
from src.housing_regression import (
    InputValidationError,
    load_housing_csv,
    predict_housing_price,
    summarize_by_branch,
    train_and_evaluate,
)
from src.settings import ConfigError, RegressionSettings, load_env_mapping, parse_env_file

ROOT = Path(__file__).resolve().parents[1]


class TestEnvSettings(unittest.TestCase):
    """Test Level 7 externalized .env / environment variable configuration and edge cases."""

    def test_loads_default_project_env_file(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            settings = RegressionSettings.from_env(project_root=ROOT, env_file=ROOT / ".env", require_env_file=True)
        self.assertEqual(settings.feature_cols, ("area_sqft",))
        self.assertEqual(settings.target_col, "price_k")
        self.assertAlmostEqual(settings.test_size, 0.2)
        self.assertEqual(settings.random_state, 42)
        self.assertTrue(settings.fit_intercept)

    def test_os_environ_overrides_dotenv(self) -> None:
        with patch.dict(
            os.environ,
            {
                "LMS_FEATURE_COLS": "area_sqft,bedrooms",
                "LMS_DEFAULT_PREDICT_VALUES": "2100,4",
                "LMS_TEST_SIZE": "0.25",
                "LMS_FIT_INTERCEPT": "false",
            },
            clear=False,
        ):
            settings = RegressionSettings.from_env(project_root=ROOT, env_file=ROOT / ".env")
        self.assertEqual(settings.feature_cols, ("area_sqft", "bedrooms"))
        self.assertEqual(settings.default_predict_values, (2100.0, 4.0))
        self.assertAlmostEqual(settings.test_size, 0.25)
        self.assertFalse(settings.fit_intercept)

    def test_missing_required_env_var_raises_config_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text("LMS_APP_NAME=Test\n", encoding="utf-8")
            with self.assertRaises(ConfigError) as ctx:
                RegressionSettings.from_env(project_root=Path(tmp), env_file=env_path, environ={})
            self.assertIn("Missing required environment variable(s)", str(ctx.exception))

    def test_malformed_dotenv_lines_and_quotes_raise_config_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_line = Path(tmp) / "bad.env"
            bad_line.write_text("NOT_A_KEY_VALUE_LINE\n", encoding="utf-8")
            with self.assertRaises(ConfigError) as ctx_line:
                parse_env_file(bad_line)
            self.assertIn("Malformed .env line 1", str(ctx_line.exception))

            bad_quote = Path(tmp) / "quote.env"
            bad_quote.write_text('LMS_APP_NAME="Unclosed string\n', encoding="utf-8")
            with self.assertRaises(ConfigError) as ctx_quote:
                parse_env_file(bad_quote)
            self.assertIn("unmatched", str(ctx_quote.exception))

            bad_key = Path(tmp) / "badkey.env"
            bad_key.write_text("123BAD=hello\n", encoding="utf-8")
            with self.assertRaises(ConfigError) as ctx_key:
                parse_env_file(bad_key)
            self.assertIn("Invalid environment variable name", str(ctx_key.exception))

    def test_dotenv_supports_export_comments_and_inline_comments(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text(
                "\n# Header comment\n"
                'export LMS_APP_NAME="Library System #1"\n'
                "LMS_TEST_SIZE=0.25 # split ratio\n",
                encoding="utf-8",
            )
            parsed = load_env_mapping(env_file=env_path, environ={}, require_env_file=True)
            self.assertEqual(parsed["LMS_APP_NAME"], "Library System #1")
            self.assertEqual(parsed["LMS_TEST_SIZE"], "0.25")

    def test_invalid_env_value_ranges_and_mismatched_predict_count(self) -> None:
        base_env = parse_env_file(ROOT / ".env")

        bad_split = {**base_env, "LMS_TEST_SIZE": "1.5"}
        with self.assertRaises(ConfigError) as ctx_split:
            RegressionSettings.from_env(project_root=ROOT, environ=bad_split)
        self.assertIn("LMS_TEST_SIZE", str(ctx_split.exception))

        bad_bool = {**base_env, "LMS_FIT_INTERCEPT": "maybe"}
        with self.assertRaises(ConfigError) as ctx_bool:
            RegressionSettings.from_env(project_root=ROOT, environ=bad_bool)
        self.assertIn("Invalid boolean", str(ctx_bool.exception))

        bad_mismatch = {**base_env, "LMS_FEATURE_COLS": "area_sqft,bedrooms", "LMS_DEFAULT_PREDICT_VALUES": "2000"}
        with self.assertRaises(ConfigError) as ctx_mismatch:
            RegressionSettings.from_env(project_root=ROOT, environ=bad_mismatch)
        self.assertIn("must match", str(ctx_mismatch.exception))

        bad_overlap = {**base_env, "LMS_FEATURE_COLS": "area_sqft,price_k"}
        with self.assertRaises(ConfigError) as ctx_overlap:
            RegressionSettings.from_env(project_root=ROOT, environ=bad_overlap)
        self.assertIn("cannot appear in LMS_FEATURE_COLS", str(ctx_overlap.exception))


class TestHousingRegression(unittest.TestCase):
    """Test main regression workflow, MSE calculations, and dataset/prediction edge cases."""

    def setUp(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.settings = RegressionSettings.from_env(project_root=ROOT, env_file=ROOT / ".env")
        self.df = load_housing_csv(self.settings.data_path)

    def test_simple_linear_regression_exact_line_zero_mse(self) -> None:
        synthetic = pd.DataFrame(
            {
                "area_sqft": [1000.0, 1200.0, 1400.0, 1600.0, 1800.0, 2000.0, 2200.0, 2400.0],
                "price_k": [250.0, 290.0, 330.0, 370.0, 410.0, 450.0, 490.0, 530.0],
            }
        )
        model, report, _ = train_and_evaluate(
            synthetic,
            feature_cols=["area_sqft"],
            target_col="price_k",
            test_size=0.25,
            random_state=42,
        )
        self.assertAlmostEqual(report.coefficients["area_sqft"], 0.2, places=6)
        self.assertAlmostEqual(report.intercept, 50.0, places=6)
        self.assertAlmostEqual(report.test_mse, 0.0, places=8)
        self.assertAlmostEqual(report.test_r2, 1.0, places=8)
        self.assertTrue(report.within_mse_threshold)
        self.assertAlmostEqual(predict_housing_price(model, [1500.0], ["area_sqft"]), 350.0, places=6)

    def test_lms_housing_dataset_simple_and_multi_feature_mse(self) -> None:
        model_simple, report_simple, eval_df = train_and_evaluate(
            self.df,
            feature_cols=self.settings.feature_cols,
            target_col=self.settings.target_col,
            test_size=self.settings.test_size,
            random_state=self.settings.random_state,
            fit_intercept=self.settings.fit_intercept,
            max_acceptable_mse=self.settings.max_acceptable_mse,
        )
        self.assertGreater(report_simple.test_r2, 0.98)
        self.assertLess(report_simple.test_mse, 50.0)
        self.assertTrue(report_simple.within_mse_threshold)
        self.assertEqual(len(eval_df), report_simple.test_rows)

        pred = predict_housing_price(
            model_simple, self.settings.default_predict_values, self.settings.feature_cols
        )
        self.assertTrue(420.0 < pred < 475.0)

        branch_df = summarize_by_branch(self.df, self.settings.branch_col, self.settings.target_col)
        self.assertIsNotNone(branch_df)
        self.assertEqual(len(branch_df), 4)

        _, report_multi, _ = train_and_evaluate(
            self.df,
            feature_cols=["area_sqft", "bedrooms", "distance_to_library_km"],
            target_col=self.settings.target_col,
            test_size=self.settings.test_size,
            random_state=self.settings.random_state,
        )
        self.assertGreater(report_multi.test_r2, 0.98)

    def test_edge_cases_csv_files_and_tiny_or_constant_data(self) -> None:
        with self.assertRaises(InputValidationError):
            load_housing_csv(ROOT / "data")  # directory instead of file

        with tempfile.TemporaryDirectory() as tmp:
            empty_file = Path(tmp) / "empty.csv"
            empty_file.write_text("", encoding="utf-8")
            with self.assertRaises(InputValidationError) as ctx_empty:
                load_housing_csv(empty_file)
            self.assertIn("completely empty", str(ctx_empty.exception))

            headers_only = Path(tmp) / "headers_only.csv"
            headers_only.write_text("area_sqft,price_k\n", encoding="utf-8")
            with self.assertRaises(InputValidationError) as ctx_rows:
                load_housing_csv(headers_only)
            self.assertIn("0 data rows", str(ctx_rows.exception))

        tiny = pd.DataFrame({"area_sqft": [1000.0, 1200.0, 1400.0], "price_k": [200.0, 240.0, 280.0]})
        with self.assertRaises(InputValidationError) as ctx_tiny:
            train_and_evaluate(tiny, ["area_sqft"], "price_k", test_size=0.2, random_state=42)
        self.assertIn("too small", str(ctx_tiny.exception))

        constant = pd.DataFrame(
            {"area_sqft": [1500.0, 1500.0, 1500.0, 1500.0, 1500.0], "price_k": [300.0, 310.0, 320.0, 330.0, 340.0]}
        )
        with self.assertRaises(InputValidationError) as ctx_const:
            train_and_evaluate(constant, ["area_sqft"], "price_k", test_size=0.2, random_state=42)
        self.assertIn("zero variance", str(ctx_const.exception))

    def test_edge_cases_inf_bool_duplicate_features_and_predictions(self) -> None:
        inf_df = self.df.copy()
        inf_df["area_sqft"] = inf_df["area_sqft"].astype(float)
        inf_df.loc[1, "area_sqft"] = np.inf
        with self.assertRaises(InputValidationError) as ctx_inf:
            train_and_evaluate(inf_df, ["area_sqft"], "price_k", test_size=0.2, random_state=42)
        self.assertIn("infinite", str(ctx_inf.exception))

        with self.assertRaises(InputValidationError) as ctx_dup:
            train_and_evaluate(self.df, ["area_sqft", "area_sqft"], "price_k", test_size=0.2, random_state=42)
        self.assertIn("Duplicate feature columns", str(ctx_dup.exception))

        model, report, _ = train_and_evaluate(self.df, ["area_sqft"], "price_k", test_size=0.2, random_state=42)
        with self.assertRaises(InputValidationError):
            predict_housing_price(model, [0.0], report.feature_cols)
        with self.assertRaises(InputValidationError):
            predict_housing_price(model, [True], report.feature_cols)
        with self.assertRaises(InputValidationError):
            predict_housing_price(model, [float("nan")], report.feature_cols)
        with self.assertRaises(InputValidationError):
            predict_housing_price(model, [2000.0, 3.0], report.feature_cols)

    def test_cli_runs_from_env_writes_report_and_returns_expected_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "metrics.json"
            with patch.dict(os.environ, {"LMS_OUTPUT_REPORT_PATH": str(report_path)}, clear=False):
                code = cli_main(["--save-report"])
            self.assertEqual(code, 0)
            self.assertTrue(report_path.exists())
            saved = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertIn("test_mse", saved)

            missing_env = Path(tmp) / "missing.env"
            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(cli_main(["--env-file", str(missing_env)]), 2)

        self.assertEqual(cli_main(["--input", str(ROOT / "data" / "missing.csv")]), 1)
        self.assertEqual(cli_main(["--predict", "-100"]), 1)


if __name__ == "__main__":
    unittest.main()
