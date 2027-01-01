"""Environment-variable (.env) configuration loader and validator for LMS Regression."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
from typing import Dict, Mapping, Tuple

_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}

REQUIRED_ENV_KEYS = (
    "LMS_APP_NAME",
    "LMS_DATA_PATH",
    "LMS_FEATURE_COLS",
    "LMS_TARGET_COL",
    "LMS_BRANCH_COL",
    "LMS_TEST_SIZE",
    "LMS_RANDOM_STATE",
    "LMS_FIT_INTERCEPT",
    "LMS_DEFAULT_PREDICT_VALUES",
    "LMS_MAX_ACCEPTABLE_MSE",
    "LMS_SAVE_REPORT",
    "LMS_OUTPUT_REPORT_PATH",
)


class ConfigError(ValueError):
    """Raised when the .env file or required environment variables are missing or invalid."""


def _strip_quotes(raw_value: str, line_no: int, key: str) -> str:
    """Unquote single/double-quoted .env values or trim inline comments on unquoted values."""
    value = raw_value.strip()
    if not value:
        return ""
    if value[0] in ("'", '"'):
        quote = value[0]
        if len(value) < 2 or value[-1] != quote:
            raise ConfigError(
                f"Malformed .env entry at line {line_no} for '{key}': unmatched {quote} quote."
            )
        return value[1:-1]

    comment_match = re.search(r"\s+#", value)
    if comment_match:
        value = value[: comment_match.start()].rstrip()
    return value


def parse_env_file(env_path: Path) -> Dict[str, str]:
    """Parse a .env file into a key-value mapping with strict syntax diagnostics."""
    if not env_path.exists():
        raise ConfigError(
            f"Environment file not found: '{env_path}'. "
            "Copy '.env.example' to '.env' or pass '--env-file <path>'."
        )
    if not env_path.is_file():
        raise ConfigError(f"Environment path '{env_path}' is a directory, not a file.")

    parsed: Dict[str, str] = {}
    content = env_path.read_text(encoding="utf-8-sig")
    for line_no, raw_line in enumerate(content.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            raise ConfigError(
                f"Malformed .env line {line_no} in '{env_path.name}': expected 'KEY=VALUE'."
            )
        key, raw_val = line.split("=", 1)
        key = key.strip()
        if not _ENV_KEY_RE.match(key):
            raise ConfigError(
                f"Invalid environment variable name '{key}' at line {line_no} in '{env_path.name}'."
            )
        parsed[key] = _strip_quotes(raw_val, line_no=line_no, key=key)
    return parsed


def load_env_mapping(
    env_file: Path | str | None = None,
    environ: Mapping[str, str] | None = None,
    require_env_file: bool = False,
) -> Dict[str, str]:
    """Combine .env entries with process environment variables (OS env takes precedence)."""
    merged: Dict[str, str] = {}
    if env_file is not None:
        env_path = Path(env_file)
        if env_path.exists() or require_env_file:
            merged.update(parse_env_file(env_path))
    active_env = os.environ if environ is None else environ
    for key, val in active_env.items():
        merged[key] = val
    return merged


def _require_non_empty(env: Mapping[str, str], key: str) -> str:
    val = env.get(key)
    if val is None or val.strip() == "":
        raise ConfigError(
            f"Missing required environment variable '{key}'. "
            "Configure it in '.env' (see '.env.example') or export it in your shell."
        )
    return val.strip()


def _parse_bool(env: Mapping[str, str], key: str) -> bool:
    raw = _require_non_empty(env, key).lower()
    if raw in _TRUE_VALUES:
        return True
    if raw in _FALSE_VALUES:
        return False
    raise ConfigError(
        f"Invalid boolean for '{key}': '{raw}'. Expected one of {sorted(_TRUE_VALUES | _FALSE_VALUES)}."
    )


def _parse_int(env: Mapping[str, str], key: str, min_value: int = 0) -> int:
    raw = _require_non_empty(env, key)
    try:
        parsed = int(raw)
    except ValueError as exc:
        raise ConfigError(f"Invalid integer for '{key}': '{raw}'.") from exc
    if parsed < min_value:
        raise ConfigError(f"Environment variable '{key}' must be >= {min_value}, got {parsed}.")
    return parsed


def _parse_float(env: Mapping[str, str], key: str) -> float:
    raw = _require_non_empty(env, key)
    try:
        parsed = float(raw)
    except ValueError as exc:
        raise ConfigError(f"Invalid float for '{key}': '{raw}'.") from exc
    if not math.isfinite(parsed):
        raise ConfigError(f"Environment variable '{key}' must be a finite number, got '{raw}'.")
    return parsed


def _parse_csv_list(env: Mapping[str, str], key: str) -> Tuple[str, ...]:
    raw = _require_non_empty(env, key)
    items = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not items:
        raise ConfigError(f"Environment variable '{key}' must contain at least one comma-separated item.")
    if len(set(items)) != len(items):
        raise ConfigError(f"Environment variable '{key}' contains duplicate entries: {list(items)}.")
    return items


def _parse_float_list(env: Mapping[str, str], key: str) -> Tuple[float, ...]:
    raw = _require_non_empty(env, key)
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ConfigError(f"Environment variable '{key}' must contain at least one numeric value.")
    values = []
    for part in parts:
        try:
            num = float(part)
        except ValueError as exc:
            raise ConfigError(f"Invalid numeric entry '{part}' in '{key}'.") from exc
        if not math.isfinite(num):
            raise ConfigError(f"Non-finite number '{part}' in '{key}'.")
        values.append(num)
    return tuple(values)


def _resolve_project_path(raw_path: str, project_root: Path) -> Path:
    candidate = Path(raw_path)
    return candidate if candidate.is_absolute() else (project_root / candidate)


@dataclass(frozen=True)
class RegressionSettings:
    """Typed application settings loaded strictly from .env and environment variables."""

    app_name: str
    data_path: Path
    feature_cols: Tuple[str, ...]
    target_col: str
    branch_col: str
    test_size: float
    random_state: int
    fit_intercept: bool
    default_predict_values: Tuple[float, ...]
    max_acceptable_mse: float
    save_report: bool
    output_report_path: Path

    @classmethod
    def from_env(
        cls,
        project_root: Path,
        env_file: Path | str | None = None,
        environ: Mapping[str, str] | None = None,
        require_env_file: bool = False,
    ) -> "RegressionSettings":
        """Load and validate all settings from .env and OS environment variables."""
        env = load_env_mapping(
            env_file=env_file,
            environ=environ,
            require_env_file=require_env_file,
        )

        missing_keys = [k for k in REQUIRED_ENV_KEYS if not env.get(k, "").strip()]
        if missing_keys:
            raise ConfigError(
                f"Missing required environment variable(s): {missing_keys}. "
                "Define them in '.env' (see '.env.example') or export them in the environment."
            )

        app_name = _require_non_empty(env, "LMS_APP_NAME")
        data_path = _resolve_project_path(_require_non_empty(env, "LMS_DATA_PATH"), project_root)
        feature_cols = _parse_csv_list(env, "LMS_FEATURE_COLS")
        target_col = _require_non_empty(env, "LMS_TARGET_COL")
        branch_col = _require_non_empty(env, "LMS_BRANCH_COL")

        if target_col in feature_cols:
            raise ConfigError(
                f"Invalid configuration: LMS_TARGET_COL ('{target_col}') cannot appear in LMS_FEATURE_COLS."
            )

        test_size = _parse_float(env, "LMS_TEST_SIZE")
        if not (0.0 < test_size < 1.0):
            raise ConfigError(
                f"Invalid LMS_TEST_SIZE={test_size}. Must be strictly between 0 and 1."
            )

        random_state = _parse_int(env, "LMS_RANDOM_STATE", min_value=0)
        fit_intercept = _parse_bool(env, "LMS_FIT_INTERCEPT")
        default_predict_values = _parse_float_list(env, "LMS_DEFAULT_PREDICT_VALUES")
        if len(default_predict_values) != len(feature_cols):
            raise ConfigError(
                f"LMS_DEFAULT_PREDICT_VALUES count ({len(default_predict_values)}) must match "
                f"LMS_FEATURE_COLS count ({len(feature_cols)}: {list(feature_cols)})."
            )

        max_acceptable_mse = _parse_float(env, "LMS_MAX_ACCEPTABLE_MSE")
        if max_acceptable_mse <= 0.0:
            raise ConfigError(
                f"Invalid LMS_MAX_ACCEPTABLE_MSE={max_acceptable_mse}. Must be strictly > 0."
            )

        save_report = _parse_bool(env, "LMS_SAVE_REPORT")
        output_report_path = _resolve_project_path(
            _require_non_empty(env, "LMS_OUTPUT_REPORT_PATH"), project_root
        )

        return cls(
            app_name=app_name,
            data_path=data_path,
            feature_cols=feature_cols,
            target_col=target_col,
            branch_col=branch_col,
            test_size=test_size,
            random_state=random_state,
            fit_intercept=fit_intercept,
            default_predict_values=default_predict_values,
            max_acceptable_mse=max_acceptable_mse,
            save_report=save_report,
            output_report_path=output_report_path,
        )
