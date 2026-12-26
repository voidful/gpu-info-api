"""
Validation module for GPU Info API.

Contains functions to validate data quality and output format.
"""
import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Tuple

import pandas as pd

from config import REQUIRED_FIELDS, MIN_EXPECTED_GPUS
from lookup import meaningful, model_names

logger = logging.getLogger(__name__)


class ValidationError(Exception):
    """Custom exception for validation failures."""
    pass


def validate_dataframe(df: pd.DataFrame, vendor: str) -> Tuple[bool, List[str]]:
    """
    Validate a DataFrame for completeness and quality.
    
    Args:
        df: DataFrame to validate
        vendor: Vendor name for logging context
        
    Returns:
        Tuple of (is_valid, list_of_warnings)
    """
    warnings = []
    
    if df.empty:
        warnings.append(f"{vendor}: DataFrame is empty")
        return False, warnings
    
    # Check for reasonable number of rows
    if len(df) < 5:
        warnings.append(f"{vendor}: Only {len(df)} rows found (expected more)")
    
    # Check for duplicate columns
    duplicate_cols = df.columns[df.columns.duplicated()].tolist()
    if duplicate_cols:
        warnings.append(f"{vendor}: Duplicate columns found: {duplicate_cols}")
    
    # Check for completely empty columns
    empty_cols = df.columns[df.isna().all()].tolist()
    if empty_cols:
        logger.debug(f"{vendor}: Empty columns will be dropped: {empty_cols}")
    
    return True, warnings


def _record_errors(record, key):
    if not isinstance(key, str) or not key.strip():
        yield "Empty GPU key"
    if not isinstance(record, dict):
        yield f"{key}: expected a record object"
        return
    for field in REQUIRED_FIELDS:
        value = record.get(field)
        if not isinstance(value, str) or not meaningful(value):
            yield f"{key}: Missing required field '{field}' or invalid value"
    if not any(model_names(record)):
        yield f"{key}: missing model or code name"


def validate_gpu_record(record: Dict[str, Any], key: str) -> Tuple[bool, List[str]]:
    """Report schema failures and non-fatal quality warnings for one row."""
    warnings = list(_record_errors(record, key))
    if isinstance(record, dict):
        vendor = record.get("Vendor")
        if isinstance(vendor, str) and meaningful(vendor) and vendor not in ["NVIDIA", "AMD", "Intel"]:
            warnings.append(f"{key}: Unknown vendor '{vendor}'")
        count = sum(k != "Vendor" and meaningful(v) for k, v in record.items())
        if count < 3:
            warnings.append(f"{key}: Very sparse record (only {count} fields)")
    return not warnings, warnings


def _validate_records(data):
    if not isinstance(data, dict) or not data:
        raise ValidationError("Expected a nonempty GPU object keyed by identifier")
    errors = [error for key, row in data.items() for error in _record_errors(row, key)]
    if errors:
        example = "; ".join(errors[:5])
        raise ValidationError(f"{len(errors)} record error(s). {example}")


def validate_output(data: Dict[str, Dict[str, Any]], output_path: Path) -> bool:
    """Apply the full-size safeguard only to generated snapshots."""
    _validate_records(data)
    if len(data) < MIN_EXPECTED_GPUS:
        raise ValidationError(
            f"Output has {len(data)} GPUs but expected at least {MIN_EXPECTED_GPUS}. "
            "Wiki structure may have changed."
        )
    for key, row in data.items():
        for warning in validate_gpu_record(row, key)[1]:
            logger.warning(warning)
    try:
        json.dumps(data, default=str, allow_nan=False)
    except (ValueError, TypeError) as exc:
        raise ValidationError(f"Output data is not JSON serializable: {exc}") from exc
    return True


def _unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValidationError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValidationError(f"Invalid JSON number: {value}")


def validate_json_file(json_path: Path) -> bool:
    """Check the schema of every entry, including in small user-supplied files."""
    if not json_path.exists():
        raise ValidationError(f"File not found: {json_path}")
    try:
        with json_path.open(encoding="utf-8-sig") as f:
            data = json.load(f, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (ValueError, OSError) as exc:
        raise ValidationError(f"Cannot read JSON: {exc}") from exc
    _validate_records(data)
    logger.info("Validated %s records", len(data))
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check GPU records for vendor and model or codename.")
    parser.add_argument("file", type=Path, help="Path to a GPU JSON object")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    try:
        validate_json_file(args.file)
        print("Validation successful")
    except ValidationError as exc:
        parser.exit(1, f"Validation failed: {exc}\n")
