"""
Feature Consistency Validator.
Compares live feature vectors against the training schema to prevent
silent inference corruption. Must be run before every live CatBoost inference.
"""
import os
import json
import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Tuple, Any

logger = logging.getLogger(__name__)

_SCHEMA_PATH = os.path.join(os.path.dirname(__file__), '..', 'feature_schema.json')

with open(_SCHEMA_PATH, 'r') as f:
    TRAINING_SCHEMA = json.load(f)

EXPECTED_FEATURES = TRAINING_SCHEMA['feature_order']
EXPECTED_DTYPES = TRAINING_SCHEMA['dtypes']
MEDIANS = TRAINING_SCHEMA['medians']


class FeatureValidationError(Exception):
    pass


def validate_feature_vector(df: pd.DataFrame) -> Tuple[bool, Dict[str, Any]]:
    """
    Validates a live feature DataFrame against training schema.
    
    Returns:
        (is_valid, report_dict)
        
    is_valid=True means inference can proceed safely.
    is_valid=False means serious structural mismatch was found.
    """
    issues = []
    warnings = []
    auto_fixed = []

    # --- 1. Column Count Check ---
    if len(df.columns) != len(EXPECTED_FEATURES):
        issues.append(
            f"Column count mismatch: got {len(df.columns)}, expected {len(EXPECTED_FEATURES)}"
        )

    # --- 2. Missing Columns Check ---
    missing_cols = [f for f in EXPECTED_FEATURES if f not in df.columns]
    if missing_cols:
        issues.append(f"Missing columns: {missing_cols}")
        # Auto-fix: inject median values
        for col in missing_cols:
            df[col] = MEDIANS.get(col, 0.0)
            auto_fixed.append(f"{col} → median({MEDIANS.get(col, 0.0):.4f})")
        logger.warning(f"Auto-fixed {len(missing_cols)} missing columns with medians")

    # --- 3. Extra Columns Check ---
    extra_cols = [c for c in df.columns if c not in EXPECTED_FEATURES]
    if extra_cols:
        warnings.append(f"Extra columns will be dropped: {extra_cols}")
        df.drop(columns=extra_cols, inplace=True, errors='ignore')

    # --- 4. Column Ordering Enforcement ---
    try:
        df = df[EXPECTED_FEATURES]
    except KeyError as e:
        issues.append(f"Column reordering failed: {e}")

    # --- 5. NaN Detection & Fix ---
    nan_cols = df.columns[df.isnull().any()].tolist()
    if nan_cols:
        warnings.append(f"NaN detected in: {nan_cols}")
        for col in nan_cols:
            median_val = MEDIANS.get(col, 0.0)
            df[col].fillna(median_val, inplace=True)
            auto_fixed.append(f"{col} NaN → {median_val:.4f}")
        logger.warning(f"Auto-fixed NaN in {len(nan_cols)} columns")

    # --- 6. Infinite Value Detection & Fix ---
    numeric_df = df.select_dtypes(include=[np.number])
    inf_cols = numeric_df.columns[np.isinf(numeric_df).any()].tolist()
    if inf_cols:
        warnings.append(f"Infinite values detected in: {inf_cols}")
        for col in inf_cols:
            median_val = MEDIANS.get(col, 0.0)
            df[col].replace([np.inf, -np.inf], median_val, inplace=True)
            auto_fixed.append(f"{col} Inf → {median_val:.4f}")

    # --- 7. Dtype Validation ---
    dtype_issues = []
    for col in EXPECTED_FEATURES:
        if col in df.columns:
            expected_dtype = EXPECTED_DTYPES.get(col, 'float64')
            actual_dtype = str(df[col].dtype)
            if 'int' in expected_dtype and 'float' in actual_dtype:
                # Accept float for int-expected — CatBoost handles this
                pass
            elif actual_dtype == 'object':
                dtype_issues.append(f"{col}: got object, expected {expected_dtype}")
    
    if dtype_issues:
        issues.append(f"Dtype issues: {dtype_issues}")

    is_valid = len(issues) == 0
    
    report = {
        'is_valid': is_valid,
        'feature_count': len(df.columns),
        'expected_feature_count': len(EXPECTED_FEATURES),
        'column_order_match': list(df.columns) == EXPECTED_FEATURES,
        'issues': issues,
        'warnings': warnings,
        'auto_fixed': auto_fixed,
        'inference_ready': is_valid or len(auto_fixed) > 0,
    }

    if not is_valid:
        logger.error(f"Feature validation FAILED with {len(issues)} issue(s): {issues}")
    else:
        logger.info(f"Feature validation PASSED. {len(warnings)} warnings, {len(auto_fixed)} auto-fixes.")

    return is_valid, report, df
