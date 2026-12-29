import os
import sys
import json
import asyncio
import numpy as np
import pandas as pd
from datetime import datetime

# Ensure the `backend` package is importable when running from workspace root
sys.path.insert(0, os.path.join(os.getcwd(), 'backend'))

from live_pipeline.providers.demo_provider import DemoProvider
from live_pipeline.feature_engineering.live_feature_builder import build_live_feature_vector, FEATURE_ORDER, SCHEMA
from models.catboost_model.save_load import ModelIO
from models.catboost_model.inference import CatBoostInferrer


def load_master_features(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)


def compare_to_training(live_df: pd.DataFrame, train_df: pd.DataFrame) -> dict:
    stats = {}
    for feat in live_df.columns:
        if feat not in train_df.columns:
            stats[feat] = {'in_training': False}
            continue
        series = train_df[feat].dropna()
        val = float(live_df.at[0, feat])
        mean = float(series.mean())
        median = float(series.median())
        std = float(series.std()) if series.std() != 0 else 0.0
        pct = float((series <= val).mean())
        z = (val - mean) / std if std > 0 else None
        stats[feat] = {
            'in_training': True,
            'live_value': val,
            'train_mean': mean,
            'train_median': median,
            'train_std': std,
            'train_min': float(series.min()),
            'train_max': float(series.max()),
            'percentile': pct,
            'zscore': z
        }
    return stats


def verify_scaler_consistency(train_df: pd.DataFrame) -> dict:
    # Check whether training data appears to be log1p-transformed for known cols
    log_cols = [
        'follower_following_ratio', 'account_age_days', 'tweets_per_day',
        'favorites_per_day', 'posting_interval_mean', 'posting_interval_std'
    ]
    checks = {}
    for col in log_cols:
        if col not in train_df.columns:
            checks[col] = {'present': False}
            continue
        median_raw = float(SCHEMA['medians'].get(col, 0.0))
        train_median = float(train_df[col].median())
        # If training median approximately equals log1p(median_raw), assume transformed
        approx_log = np.isclose(train_median, np.log1p(median_raw), rtol=1e-3, atol=1e-6)
        approx_raw = np.isclose(train_median, median_raw, rtol=1e-3, atol=1e-6)
        checks[col] = {
            'train_median': train_median,
            'schema_median': median_raw,
            'matches_log1p(schema_median)': bool(approx_log),
            'matches_schema_median': bool(approx_raw)
        }
    return checks


async def run_audit(username: str = '@elonmusk') -> dict:
    provider = DemoProvider()
    profile = await provider.fetch_all(username)

    # Build live features
    live_df, validation = build_live_feature_vector(profile)

    # Load master training features
    master_path = os.path.join(os.path.dirname(__file__), '..', 'datasets', 'features', 'master_feature_matrix.parquet')
    master_path = os.path.normpath(master_path)
    if not os.path.exists(master_path):
        # try repo-relative path
        master_path = os.path.join(os.getcwd(), 'backend', 'datasets', 'features', 'master_feature_matrix.parquet')

    train_df = load_master_features(master_path)

    # Compare distributions
    comparison = compare_to_training(live_df, train_df)

    # Verify ordering
    feature_order_match = list(live_df.columns) == list(train_df.columns[:len(FEATURE_ORDER)])

    # Load CatBoost model
    cb_dir = os.path.join(os.getcwd(), 'backend', 'models', 'catboost_model', 'checkpoints')
    model, metadata = ModelIO.load_model(cb_dir)
    cb_inf = CatBoostInferrer(model)

    cb_results = cb_inf.predict(live_df, metadata['features']) if model is not None else None

    # Map class names from metadata if available
    class_names = list(metadata.get('metrics', {}).get('per_class', {}).keys()) if metadata else None

    # Load ensemble weights if present
    ensemble_w_path = os.path.join(os.getcwd(), 'backend', 'models', 'ensemble_model', 'checkpoints', 'ensemble_weights.npy')
    if os.path.exists(ensemble_w_path):
        weights = np.load(ensemble_w_path)
    else:
        weights = np.array([0.7, 0.2, 0.1])

    # Prepare model probas arrays
    cb_probas = None
    if cb_results is not None:
        # collect class_i_prob columns
        prob_cols = [c for c in cb_results.columns if c.startswith('class_')]
        cb_probas = cb_results[prob_cols].values

    # For live audit we may not have BERT/GNN - use fallbacks
    if cb_probas is None:
        # fallback uniform probabilities for 4 classes
        cb_probas = np.array([[1.0 / 4] * 4])

    bert_probas = np.zeros_like(cb_probas)
    gnn_probas = np.zeros_like(cb_probas)

    # Ensemble: compute two variants
    ensemble_probas_missing = weights[0] * cb_probas + weights[1] * bert_probas + weights[2] * gnn_probas
    # fallback variant: replace missing models with CatBoost
    ensemble_probas_fallback = weights[0] * cb_probas + weights[1] * cb_probas + weights[2] * cb_probas

    audit = {
        'success': True,
        'username': username,
        'timestamp': datetime.utcnow().isoformat() + 'Z',
        'profile': profile,
        'live_features': {
            'feature_order': FEATURE_ORDER,
            'feature_vector': live_df.iloc[0].to_dict()
        },
        'validation': validation,
        'training_comparison': comparison,
        'feature_order_match': feature_order_match,
        'scaler_checks': verify_scaler_consistency(train_df),
        'catboost': {
            'metadata': metadata,
            'raw_predictions': cb_results.to_dict(orient='list') if cb_results is not None else None,
            'class_names': class_names
        },
        'ensemble': {
            'weights': weights.tolist() if isinstance(weights, np.ndarray) else weights,
            'probas_missing_models': ensemble_probas_missing.tolist(),
            'probas_fallback_catboost': ensemble_probas_fallback.tolist()
        }
    }

    return audit


def main():
    audit = asyncio.run(run_audit('@elonmusk'))
    out_path = os.path.join(os.getcwd(), 'backend', 'live_pipeline', 'feature_audit_elonmusk.json')
    with open(out_path, 'w') as f:
        json.dump(audit, f, indent=2)
    print(f"Audit written to: {out_path}")


if __name__ == '__main__':
    main()
