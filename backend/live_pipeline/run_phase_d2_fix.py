import os
import sys
import json
import asyncio
import numpy as np
import pandas as pd
from datetime import datetime

# make backend importable
sys.path.insert(0, os.path.join(os.getcwd(), 'backend'))

from live_pipeline.providers.demo_provider import DemoProvider
from live_pipeline.feature_engineering.live_feature_builder import build_live_feature_vector, FEATURE_ORDER, SCHEMA
from models.catboost_model.save_load import ModelIO
from models.catboost_model.inference import CatBoostInferrer


def load_master(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)


def get_model_features(metadata: dict, master_df: pd.DataFrame = None) -> list:
    # Prefer master order if given, else model metadata
    if master_df is not None:
        return list(master_df.columns[:len(metadata.get('features', []))])
    return metadata.get('features', [])


def reorder_live_df(live_df: pd.DataFrame, target_order: list) -> pd.DataFrame:
    # Ensure all target columns exist in live_df (fallback with medians)
    for col in target_order:
        if col not in live_df.columns:
            live_df[col] = SCHEMA['medians'].get(col, 0.0)
    return live_df[target_order]


def normalize_weights(weights: np.ndarray, available: np.ndarray) -> np.ndarray:
    # available is boolean mask for [cb, bert, gnn]
    if available.sum() == 0:
        return weights
    avail_weights = weights * available.astype(float)
    s = avail_weights.sum()
    if s == 0:
        # if original weights for available models are zero, distribute equally
        norm = available.astype(float) / available.sum()
        return norm
    return avail_weights / s


async def audit_one(username: str, master_df: pd.DataFrame, cb_model, cb_metadata, ensemble_weights_path: str):
    provider = DemoProvider()
    profile = await provider.fetch_all(username)
    live_df, validation = build_live_feature_vector(profile)

    # Determine target feature order (prefer master file)
    model_feat_order = cb_metadata.get('features', []) if cb_metadata else FEATURE_ORDER
    target_order = None
    if master_df is not None:
        # Use master_feature_matrix column order if it contains all model features
        master_cols = list(master_df.columns)
        if all(f in master_cols for f in model_feat_order):
            target_order = model_feat_order  # master may match model order, but ensure we pass model order to CatBoost
        else:
            target_order = model_feat_order
    else:
        target_order = model_feat_order

    # Reorder live DataFrame
    ordered_live = reorder_live_df(live_df.copy(), target_order)
    feature_order_match = list(ordered_live.columns) == list(model_feat_order)

    # Prepare CatBoost input
    cb_inf = CatBoostInferrer(cb_model) if cb_model is not None else None

    # Predict with CatBoost
    cb_results = None
    if cb_inf is not None:
        cb_results = cb_inf.predict(ordered_live, model_feat_order)

    # Load ensemble weights
    if os.path.exists(ensemble_weights_path):
        weights = np.load(ensemble_weights_path)
    else:
        weights = np.array([0.7, 0.2, 0.1])

    # Determine availability of model probas
    cb_probas = None
    if cb_results is not None:
        prob_cols = [c for c in cb_results.columns if c.startswith('class_')]
        cb_probas = cb_results[prob_cols].values

    # Try to load BERT/GNN probas from prediction caches (if present)
    bert_path = os.path.join(os.getcwd(), 'backend', 'models', 'bert_model', 'predictions', 'live_bert_probas.npy')
    gnn_path = os.path.join(os.getcwd(), 'backend', 'models', 'gnn_model', 'predictions', 'live_gnn_probas.npy')
    bert_probas = np.load(bert_path) if os.path.exists(bert_path) else None
    gnn_probas = np.load(gnn_path) if os.path.exists(gnn_path) else None

    # Build availability mask
    available = np.array([cb_probas is not None, bert_probas is not None, gnn_probas is not None])
    norm_weights = normalize_weights(weights, available)

    # Ensure probas arrays broadcastable
    if cb_probas is None:
        cb_probas = np.array([[1.0 / 4] * 4])
    if bert_probas is None:
        bert_probas = np.zeros_like(cb_probas)
    if gnn_probas is None:
        gnn_probas = np.zeros_like(cb_probas)

    ensemble_probas = (norm_weights[0] * cb_probas + norm_weights[1] * bert_probas + norm_weights[2] * gnn_probas)

    # Prediction and confidence from ensemble
    pred_idx = int(np.argmax(ensemble_probas, axis=1)[0])
    confidence = float(np.max(ensemble_probas, axis=1)[0])

    result = {
        'username': username,
        'timestamp': datetime.utcnow().isoformat() + 'Z',
        'feature_order_validated': feature_order_match,
        'catboost_raw': cb_results.to_dict(orient='list') if cb_results is not None else None,
        'ensemble_probas': ensemble_probas.tolist(),
        'ensemble_weights_normalized': norm_weights.tolist(),
        'prediction_code': pred_idx,
        'prediction_confidence': confidence,
        'prediction_class_name': list(cb_metadata.get('metrics', {}).get('per_class', {}).keys())[pred_idx] if cb_metadata else None
    }

    return result


def main(usernames=None):
    if usernames is None:
        usernames = ['@elonmusk', '@OpenAI', '@nasa']

    master_path = os.path.join(os.getcwd(), 'backend', 'datasets', 'features', 'master_feature_matrix.parquet')
    master_df = load_master(master_path) if os.path.exists(master_path) else None

    cb_dir = os.path.join(os.getcwd(), 'backend', 'models', 'catboost_model', 'checkpoints')
    cb_model, cb_metadata = ModelIO.load_model(cb_dir)

    ensemble_w_path = os.path.join(os.getcwd(), 'backend', 'models', 'ensemble_model', 'checkpoints', 'ensemble_weights.npy')

    results = []
    for u in usernames:
        r = asyncio.run(audit_one(u, master_df, cb_model, cb_metadata, ensemble_w_path))
        results.append(r)

    out_path = os.path.join(os.getcwd(), 'backend', 'live_pipeline', 'feature_audit_postfix.json')
    with open(out_path, 'w') as f:
        json.dump({'results': results}, f, indent=2)

    print('Wrote', out_path)


if __name__ == '__main__':
    main()
