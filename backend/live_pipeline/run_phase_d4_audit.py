import os
import sys
import json
import asyncio
import urllib.request as urlreq
from urllib import parse
from typing import Dict
import numpy as np

sys.path.insert(0, os.path.join(os.getcwd(), 'backend'))

from live_pipeline.providers.twitterapi_provider import TwitterAPIProvider
from live_pipeline.providers.scraper_provider import ScraperProvider
from live_pipeline.providers.cache_provider import CacheProvider
from live_pipeline.providers.demo_provider import DemoProvider
from live_pipeline.feature_engineering.live_feature_builder import build_live_feature_vector, FEATURE_ORDER, SCHEMA
from models.catboost_model.save_load import ModelIO
from models.catboost_model.inference import CatBoostInferrer


def http_request_raw(url: str, headers: Dict[str, str], timeout: float = 10.0):
    req = urlreq.Request(url, headers=headers, method='GET')
    try:
        with urlreq.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, 'status', None) or getattr(resp, 'getcode', lambda: None)()
            raw = resp.read().decode('utf-8')
            try:
                parsed = json.loads(raw) if raw else {}
            except Exception:
                parsed = {'_raw_text': raw}
            return {'status': status, 'body': parsed}
    except Exception as exc:
        return {'error': str(exc)}


def normalize_weights(weights: np.ndarray, available: np.ndarray) -> np.ndarray:
    if available.sum() == 0:
        return weights
    avail_weights = weights * available.astype(float)
    s = avail_weights.sum()
    if s == 0:
        norm = available.astype(float) / available.sum()
        return norm
    return avail_weights / s


async def run():
    usernames = ['@elonmusk', '@OpenAI', '@nasa']

    twitter_provider = TwitterAPIProvider()
    scraper = ScraperProvider()
    cache = CacheProvider()
    demo = DemoProvider()

    debug_report = {}
    predictions = []

    # Load CatBoost
    cb_dir = os.path.join(os.getcwd(), 'backend', 'models', 'catboost_model', 'checkpoints')
    cb_model, cb_metadata = ModelIO.load_model(cb_dir)
    cb_inf = CatBoostInferrer(cb_model) if cb_model is not None else None

    ensemble_w_path = os.path.join(os.getcwd(), 'backend', 'models', 'ensemble_model', 'checkpoints', 'ensemble_weights.npy')
    weights = np.load(ensemble_w_path) if os.path.exists(ensemble_w_path) else np.array([0.7, 0.2, 0.1])

    for uname in usernames:
        u = uname.lstrip('@')
        entry = {'username': uname, 'checks': {}, 'raw_requests': []}

        # Audit twitterapi endpoints for profile and posts
        for path, params in [('/twitter/user/info', {'userName': TwitterAPIProvider._normalize_username(u)}),
                             ('/twitter/user/last_tweets', {'userName': TwitterAPIProvider._normalize_username(u), 'count': 10})]:
            url = twitter_provider._build_url(path, params)
            headers = {
                'X-API-Key': twitter_provider.api_key or '',
                'Accept': 'application/json'
            }
            entry['raw_requests'].append({'path': path, 'params': params, 'url': url, 'headers_present': bool(twitter_provider.api_key)})
            # perform a raw HTTP request only if api_key present
            if twitter_provider.api_key:
                resp = http_request_raw(url, headers)
                entry['raw_requests'][-1]['response'] = resp
            else:
                entry['raw_requests'][-1]['response'] = {'error': 'missing_api_key'}

        # Now call provider.fetch_profile and fetch_posts to get normalized payloads
        profile = None
        posts = []
        provider_chain = []

        # Try twitterapi
        try:
            profile = await twitter_provider.fetch_profile(uname)
            posts = await twitter_provider.fetch_recent_posts(uname, limit=10)
            provider_chain.append('twitterapi_io')
        except Exception as exc:
            entry['checks']['twitterapi_error'] = str(exc)
            profile = None
            posts = []

        # If no posts, try scraper
        if not posts:
            try:
                profile_scr = await scraper.fetch_profile(uname)
                posts_scr = await scraper.fetch_posts(uname, limit=10)
                profile = profile or profile_scr
                posts = posts or posts_scr
                provider_chain.append('scraper')
            except Exception as exc:
                entry['checks']['scraper_error'] = str(exc)

        # If still no posts, try cache
        if not posts:
            try:
                profile_cache = await cache.fetch_profile(uname)
                posts_cache = await cache.fetch_posts(uname, limit=10)
                profile = profile or profile_cache
                posts = posts or posts_cache
                provider_chain.append('live_cache')
            except Exception as exc:
                entry['checks']['cache_error'] = str(exc)

        # Finally demo fallback
        if not posts:
            try:
                profile_demo = await demo.fetch_profile(uname)
                posts_demo = await demo.fetch_posts(uname, limit=10)
                profile = profile or profile_demo
                posts = posts or posts_demo
                provider_chain.append('demo_fallback')
            except Exception as exc:
                entry['checks']['demo_error'] = str(exc)

        # Attach posts and engagement to profile for feature builder
        if profile is None:
            profile = {}
        profile['posts'] = posts
        try:
            engagement = await (twitter_provider.fetch_engagement(uname) if 'twitterapi_io' in provider_chain else (cache.fetch_engagement(uname) if 'live_cache' in provider_chain else demo.fetch_engagement(uname)))
            profile['engagement_metrics'] = engagement
        except Exception:
            profile['engagement_metrics'] = profile.get('engagement_metrics', {})

        entry['provider_chain_tried'] = provider_chain
        entry['final_post_count'] = len(posts)

        # Save provider payload
        payload_path = os.path.join(os.getcwd(), 'backend', 'live_pipeline', f'provider_payload_{u}.json')
        with open(payload_path, 'w', encoding='utf-8') as f:
            json.dump(profile, f, indent=2, ensure_ascii=False)

        # Build features
        feature_df, validation = build_live_feature_vector(profile)

        # Reorder according to model metadata
        model_feat_order = cb_metadata.get('features', []) if cb_metadata else FEATURE_ORDER
        for col in model_feat_order:
            if col not in feature_df.columns:
                feature_df[col] = SCHEMA['medians'].get(col, 0.0)
        ordered = feature_df[model_feat_order]

        # Predict with CatBoost
        cb_res = cb_inf.predict(ordered, model_feat_order) if cb_inf is not None else None

        # Determine available probas
        cb_probas = None
        if cb_res is not None:
            prob_cols = [c for c in cb_res.columns if c.startswith('class_')]
            cb_probas = cb_res[prob_cols].values

        bert_probas = None
        gnn_probas = None

        available = np.array([cb_probas is not None, bert_probas is not None, gnn_probas is not None])
        norm_w = normalize_weights(weights, available)

        if cb_probas is None:
            cb_probas = np.array([[1.0/4]*4])
        if bert_probas is None:
            bert_probas = np.zeros_like(cb_probas)
        if gnn_probas is None:
            gnn_probas = np.zeros_like(cb_probas)

        ensemble_probas = (norm_w[0]*cb_probas + norm_w[1]*bert_probas + norm_w[2]*gnn_probas)
        pred_idx = int(np.argmax(ensemble_probas, axis=1)[0])
        confidence = float(np.max(ensemble_probas, axis=1)[0])

        # Save feature CSV
        features_csv = os.path.join(os.getcwd(), 'backend', 'live_pipeline', f'features_{u}.csv')
        feature_df.to_csv(features_csv, index=False)

        predictions.append({
            'username': uname,
            'post_count': len(posts),
            'engagement_ratio': profile.get('engagement_metrics', {}).get('engagement_ratio', None),
            'spam_keyword_score': float(feature_df.iloc[0].get('spam_keyword_score', 0.0)),
            'prediction_code': pred_idx,
            'prediction_confidence': confidence,
            'prediction_class_name': list(cb_metadata.get('metrics', {}).get('per_class', {}).keys())[pred_idx] if cb_metadata else None,
            'features_file': os.path.relpath(features_csv, os.getcwd()),
            'provider_payload_file': os.path.relpath(payload_path, os.getcwd()),
            'provider_chain': provider_chain
        })

        debug_report[uname] = entry

    # Write debug report
    debug_path = os.path.join(os.getcwd(), 'backend', 'live_pipeline', 'twitterapi_debug_report.json')
    with open(debug_path, 'w', encoding='utf-8') as f:
        json.dump(debug_report, f, indent=2, ensure_ascii=False)

    # Write predictions
    out_preds = os.path.join(os.getcwd(), 'backend', 'live_pipeline', 'live_prediction_postfix.json')
    with open(out_preds, 'w', encoding='utf-8') as f:
        json.dump({'predictions': predictions}, f, indent=2, ensure_ascii=False)

    print('Wrote', debug_path)
    print('Wrote', out_preds)


if __name__ == '__main__':
    asyncio.run(run())
