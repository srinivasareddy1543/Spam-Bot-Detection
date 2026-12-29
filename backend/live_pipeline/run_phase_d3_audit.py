import os
import sys
import json
import asyncio
from typing import List

sys.path.insert(0, os.path.join(os.getcwd(), 'backend'))

from live_pipeline.providers.twitterapi_provider import TwitterAPIProvider
from live_pipeline.providers.cache_provider import CacheProvider
from live_pipeline.providers.demo_provider import DemoProvider
from live_pipeline.feature_engineering.live_feature_builder import build_live_feature_vector, FEATURE_ORDER, SCHEMA


PROVIDERS = [
    ('twitterapi_io', TwitterAPIProvider()),
    ('live_cache', CacheProvider()),
    ('demo_fallback', DemoProvider()),
]


async def fetch_with_provider(provider_name, provider, username: str):
    try:
        payload = await provider.fetch_all(username)
        payload['_provider_used'] = provider_name
        return payload
    except Exception as exc:
        return {'_error': str(exc), '_provider': provider_name}


def save_json(obj, path: str):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def save_features_csv(df, path: str):
    df.to_csv(path, index=False)


def compare_features(dfs: List):
    # dfs: list of DataFrames (single-row)
    base = dfs[0].iloc[0]
    diffs = {}
    for i, df in enumerate(dfs[1:], start=1):
        row = df.iloc[0]
        comp = {}
        for col in df.columns:
            a = base[col]
            b = row[col]
            try:
                diff = float(b) - float(a)
            except Exception:
                diff = None
            comp[col] = {'base': a, 'other': b, 'diff': diff}
        diffs[f'compare_with_{i}'] = comp
    return diffs


async def run(usernames=None):
    if usernames is None:
        usernames = ['@elonmusk', '@OpenAI', '@nasa']

    results = {}
    feature_dfs = []
    validations = {}

    for uname in usernames:
        uname_clean = uname.lstrip('@')
        provider_payload = None
        provider_used = None

        # Try providers in order
        for prov_name, prov in PROVIDERS:
            payload = await fetch_with_provider(prov_name, prov, uname)
            # If payload contains expected keys, accept
            if payload and not payload.get('_error'):
                provider_payload = payload
                provider_used = prov_name
                break

        # Save provider payload
        out_payload_path = os.path.join(os.getcwd(), 'backend', 'live_pipeline', f'provider_payload_{uname_clean}.json')
        save_json(provider_payload or {'error': 'no payload'}, out_payload_path)

        # Build features from provider payload
        df, validation = build_live_feature_vector(provider_payload or {})
        validations[uname_clean] = validation
        feature_dfs.append(df)

        # Save features CSV
        features_path = os.path.join(os.getcwd(), 'backend', 'live_pipeline', f'features_{uname_clean}.csv')
        save_features_csv(df, features_path)

        # record summary
        results[uname_clean] = {
            'provider_used': provider_used,
            'provider_payload_file': os.path.relpath(out_payload_path, os.getcwd()),
            'features_file': os.path.relpath(features_path, os.getcwd()),
            'validation': validation
        }

    # Compare features
    diffs = compare_features(feature_dfs)

    summary = {
        'results': results,
        'feature_differences': diffs,
    }

    out_summary = os.path.join(os.getcwd(), 'backend', 'live_pipeline', 'phase_d3_summary.json')
    save_json(summary, out_summary)
    print('Wrote', out_summary)


if __name__ == '__main__':
    asyncio.run(run())
