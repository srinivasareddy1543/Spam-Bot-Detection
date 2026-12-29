import os
import sys
import json
import sqlite3
import asyncio

sys.path.insert(0, os.path.join(os.getcwd(), 'backend'))

from live_pipeline.providers import ProviderRegistry
from live_pipeline.parsers import parse_social_input
from api.services.live_inference_service import run_live_inference
from database.connection import DB_PATH


async def main():
    samples = [
        'https://x.com/elonmusk',
        'https://instagram.com/instagram',
        '@nasa',
    ]

    registry = ProviderRegistry()
    parse_results = []
    profile_results = []
    inference_results = []

    for sample in samples:
        parsed = parse_social_input(sample)
        parse_results.append(parsed)
        if parsed.get('success'):
            profile = await registry.fetch(parsed['platform'], parsed['username'])
            profile_results.append({
                'input': sample,
                'platform': profile.get('platform'),
                'username': profile.get('username'),
                'followers_count': profile.get('followers_count'),
                'following_count': profile.get('following_count'),
                'posts_count': profile.get('posts_count'),
                'verified': profile.get('verified'),
                'bio': profile.get('bio'),
                'recent_posts_count': len(profile.get('recent_posts', [])),
                'profile_source': profile.get('profile_source'),
                'posts_source': profile.get('posts_source'),
            })

            inference = await run_live_inference(sample)
            inference_results.append({
                'input': sample,
                'success': inference.get('success'),
                'platform': inference.get('profile', {}).get('platform'),
                'profile_source': inference.get('profile_source'),
                'posts_source': inference.get('posts_source'),
                'prediction': inference.get('prediction'),
                'confidence': inference.get('confidence'),
                'raw_confidence': inference.get('raw_confidence'),
                'latency_ms': inference.get('debug', {}).get('latency_ms'),
            })

    db_columns = []
    if os.path.exists(DB_PATH):
        with sqlite3.connect(DB_PATH) as conn:
            cur = conn.execute('PRAGMA table_info(prediction_history)')
            db_columns = [row[1] for row in cur.fetchall()]

    report = {
        'parse_results': parse_results,
        'provider_payloads': profile_results,
        'inference_results': inference_results,
        'database_schema': {
            'prediction_history_columns': db_columns,
            'platform_column_present': 'platform' in db_columns,
        },
        'api_response_example': inference_results[0] if inference_results else {},
    }

    out_path = os.path.join(os.getcwd(), 'backend', 'live_pipeline', 'phase_b1_validation_report.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print('Wrote', out_path)


if __name__ == '__main__':
    asyncio.run(main())
