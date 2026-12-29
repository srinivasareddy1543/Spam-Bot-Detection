import os
import sys
import json
import asyncio
from io import BytesIO
from urllib.error import HTTPError
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.getcwd(), 'backend'))

from api.services.live_inference_service import run_live_inference
from live_pipeline.providers.twitterapi_provider import TwitterAPIProvider


async def run_live(username: str):
    result = await run_live_inference(username)
    return result


def validate_retry_logic() -> dict:
    provider = TwitterAPIProvider(max_retries=1)
    calls = {'count': 0}
    sleeps = []

    def fake_once(method, path, params=None, body=None):
        calls['count'] += 1
        if calls['count'] == 1:
            raise HTTPError(
                url='https://api.twitterapi.io/twitter/user/last_tweets?userName=test',
                code=429,
                msg='Too Many Requests',
                hdrs={'Retry-After': '7'},
                fp=BytesIO(json.dumps({'message': 'For free-tier users, the QPS limit is one request every 5 seconds.'}).encode('utf-8')),
            )
        return ({'ok': True}, {}, 200, 0.0, 'mock://retry')

    with patch('live_pipeline.providers.twitterapi_provider.time.sleep', side_effect=lambda seconds: sleeps.append(seconds)):
        provider._request_json_once = fake_once  # type: ignore[method-assign]
        payload = provider._request_json_with_retry('GET', '/twitter/user/last_tweets', {'userName': 'elonmusk'})

    return {
        'retry_payload': payload,
        'retry_attempts': calls['count'],
        'sleep_calls': sleeps,
        'retry_logic_passed': payload.get('ok') is True and calls['count'] == 2 and sleeps == [7.0],
    }


def frontend_transparency_check() -> dict:
    page_path = os.path.join(os.getcwd(), 'frontend', 'src', 'pages', 'InvestigationPage.tsx')
    text = open(page_path, encoding='utf-8').read()
    return {
        'profile_badge_present': 'Profile Source' in text,
        'posts_badge_present': 'Posts Source' in text,
        'warning_banner_present': 'Tweet content could not be retrieved from the live provider. Prediction quality may be reduced.' in text,
        'badge_colors_present': all(token in text for token in ['twitterapi_io', 'scraper', 'live_cache', 'demo']),
    }


async def main():
    accounts = ['@elonmusk', '@OpenAI', '@nasa']
    account_results = []

    for account in accounts:
        result = await run_live(account)
        account_results.append({
            'username': account,
            'no_crash': result.get('success') is True,
            'profile_source': result.get('profile_source'),
            'posts_source': result.get('posts_source'),
            'warnings': result.get('warnings', []),
            'raw_confidence': result.get('raw_confidence'),
            'display_confidence': result.get('display_confidence'),
            'prediction': result.get('prediction'),
            'confidence': result.get('confidence'),
            'latency_ms': result.get('debug', {}).get('latency_ms'),
        })

    retry_validation = validate_retry_logic()
    transparency_check = frontend_transparency_check()

    log_path = os.path.join(os.getcwd(), 'backend', 'live_pipeline', 'logs', 'provider_requests.log')
    log_lines = []
    if os.path.exists(log_path):
        with open(log_path, encoding='utf-8') as f:
            log_lines = [json.loads(line) for line in f if line.strip()]

    rate_waits = [entry.get('wait_time', 0) for entry in log_lines if entry.get('wait_time', 0)]
    retry_counts = [entry.get('retry_count', 0) for entry in log_lines if entry.get('retry_count', 0)]

    report = {
        'accounts': account_results,
        'rate_limiting': {
            'log_exists': os.path.exists(log_path),
            'request_log_entries': len(log_lines),
            'wait_times_observed': rate_waits,
            'rate_limiting_passed': len(rate_waits) > 0,
        },
        'retry_validation': retry_validation,
        'frontend_transparency_check': transparency_check,
        'validation_passed': all(item['no_crash'] for item in account_results)
            and len(rate_waits) > 0
            and retry_validation['retry_logic_passed']
            and all(item['posts_source'] for item in account_results)
            and transparency_check['profile_badge_present']
            and transparency_check['posts_badge_present']
            and transparency_check['warning_banner_present'],
    }

    out_path = os.path.join(os.getcwd(), 'backend', 'live_pipeline', 'phase_d6_validation_report.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)

    print('Wrote', out_path)


if __name__ == '__main__':
    asyncio.run(main())
