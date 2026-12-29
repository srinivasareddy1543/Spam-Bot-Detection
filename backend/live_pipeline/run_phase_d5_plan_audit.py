import os
import sys
import json
from urllib import request, parse, error

sys.path.insert(0, os.path.join(os.getcwd(), 'backend'))

from live_pipeline.providers.twitterapi_provider import TwitterAPIProvider


def do_raw_request(url: str, api_key: str = None, timeout: float = 10.0):
    headers = {'Accept': 'application/json'}
    if api_key:
        headers['X-API-Key'] = api_key
    req = request.Request(url, headers=headers, method='GET')
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, 'status', None) or resp.getcode()
            body = resp.read().decode('utf-8')
            try:
                parsed = json.loads(body) if body else {}
            except Exception:
                parsed = {'_raw_text': body}
            hdrs = dict(resp.getheaders())
            return {'status': status, 'headers': hdrs, 'body': parsed}
    except error.HTTPError as e:
        try:
            body = e.read().decode('utf-8')
            parsed = json.loads(body) if body else {}
        except Exception:
            parsed = {'_raw_text': body if 'body' in locals() else ''}
        hdrs = dict(e.headers)
        return {'status': e.code, 'headers': hdrs, 'body': parsed, 'error': str(e)}
    except Exception as e:
        return {'error': str(e)}


def check_api_key_in_env():
    # Look for TWITTERAPI_IO_KEY in backend/.env or environment
    key = os.getenv('TWITTERAPI_IO_KEY')
    env_path = os.path.join(os.getcwd(), 'backend', '.env')
    from pathlib import Path
    if not key and Path(env_path).exists():
        try:
            for line in open(env_path, encoding='utf-8').read().splitlines():
                if line.strip().startswith('TWITTERAPI_IO_KEY'):
                    _, val = line.split('=', 1)
                    key = val.strip().strip('"').strip("'")
                    break
        except Exception:
            pass
    return bool(key), bool(key) and '***'  # mask key presence; do not reveal key


def run():
    provider = TwitterAPIProvider()
    base = provider.base_url
    api_key_present, masked = check_api_key_in_env()

    endpoints = {
        'profile_info_elon': ('/twitter/user/info', {'userName': 'elonmusk'}),
        'last_tweets_elon': ('/twitter/user/last_tweets', {'userName': 'elonmusk', 'count': 10}),
        'profile_info_openai': ('/twitter/user/info', {'userName': 'OpenAI'}),
        'last_tweets_openai': ('/twitter/user/last_tweets', {'userName': 'OpenAI', 'count': 10}),
        'profile_info_nasa': ('/twitter/user/info', {'userName': 'nasa'}),
        'last_tweets_nasa': ('/twitter/user/last_tweets', {'userName': 'nasa', 'count': 10}),
        'account_info': ('/oapi/my/info', None),
    }

    report = {'base_url': base, 'api_key_present': api_key_present, 'endpoints': {}}

    for name, (path, params) in endpoints.items():
        url = base.rstrip('/') + path
        if params:
            url = url + '?' + parse.urlencode(params)
        resp = do_raw_request(url, api_key=(provider.api_key or os.getenv('TWITTERAPI_IO_KEY')))
        # Extract common rate-limit-ish headers if present
        hdrs = resp.get('headers') or {}
        rate_info = {k: hdrs.get(k) for k in hdrs if 'rate' in k.lower() or 'limit' in k.lower() or 'retry' in k.lower() or 'credit' in k.lower()}
        report['endpoints'][name] = {'url': url, 'response': resp, 'rate_headers': rate_info}

    out = os.path.join(os.getcwd(), 'backend', 'live_pipeline', 'twitterapi_plan_audit.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)

    print('Wrote', out)


if __name__ == '__main__':
    run()
