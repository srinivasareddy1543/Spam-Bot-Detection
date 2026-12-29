import sys
sys.path.insert(0, '.')
import json

mock_profile = {
    'platform': 'twitter',
    'username': 'spam_bot_01',
    'followers_count': 12,
    'following_count': 4900,
    'statuses_count': 15,
    'favorites_count': 5,
    'verified': False,
    'bio': 'CLICK LINK IN BIO FOR FREE CRYPTO!!! giveaway win',
    'account_created_at': '2026-05-25T00:00:00Z',
    'posts': [
        {'text': 'FREE CRYPTO!! click link in bio #crypto #bitcoin https://scam.com @everyone', 'created_at': '2026-05-28T02:00:00Z', 'likes': 0, 'retweets': 0},
        {'text': 'Win PRIZES follow me back! #giveaway', 'created_at': '2026-05-28T02:05:00Z', 'likes': 0, 'retweets': 0},
        {'text': 'DM ME FOR INFO! BUY NOW #nft #investment https://another.scam', 'created_at': '2026-05-28T02:07:00Z', 'likes': 0, 'retweets': 0},
    ],
    'engagement_metrics': {'avg_likes_per_post': 0.0, 'avg_retweets_per_post': 0.0, 'engagement_ratio': 0.0},
    'source': 'demo_fallback'
}

from live_pipeline.feature_engineering.live_feature_builder import build_live_feature_vector
from live_pipeline.validators.feature_consistency_validator import validate_feature_vector

print('=== BUILDING LIVE FEATURE VECTOR ===')
df, build_report = build_live_feature_vector(mock_profile)
print('Shape:', df.shape)
print('Matched:', build_report['matched_features'])
print('Fallbacks:', build_report['fallback_features'])
print('Missing:', build_report['missing_fields'])
print()

print('=== FEATURE VALUES ===')
for col in df.columns:
    print('  ' + col + ':', round(df[col].values[0], 6))

print()
print('=== RUNNING CONSISTENCY VALIDATION ===')
is_valid, val_report, clean_df = validate_feature_vector(df)
print('is_valid:', is_valid)
print('feature_count:', val_report['feature_count'])
print('column_order_match:', val_report['column_order_match'])
print('issues:', val_report['issues'])
print('warnings:', val_report['warnings'])
print('auto_fixed:', val_report['auto_fixed'])
print('inference_ready:', val_report['inference_ready'])

with open('live_pipeline/feature_validation_report.json', 'w') as f:
    json.dump({**build_report, **val_report}, f, indent=2)
print()
print('=== Validation report saved ===')
