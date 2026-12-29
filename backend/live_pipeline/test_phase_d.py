"""
Phase D Integration Test — Full Live Inference Pipeline.
Run: python live_pipeline/test_phase_d.py
"""
import asyncio
import sys
import json

sys.path.insert(0, '.')


async def main():
    from api.services.live_inference_service import run_live_inference

    test_cases = [
        {"input": "@spam_bot_01",    "expected": "bot"},
        {"input": "@elonmusk",       "expected": "any"},
        {"input": "https://x.com/realdonaldtrump", "expected": "any"},
    ]

    for tc in test_cases:
        print(f"\n{'='*60}")
        print(f"INPUT: {tc['input']}")
        print('='*60)

        result = await run_live_inference(tc['input'])

        if not result.get("success"):
            print(f"ERROR: {result.get('error')}")
            continue

        print(f"Username        : {result['username']}")
        print(f"Prediction      : {result['prediction']}")
        print(f"Confidence      : {result['confidence']:.2%}")
        print(f"Risk Level      : {result['risk_level']}")
        print(f"Provider Source : {result['profile']['source']}")
        print(f"Latency         : {result['debug']['latency_ms']} ms")
        print()
        print("Ensemble Contributions:")
        for k, v in result['model_contributions'].items():
            print(f"  {k}: {v}%")
        print()
        print("Top SHAP Factors:")
        for f in result['top_factors'][:3]:
            print(f"  {f['feature']}: {f['contribution']:+.4f}")
        print()
        print("Semantic Signals:")
        for s in result['semantic_signals']:
            print(f"  [{s['severity'].upper()}] {s['signal']}: {s['value']}")
        print()
        print("Behavioral Summary (excerpt):")
        print(result['behavioral_summary'][:300])

    # Save one result as artifact
    result = await run_live_inference("@spam_bot_01")
    with open('live_pipeline/phase_d_sample_result.json', 'w') as f:
        json.dump(result, f, indent=2, default=str)
    print("\n\nFull result saved to live_pipeline/phase_d_sample_result.json")


if __name__ == '__main__':
    asyncio.run(main())
