"""Phase E — Full persistence test: run inference + save to DB + query back."""
import sys, asyncio
sys.path.insert(0, '.')

from database.connection import initialize_database
initialize_database()

async def main():
    from api.services.live_inference_service import run_live_inference
    print("Running inference for @spam_bot_01...")
    result = await run_live_inference("@spam_bot_01")
    print(f"Prediction: {result['prediction']} ({result['confidence']:.2%})")

    # Query back from DB
    from database.connection import get_db
    from database.repositories.investigation_repository import get_investigations, get_history_stats
    with get_db() as db:
        history = get_investigations(db, limit=10)
        stats = get_history_stats(db)

    print(f"\nDB Rows saved: {history['total']}")
    if history['items']:
        row = history['items'][0]
        print(f"Latest: @{row['username']} -> {row['prediction']} @ {row['confidence']:.2%}")
        print(f"Created at: {row['created_at']}")
        print(f"Provider: {row['provider_source']}")

    print(f"\nStats:")
    print(f"  Total investigations: {stats['total_investigations']}")
    print(f"  Bot count: {stats['bot_count']}")
    print(f"  By type: {stats['by_type']}")

asyncio.run(main())
