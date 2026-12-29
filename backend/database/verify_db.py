import sys
sys.path.insert(0, '.')

from database.connection import initialize_database, engine
from sqlalchemy import text
import os

initialize_database()

with engine.connect() as conn:
    result = conn.execute(text("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"))
    tables = [r[0] for r in result]
    print('Tables created:', tables)

    r = conn.execute(text("PRAGMA journal_mode"))
    print("Journal mode:", r.fetchone()[0])

    r = conn.execute(text("PRAGMA foreign_keys"))
    print("Foreign keys ON:", bool(r.fetchone()[0]))

db_path = "database/spambot_ai.db"
print("DB file exists:", os.path.exists(db_path))
print("DB size:", os.path.getsize(db_path), "bytes")
