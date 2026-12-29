"""
Database Connection — SQLite3 with SQLAlchemy ORM.
WAL mode enabled for read-heavy forensic workloads.
Auto-creates DB and tables on startup.
"""
import os
import logging
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker, Session
from contextlib import contextmanager
from typing import Generator

logger = logging.getLogger(__name__)

# --- DB path ---
_HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(_HERE, "spambot_ai.db")
DB_URL = f"sqlite:///{DB_PATH}"

# --- Engine (single instance) ---
engine = create_engine(
    DB_URL,
    connect_args={"check_same_thread": False},
    pool_size=5,
    max_overflow=10,
    pool_pre_ping=True,
)

# --- Apply SQLite PRAGMAs on every new connection ---
@event.listens_for(engine, "connect")
def _set_sqlite_pragmas(dbapi_conn, connection_record):
    cursor = dbapi_conn.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")    # Better concurrency
    cursor.execute("PRAGMA synchronous=NORMAL")  # Balanced durability
    cursor.execute("PRAGMA foreign_keys=ON")     # Enforce FK constraints
    cursor.execute("PRAGMA cache_size=-64000")   # 64MB in-memory cache
    cursor.execute("PRAGMA temp_store=MEMORY")   # Temp tables in RAM
    cursor.close()

# --- Session factory ---
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


@contextmanager
def get_db() -> Generator[Session, None, None]:
    """Context manager for safe database sessions with auto-rollback."""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception as e:
        db.rollback()
        logger.error(f"Database session error: {e}")
        raise
    finally:
        db.close()


def initialize_database():
    """Creates all tables if they don't exist. Safe to call on every startup."""
    from database.base import Base
    # Import all models so SQLAlchemy registers them
    import database.models.investigation   # noqa
    import database.models.prediction_history  # noqa
    import database.models.exported_report  # noqa
    import database.models.system_log      # noqa

    Base.metadata.create_all(bind=engine)

    # Lightweight schema migration for older SQLite files.
    with engine.begin() as conn:
        history_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(prediction_history)"))}
        if "platform" not in history_cols:
            conn.execute(text("ALTER TABLE prediction_history ADD COLUMN platform VARCHAR(30) NOT NULL DEFAULT 'twitter'"))
        
        report_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(exported_reports)"))}
        if "report_type" not in report_cols:
            conn.execute(text("ALTER TABLE exported_reports ADD COLUMN report_type VARCHAR(10) DEFAULT 'pdf'"))

        # Phase D.10 calibration fields in investigations table
        inv_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(investigations)"))}
        if "raw_prediction" not in inv_cols:
            conn.execute(text("ALTER TABLE investigations ADD COLUMN raw_prediction VARCHAR(50)"))
        if "raw_confidence" not in inv_cols:
            conn.execute(text("ALTER TABLE investigations ADD COLUMN raw_confidence FLOAT"))
        if "calibrated_display_label" not in inv_cols:
            conn.execute(text("ALTER TABLE investigations ADD COLUMN calibrated_display_label VARCHAR(100)"))
        if "display_confidence" not in inv_cols:
            conn.execute(text("ALTER TABLE investigations ADD COLUMN display_confidence FLOAT"))
        if "review_required" not in inv_cols:
            conn.execute(text("ALTER TABLE investigations ADD COLUMN review_required INTEGER DEFAULT 0"))

    logger.info(f"Database initialized at: {DB_PATH}")
    
    # Verify with a quick health check
    with engine.connect() as conn:
        result = conn.execute(text("SELECT name FROM sqlite_master WHERE type='table'"))
        tables = [row[0] for row in result]
        logger.info(f"Active tables: {tables}")
