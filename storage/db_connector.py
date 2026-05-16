"""
storage/db_connector.py
-----------------------
SQLAlchemy-based database connection manager for SQLite.
Provides a singleton engine and session factory.
"""

import logging
import sqlite3
from pathlib import Path
from typing import Optional

import yaml
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

logger = logging.getLogger("storage.db_connector")

_engine: Optional[Engine] = None


def get_engine(db_config_path: str = "config/db_config.yaml") -> Engine:
    """
    Returns a SQLAlchemy engine (singleton). Creates the DB file if needed.
    """
    global _engine
    if _engine is not None:
        return _engine

    with open(db_config_path, "r") as f:
        db_config = yaml.safe_load(f)["database"]

    db_path = db_config["path"]
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    conn_str = f"sqlite:///{db_path}"
    _engine = create_engine(conn_str, echo=db_config.get("echo", False))
    logger.info(f"Database engine initialized | path={db_path}")
    return _engine


def initialize_schema(engine: Engine, schema_path: str = "storage/schema.sql") -> None:
    """
    Execute the schema SQL file to create tables if they don't exist.
    """
    with open(schema_path, "r") as f:
        sql = f.read()

    statements = [s.strip() for s in sql.split(";") if s.strip()]
    with engine.begin() as conn:
        for stmt in statements:
            conn.execute(text(stmt))

    logger.info(f"Schema initialized from {schema_path}")


def test_connection(engine: Engine) -> bool:
    """Verify DB connection is alive."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.info("Database connection OK")
        return True
    except Exception as e:
        logger.error(f"Database connection failed: {e}")
        return False
