"""MongoDB connection manager and collection helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pymongo import DESCENDING, MongoClient
from pymongo.collection import Collection
from pymongo.database import Database

BACKEND_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BACKEND_DIR / ".env")

MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://127.0.0.1:27017")
MONGODB_DB_NAME = os.getenv("MONGODB_DB_NAME", "student_performance_db")

_client: MongoClient | None = None


def get_client() -> MongoClient:
    """Return a lazily initialized singleton MongoClient."""
    global _client
    if _client is None:
        _client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=5000)
    return _client


def get_db() -> Database:
    """Return the configured MongoDB database."""
    return get_client()[MONGODB_DB_NAME]


def get_users_collection() -> Collection:
    return get_db()["users"]


def get_predictions_collection() -> Collection:
    return get_db()["predictions"]


def get_batch_runs_collection() -> Collection:
    return get_db()["batch_runs"]


def init_db() -> dict[str, Any]:
    """Ping MongoDB and ensure required indexes exist."""
    try:
        client = get_client()
        client.admin.command("ping")
        get_users_collection().create_index("email", unique=True)
        get_predictions_collection().create_index(
            [("user_id", 1), ("created_at", DESCENDING)]
        )
        get_batch_runs_collection().create_index(
            [("user_id", 1), ("created_at", DESCENDING)]
        )
        return {"connected": True, "database": MONGODB_DB_NAME, "error": None}
    except Exception as exc:
        return {
            "connected": False,
            "database": MONGODB_DB_NAME,
            "error": type(exc).__name__,
        }


def check_db_health() -> dict[str, Any]:
    """Return MongoDB connectivity status without exposing connection credentials."""
    try:
        get_client().admin.command("ping")
        return {"connected": True, "database": MONGODB_DB_NAME, "error": None}
    except Exception as exc:
        return {
            "connected": False,
            "database": MONGODB_DB_NAME,
            "error": type(exc).__name__,
        }
