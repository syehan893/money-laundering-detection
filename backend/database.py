import os

from pymongo import MongoClient
from motor.motor_asyncio import AsyncIOMotorClient

MONGO_URL = os.getenv(
    "MONGO_URL",
    "mongodb://localhost:27017/money-laundering-detection",
)
DB_NAME = os.getenv("MONGO_DB", "money-laundering-detection")


_sync_client: MongoClient = None
_sync_db = None


def get_sync_db():
    global _sync_client, _sync_db
    if _sync_db is None:
        print("  🔄 Connecting to MongoDB (sync) ...")
        _sync_client = MongoClient(MONGO_URL, serverSelectionTimeoutMS=10000)
        _sync_db = _sync_client[DB_NAME]
        info = _sync_client.server_info()
        print(f"  ✓ MongoDB connected (v{info.get('version', '?')})")
        print(f"  ✓ Database: {DB_NAME}")
    return _sync_db


def close_sync_db():
    global _sync_client, _sync_db
    if _sync_client:
        _sync_client.close()
        _sync_client = None
        _sync_db = None
        print("  MongoDB (sync) disconnected.")


def setup_sync_indexes(db):
    db.accounts.create_index("account_id", unique=True)
    db.accounts.create_index("risk_category")
    db.accounts.create_index("risk_score")

    db.transactions.create_index("sender_account")
    db.transactions.create_index("receiver_account")
    db.transactions.create_index("prediction_risk_category")
    db.transactions.create_index("datetime")

    db.training_metrics.create_index("run_id")

    db.predictions.create_index("created_at")

    print("  ✓ Indexes created")


_async_client: AsyncIOMotorClient = None
_async_db = None


async def connect_async_db():
    global _async_client, _async_db
    print("  🔄 Connecting to MongoDB (async) ...")
    _async_client = AsyncIOMotorClient(MONGO_URL, serverSelectionTimeoutMS=10000)
    _async_db = _async_client[DB_NAME]

    info = await _async_client.server_info()
    print(f"  ✓ MongoDB connected (v{info.get('version', '?')})")
    print(f"  ✓ Database: {DB_NAME}")

    await _async_db.accounts.create_index("account_id", unique=True)
    await _async_db.accounts.create_index("risk_category")
    await _async_db.accounts.create_index("risk_score")
    await _async_db.transactions.create_index("sender_account")
    await _async_db.transactions.create_index("receiver_account")
    await _async_db.transactions.create_index("prediction_risk_category")
    await _async_db.transactions.create_index("datetime")
    await _async_db.training_metrics.create_index("run_id")
    await _async_db.predictions.create_index("created_at")

    return _async_db


async def close_async_db():
    global _async_client, _async_db
    if _async_client:
        _async_client.close()
        _async_client = None
        _async_db = None
        print("  MongoDB (async) disconnected.")


def get_async_db():
    return _async_db
