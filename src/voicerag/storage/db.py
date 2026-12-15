"""SQLite connections are short lived; message writes use transactions."""
from contextlib import closing, contextmanager
from pathlib import Path
import sqlite3


class Database:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    custom_title TEXT
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    request_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    status TEXT NOT NULL,
                    citations TEXT NOT NULL,
                    UNIQUE(conversation_id, request_id, role)
                );
            """)
            db.execute("BEGIN IMMEDIATE")
            columns = db.execute("PRAGMA table_info(conversations)")
            if not any(column["name"] == "custom_title" for column in columns):
                db.execute("ALTER TABLE conversations ADD COLUMN custom_title TEXT")

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            with db:
                yield db
