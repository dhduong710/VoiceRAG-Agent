"""Shared text and voice conversation history."""
from dataclasses import asdict
import json
from uuid import uuid4

from voicerag.common.schemas import ChatMessage


class Conversations:
    def __init__(self, database):
        self.database = database

    def create(self):
        conversation_id = uuid4().hex
        with self.database.connect() as db:
            db.execute("INSERT INTO conversations (id) VALUES (?)", (conversation_id,))
            return dict(db.execute("SELECT * FROM conversations WHERE id=?", (conversation_id,)).fetchone())

    def list(self):
        with self.database.connect() as db:
            return [dict(row) for row in db.execute("SELECT * FROM conversations ORDER BY rowid DESC")]

    def exists(self, conversation_id):
        with self.database.connect() as db:
            return db.execute("SELECT 1 FROM conversations WHERE id=?", (conversation_id,)).fetchone() is not None

    def delete(self, conversation_id):
        with self.database.connect() as db:
            return db.execute("DELETE FROM conversations WHERE id=?", (conversation_id,)).rowcount > 0

    def messages(self, conversation_id):
        with self.database.connect() as db:
            rows = db.execute("SELECT * FROM messages WHERE conversation_id=? ORDER BY id", (conversation_id,))
            return [dict(row, citations=json.loads(row["citations"])) for row in rows]

    def history(self, conversation_id):
        with self.database.connect() as db:
            rows = list(db.execute(
                "SELECT role, content, status FROM messages WHERE conversation_id=? ORDER BY id DESC LIMIT 24",
                (conversation_id,),
            ))
            return [ChatMessage(**dict(row)) for row in reversed(rows)]

    @staticmethod
    def _write(db, conversation_id, request_id, role, content, status, citations):
        db.execute(
            """INSERT INTO messages (conversation_id, request_id, role, content, status, citations)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(conversation_id, request_id, role) DO UPDATE SET
                   content=excluded.content, status=excluded.status, citations=excluded.citations""",
            (conversation_id, request_id, role, content, status,
             json.dumps([asdict(p) for p in citations], ensure_ascii=False)),
        )

    def save_text(self, conversation_id, turn):
        with self.database.connect() as db:
            self._write(db, conversation_id, turn.request_id, "user", turn.transcript, "completed", [])
            self._write(db, conversation_id, turn.request_id, "assistant", turn.answer.text,
                        "completed", turn.answer.citations)

    def save_transcript(self, conversation_id, turn):
        with self.database.connect() as db:
            self._write(db, conversation_id, turn.request_id, "user", turn.transcript, "completed", [])

    def save_played(self, conversation_id, turn, played_count):
        complete = played_count == len(turn.audio)
        spoken = " ".join(chunk.text.strip() for chunk in turn.audio[:played_count])
        with self.database.connect() as db:
            self._write(db, conversation_id, turn.request_id, "assistant", spoken,
                        "completed" if complete else "interrupted",
                        turn.answer.citations if complete else [])
