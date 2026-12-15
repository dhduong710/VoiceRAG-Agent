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
            rows = db.execute(
                """SELECT c.id, c.created_at, c.custom_title,
                          (SELECT substr(m.content, 1, 96)
                           FROM messages AS m
                           WHERE m.conversation_id = c.id AND m.role = 'user'
                           ORDER BY m.id LIMIT 1) AS title
                   FROM conversations AS c ORDER BY c.rowid DESC"""
            )
            return [dict(row) for row in rows]

    def exists(self, conversation_id):
        with self.database.connect() as db:
            return db.execute("SELECT 1 FROM conversations WHERE id=?", (conversation_id,)).fetchone() is not None

    def rename(self, conversation_id, title):
        with self.database.connect() as db:
            return db.execute(
                "UPDATE conversations SET custom_title = ? WHERE id = ?", (title, conversation_id)
            ).rowcount > 0

    def delete(self, conversation_id):
        with self.database.connect() as db:
            return db.execute("DELETE FROM conversations WHERE id=?", (conversation_id,)).rowcount > 0

    def messages(self, conversation_id):
        with self.database.connect() as db:
            rows = db.execute("SELECT * FROM messages WHERE conversation_id=? ORDER BY id", (conversation_id,))
            return [dict(row, citations=json.loads(row["citations"])) for row in rows]

    def assistant_text(self, conversation_id, message_id):
        with self.database.connect() as db:
            row = db.execute(
                "SELECT content FROM messages WHERE conversation_id=? AND id=? AND role='assistant'",
                (conversation_id, message_id),
            ).fetchone()
            return row["content"] if row else None

    def history(self, conversation_id):
        with self.database.connect() as db:
            pairs = list(db.execute(
                """SELECT u.content AS question, a.content AS answer, a.status AS answer_status
                   FROM messages AS u
                   JOIN messages AS a ON a.conversation_id = u.conversation_id
                                     AND a.request_id = u.request_id AND a.role = 'assistant'
                   WHERE u.conversation_id = ? AND u.role = 'user' AND u.status = 'completed'
                   ORDER BY u.id DESC LIMIT 12""",
                (conversation_id,),
            ))
        return [message for pair in reversed(pairs) for message in (
            ChatMessage("user", pair["question"]),
            ChatMessage("assistant", pair["answer"], pair["answer_status"]),
        )]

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

    def mark_interrupted(self, conversation_id, turn):
        # An empty status marker records an interrupted response with no confirmed playback.
        # A previously confirmed portion (or an already completed reply) is left intact.
        with self.database.connect() as db:
            db.execute(
                """INSERT INTO messages (conversation_id, request_id, role, content, status, citations)
                   SELECT conversation_id, request_id, 'assistant', '', 'interrupted', '[]'
                   FROM messages WHERE conversation_id=? AND request_id=? AND role='user'
                   ON CONFLICT(conversation_id, request_id, role) DO NOTHING""",
                (conversation_id, turn.request_id),
            )

    def save_played(self, conversation_id, turn, played_count):
        complete = played_count == len(turn.audio)
        spoken = " ".join(chunk.text.strip() for chunk in turn.audio[:played_count])
        with self.database.connect() as db:
            self._write(db, conversation_id, turn.request_id, "assistant", spoken,
                        "completed" if complete else "interrupted",
                        turn.answer.citations if complete else [])
