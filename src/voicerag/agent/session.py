"""Prevent concurrent turns from writing the same conversation."""
from contextlib import contextmanager


class ConversationBusy(Exception):
    pass


class ActiveTurns:
    def __init__(self):
        self.active = set()

    @contextmanager
    def claim(self, conversation_id):
        if conversation_id in self.active:
            raise ConversationBusy()
        self.active.add(conversation_id)
        try:
            yield
        finally:
            self.active.remove(conversation_id)
