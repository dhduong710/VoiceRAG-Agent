"""Normalize Vietnamese references and hypotheses for ASR scoring."""

import unicodedata


def normalize_for_scoring(text: str) -> str:
    normalized = unicodedata.normalize("NFC", text).lower()
    words = "".join(
        " " if unicodedata.category(char).startswith("P") else char
        for char in normalized
    )
    return " ".join(words.split())
