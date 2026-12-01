from enum import Enum

class ErrorCode(str, Enum):
    NO_SPEECH = "NO_SPEECH"
    BAD_AUDIO = "BAD_AUDIO"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    TIMEOUT = "TIMEOUT"
    NO_EVIDENCE = "NO_EVIDENCE"
    TTS_FAILED = "TTS_FAILED"

class VoiceRAGError(Exception):
    def __init__(self, code: ErrorCode, message: str):
        self.code = code
        super().__init__(message)
