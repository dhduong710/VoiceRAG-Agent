"""Stable errors shared by the CLI, HTTP adapter, and integration team."""


class TTSError(Exception):
    """Lỗi của module TTS, gồm mã lỗi ổn định (``code``) và thông báo tiếng Việt."""

    def __init__(self, code: str, message: str):
        """Tạo lỗi với mã như ``EMPTY_TEXT`` và thông báo cho người dùng."""
        self.code = code
        self.message = message
        super().__init__(message)

    def to_dict(self) -> dict:
        """Dạng JSON trả về cho CLI/API: status, error_code, message."""
        return {"status": "error", "error_code": self.code, "message": self.message}
