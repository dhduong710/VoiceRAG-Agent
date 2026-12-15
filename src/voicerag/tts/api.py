"""Optional HTTP adapter and a small, offline TTS demonstration page.

Importing this module does not load a voice or start a server. Install the
``api`` extra before calling :func:`create_app`.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

if TYPE_CHECKING:
    from .service import TTSService

try:
    from fastapi import FastAPI, Request
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
    from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr
except ImportError:
    _API_AVAILABLE = False
else:
    _API_AVAILABLE = True

    class SynthesizeRequest(BaseModel):
        """The small contract consumed by the team's integration module."""

        model_config = ConfigDict(extra="forbid")

        answer_text: Annotated[StrictStr, Field(min_length=1, max_length=5000)]
        request_id: (
            Annotated[
                StrictStr,
                Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9_-]+$"),
            ]
            | None
        ) = None
        voice_id: Annotated[StrictStr, Field(min_length=1, max_length=100)] | None = None
        length_scale: Annotated[float, Field(strict=True, ge=0.5, le=2.0)] = 1.0
        normalize: StrictBool = True


_AUDIO_ID = re.compile(r"^[a-f0-9]{32}$")
_CLIENT_ERRORS = {
    "INVALID_INPUT",
    "EMPTY_TEXT",
    "TEXT_TOO_LONG",
    "INVALID_REQUEST_ID",
    "INVALID_AUDIO_ID",
    "VOICE_NOT_FOUND",
    "INVALID_SPEED",
    "INVALID_LENGTH_SCALE",
}
_UNAVAILABLE_ERRORS = {"MODEL_NOT_FOUND", "ENGINE_UNAVAILABLE"}


def create_app(service: TTSService | None = None) -> FastAPI:
    """Build an app around one reusable service instance.

    The provided service makes this adapter testable without downloading any
    models. A default service is only constructed when the factory is called.
    """
    if not _API_AVAILABLE:
        raise RuntimeError("HTTP dependencies are missing. Install the project's api extra.")

    from .errors import TTSError

    if service is None:
        from .service import create_default_service

        service = create_default_service()

    app = FastAPI(
        title="VoiceRAG TTS",
        description="Local Vietnamese text-to-speech module for TV5.",
        version="0.1.0",
    )
    app.state.tts_service = service

    @app.exception_handler(TTSError)
    async def tts_error_handler(_request: Request, exc: TTSError) -> JSONResponse:
        if exc.code in _CLIENT_ERRORS:
            status_code = 400
        elif exc.code == "AUDIO_NOT_FOUND":
            status_code = 404
        elif exc.code in _UNAVAILABLE_ERRORS:
            status_code = 503
        else:
            status_code = 500
        return JSONResponse(
            status_code=status_code,
            content={"status": "error", "error_code": exc.code, "message": exc.message},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Do not echo raw user input or exception objects in the response.
        details = [
            {"field": list(error["loc"]), "type": error["type"], "message": error["msg"]}
            for error in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={
                "status": "error",
                "error_code": "INVALID_REQUEST",
                "message": "Dữ liệu gửi lên không hợp lệ.",
                "details": details,
            },
        )

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> HTMLResponse:
        html_path = Path(__file__).parent / "web" / "index.html"
        return HTMLResponse(
            html_path.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/health")
    def health() -> dict:
        return service.health()

    @app.post("/tts/synthesize")
    def synthesize(payload: SynthesizeRequest) -> dict:
        result = service.synthesize(
            payload.answer_text,
            request_id=payload.request_id,
            voice_id=payload.voice_id,
            length_scale=payload.length_scale,
            normalize=payload.normalize,
        )
        response = result.to_dict()
        # Filesystem paths are for local Python callers. A browser uses this
        # app's audio endpoint, and must not receive a backend-local path.
        response.pop("audio_path", None)
        audio_id = response.get("audio_id", "")
        if not isinstance(audio_id, str) or not _AUDIO_ID.fullmatch(audio_id):
            raise TTSError("SYNTHESIS_FAILED", "Kết quả âm thanh không hợp lệ.")
        response["audio_url"] = f"/tts/audio/{audio_id}"
        return response

    @app.get("/tts/audio/{audio_id}")
    def audio(audio_id: str) -> FileResponse:
        if not _AUDIO_ID.fullmatch(audio_id):
            raise TTSError("INVALID_AUDIO_ID", "Mã âm thanh không hợp lệ.")
        path = service.audio_path(audio_id)
        if not path.is_file():
            raise TTSError("AUDIO_NOT_FOUND", "Không tìm thấy âm thanh.")
        return FileResponse(
            path,
            media_type="audio/wav",
            filename=f"{audio_id}.wav",
            content_disposition_type="inline",
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        )

    return app
