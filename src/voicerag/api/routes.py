"""Text chat and shared conversation endpoints."""
from base64 import b64encode
from dataclasses import asdict
from time import perf_counter
from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from voicerag.agent.cancel import CancelToken
from voicerag.agent.model_info import describe_models
from voicerag.agent.orchestrator import StageFailure, Turn
from voicerag.agent.session import ConversationBusy
from voicerag.common.schemas import Answer

router = APIRouter(prefix="/api")


class ChatInput(BaseModel):
    conversation_id: str = Field(min_length=1, max_length=64)
    text: str = Field(min_length=1, max_length=4_000)


class ConversationRename(BaseModel):
    title: str = Field(max_length=80)


def require_conversation(app, conversation_id):
    if not app.state.conversations.exists(conversation_id):
        raise HTTPException(404, "Không tìm thấy cuộc trò chuyện.")


def error_payload(exc):
    return {"code": exc.code.value, "message": str(exc), "stage": exc.stage}


def audio_payload(chunk):
    return {
        "segment_id": chunk.segment_id,
        "sequence": chunk.sequence,
        "format": chunk.format,
        "sr_hz": chunk.sr_hz,
        "audio": b64encode(chunk.audio).decode("ascii"),
    }


def turn_payload(turn):
    return {
        "request_id": turn.request_id,
        "transcript": turn.transcript,
        "route": turn.route,
        "answer": asdict(turn.answer) if turn.answer else None,
        "stage_timings_ms": turn.timings,
    }


@router.get("/health")
async def health(request: Request):
    asr = getattr(request.app.state, "asr", None)
    rag = getattr(request.app.state, "rag", None)
    settings = request.app.state.settings
    return {"mode": settings.mode,
            "models": describe_models(settings.mode, settings.llm_config, asr, rag),
            "documents": request.app.state.settings.documents,
            "asr": asr.status() if asr is not None else {"backend": "mock", "state": "ready"},
            "rag": rag.status() if rag is not None else {"backend": "fixture", "state": "ready"}}


@router.post("/conversations", status_code=201)
async def create_conversation(request: Request):
    return request.app.state.conversations.create()


@router.get("/conversations")
async def conversations(request: Request):
    return request.app.state.conversations.list()


@router.get("/conversations/{conversation_id}/messages")
async def messages(conversation_id: str, request: Request):
    require_conversation(request.app, conversation_id)
    return request.app.state.conversations.messages(conversation_id)


@router.post("/conversations/{conversation_id}/messages/{message_id}/speech")
async def read_aloud(
    conversation_id: str, message_id: Annotated[int, Path(ge=1, le=2**63 - 1)], request: Request,
):
    state = request.app.state
    text = state.conversations.assistant_text(conversation_id, message_id)
    if text is None:
        raise HTTPException(404, "Không tìm thấy câu trả lời trong cuộc trò chuyện.")
    if not text.strip():
        raise HTTPException(422, "Câu trả lời không có nội dung để đọc.")
    turn = Turn(answer=Answer(text))
    try:
        chunks = await state.pipeline.speak(turn, CancelToken())
    except StageFailure as exc:
        status = {"TIMEOUT": 504, "MODEL_UNAVAILABLE": 503}.get(exc.code.value, 502)
        return JSONResponse(status_code=status, content={"error": error_payload(exc)})
    return JSONResponse(content={"chunks": [audio_payload(chunk) for chunk in chunks]},
                        headers={"Cache-Control": "no-store"})


@router.patch("/conversations/{conversation_id}")
async def rename_conversation(conversation_id: str, payload: ConversationRename, request: Request):
    title = " ".join(payload.title.split())
    if not title:
        raise HTTPException(422, "Hãy nhập tên hội thoại.")
    if not request.app.state.conversations.rename(conversation_id, title):
        raise HTTPException(404, "Không tìm thấy cuộc trò chuyện.")
    return {"id": conversation_id, "custom_title": title}


@router.delete("/conversations/{conversation_id}", status_code=204)
async def delete_conversation(conversation_id: str, request: Request):
    state = request.app.state
    try:
        with state.active.claim(conversation_id):
            if not state.conversations.delete(conversation_id):
                raise HTTPException(404, "Không tìm thấy cuộc trò chuyện.")
    except ConversationBusy:
        raise HTTPException(409, "Cuộc trò chuyện đang xử lý một lượt.") from None
    return Response(status_code=204)


@router.post("/chat")
async def chat(payload: ChatInput, request: Request):
    question = payload.text.strip()
    if not question:
        raise HTTPException(422, "Hãy nhập câu hỏi.")
    state = request.app.state
    conversation_id = payload.conversation_id
    require_conversation(request.app, conversation_id)
    turn = Turn(transcript=question)
    start = perf_counter()
    try:
        with state.active.claim(conversation_id):
            history = state.conversations.history(conversation_id)
            await state.pipeline.answer(turn, history, CancelToken())
            state.conversations.save_text(conversation_id, turn)
    except ConversationBusy:
        raise HTTPException(409, "Cuộc trò chuyện đang xử lý một lượt.") from None
    except StageFailure as exc:
        state.log.write(turn, "failed", (perf_counter() - start) * 1000, exc.code.value, channel="text")
        status = {"TIMEOUT": 504, "MODEL_UNAVAILABLE": 503}.get(exc.code.value, 422)
        return JSONResponse(status_code=status, content=dict(turn_payload(turn), error=error_payload(exc)))
    state.log.write(turn, "completed", (perf_counter() - start) * 1000, channel="text")
    return turn_payload(turn)
