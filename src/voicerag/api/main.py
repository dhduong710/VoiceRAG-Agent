"""Local integration app with no model loads in mock mode."""
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from voicerag.agent.orchestrator import Pipeline
from voicerag.agent.services import load_services
from voicerag.agent.session import ActiveTurns
from voicerag.api.routes import router as chat_router
from voicerag.api.voice_ws import router as voice_router
from voicerag.common.logging import TurnLog
from voicerag.storage.conversations import Conversations
from voicerag.storage.db import Database

UI = Path(__file__).resolve().parents[1] / "ui"


@dataclass(frozen=True)
class Settings:
    mode: str = "mock"
    db: Path = Path("runtime/mock_chat.sqlite3")
    log: Path = Path("runtime/mock_turns.jsonl")
    timeout: float = 10.0
    top_k: int = 5
    voice_id: str = ""
    llm_config: Path = Path("configs/llm.yaml")
    llm_url: str | None = None
    asr: str = "mock"
    asr_config: Path | None = None
    asr_warmup: bool = True
    documents: bool = True  # False: document questions get a "coming soon" notice
    vad: str = "energy"  # mock/pilot with real ASR: energy gate or TV1 "silero"
    application_policy: bool = False  # opt-in interactive policy, not frozen evaluation
    quality_policy: bool = False  # P4.2 candidate only


def create_app(settings=None, services=None):
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app):
        app.state.settings = settings
        app.state.conversations = Conversations(Database(settings.db))
        app.state.active = ActiveTurns()
        selected = services or load_services(
            settings.mode, llm_config=settings.llm_config, llm_url=settings.llm_url,
            asr_backend=settings.asr, asr_config=settings.asr_config,
            documents=settings.documents, vad=settings.vad,
        )
        if settings.quality_policy and settings.mode == "real":
            from dataclasses import replace
            from voicerag.llm.backend import LLMConfig
            from voicerag.llm.quality_policy import wrap_quality_services
            config = LLMConfig.from_yaml(settings.llm_config)
            if settings.llm_url is not None:
                config = replace(config, base_url=settings.llm_url)
            selected = wrap_quality_services(selected, config, documents=settings.documents)
        elif settings.application_policy and settings.mode == "real":
            from voicerag.llm.application_policy import wrap_application_services
            selected = wrap_application_services(selected, documents=settings.documents)
        app.state.pipeline = Pipeline(selected, settings.timeout, settings.top_k, settings.voice_id)
        app.state.asr = selected.asr
        app.state.rag = selected.rag
        asr_id = "mock"
        if selected.asr is not None:
            asr_id = "whisper:" + (Path(settings.asr_config).stem if settings.asr_config else "default")
        app.state.log = TurnLog(settings.log, settings.mode, asr_id)
        if selected.asr is not None and settings.asr_warmup:
            # Load Whisper off the event loop; text chat stays available meanwhile.
            selected.asr.start_warmup()
        if selected.rag is not None and settings.asr_warmup:
            selected.rag.start_warmup()
        try:
            yield
        finally:
            app.state.pipeline.close()

    app = FastAPI(title="VoiceRAG-Agent", lifespan=lifespan)
    app.include_router(chat_router)
    app.include_router(voice_router)
    app.mount("/static", StaticFiles(directory=UI / "static"), name="static")

    @app.get("/", include_in_schema=False)
    async def home():
        return FileResponse(UI / "templates" / "index.html")

    return app
