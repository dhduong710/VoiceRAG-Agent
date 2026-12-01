import importlib
from voicerag.common.schemas import SpeechSegment, ASRResult, PreparedQuery
from voicerag.agent.cancel import CancelToken
from voicerag.agent.state import AgentState

def test_service_imports():
    for module in ("audio", "asr", "rag", "llm", "tts"):
        importlib.import_module(f"voicerag.{module}.service")

def test_schema_smoke():
    segment = SpeechSegment(b"\x00\x00", 16000, 0, 1)
    assert segment.sr_hz == 16000
    assert ASRResult("xin chào", "vi").confidence_proxy is None
    assert PreparedQuery("xin chào", "xin chào", "general").route == "general"
    assert AgentState.LISTENING.value == "LISTENING"

def test_cancel_idempotent():
    token = CancelToken()
    assert not token.cancelled
    token.cancel()
    token.cancel()
    assert token.cancelled
