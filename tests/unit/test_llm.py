"""Mocked transport tests; no weights or network server required."""
from concurrent.futures import CancelledError
import io
import json
from urllib.error import URLError

import pytest

from voicerag.agent.cancel import CancelToken
from voicerag.common.errors import ErrorCode, VoiceRAGError
from voicerag.llm.backend import LLMConfig, LocalLLMBackend

MESSAGES = [{"role": "user", "content": "CNN là gì?"}]


def mock_reply(backend, monkeypatch, content="CNN là mạng neural tích chập.", token=None):
    def send(request, timeout):
        body = json.loads(request.data)
        assert request.full_url == "http://127.0.0.1:8080/v1/chat/completions"
        assert body["messages"] == MESSAGES
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["stream"] is False
        if token:
            token.cancel()
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": content,
                          "reasoning_content": "not for speech"}, "finish_reason": "stop"}],
                          "usage": {"prompt_tokens": 12, "completion_tokens": 8}}).encode())
    monkeypatch.setattr(backend._opener, "open", send)


def test_generate(monkeypatch):
    b = LocalLLMBackend(LLMConfig())
    mock_reply(b, monkeypatch, "<think>internal</think>CNN là mạng neural tích chập.")
    r = b.generate(MESSAGES)
    assert r.text == "CNN là mạng neural tích chập."
    assert r.completion_tokens == 8 and r.elapsed_ms >= 0


def test_cancel_before_request():
    b = LocalLLMBackend(LLMConfig())
    t = CancelToken(); t.cancel()
    with pytest.raises(CancelledError):
        b.generate(MESSAGES, t)


def test_cancel_after_request(monkeypatch):
    b = LocalLLMBackend(LLMConfig())
    t = CancelToken()
    mock_reply(b, monkeypatch, token=t)
    with pytest.raises(CancelledError):
        b.generate(MESSAGES, t)


@pytest.mark.parametrize("error, code", [(URLError("connection refused"), ErrorCode.MODEL_UNAVAILABLE),
                                         (TimeoutError(), ErrorCode.TIMEOUT)])
def test_transport_error(monkeypatch, error, code):
    b = LocalLLMBackend(LLMConfig())
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(b._opener, "open", fail)
    with pytest.raises(VoiceRAGError) as e:
        b.generate(MESSAGES)
    assert e.value.code == code


@pytest.mark.parametrize("content", ["", "<think>unfinished", "reasoning</think>"])
def test_bad_content(monkeypatch, content):
    b = LocalLLMBackend(LLMConfig())
    mock_reply(b, monkeypatch, content)
    with pytest.raises(VoiceRAGError):
        b.generate(MESSAGES)


def test_remote_url_rejected():
    with pytest.raises(ValueError):
        LocalLLMBackend(LLMConfig(base_url="https://example.com"))
