"""Synchronous local llama.cpp HTTP adapter; no routing or RAG yet."""
from concurrent.futures import CancelledError
from dataclasses import dataclass
import json
from pathlib import Path
import re
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, ProxyHandler, build_opener

from voicerag.agent.cancel import CancelToken
from voicerag.common.errors import ErrorCode, VoiceRAGError


@dataclass(frozen=True)
class LLMConfig:
    base_url: str = "http://127.0.0.1:8080"
    model_alias: str = "qwen3-1.7b"
    max_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    min_p: float = 0.0
    presence_penalty: float = 1.5
    seed: int = 42
    timeout_s: float = 120
    enable_thinking: bool = False

    @classmethod
    def from_yaml(cls, path: str | Path):
        import yaml  # optional TV4 dependency
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


@dataclass(frozen=True)
class GenerationResult:
    text: str
    elapsed_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None
    finish_reason: str | None


class LocalLLMBackend:
    def __init__(self, config: LLMConfig):
        url = urlsplit(config.base_url)
        if (url.scheme != "http" or url.hostname not in {"127.0.0.1", "localhost", "::1"}
                or url.username or url.password or url.path not in {"", "/"}
                or url.query or url.fragment):
            raise ValueError("Day 1 requires a local HTTP llama-server URL")
        if config.max_tokens < 1 or config.timeout_s <= 0:
            raise ValueError("max_tokens and timeout_s must be positive")
        self.config = config
        self._opener = build_opener(ProxyHandler({}))

    @staticmethod
    def _check_cancel(token: CancelToken | None):
        if token is not None and token.cancelled:
            raise CancelledError("LLM generation cancelled")

    def count_prompt_tokens(self, messages: list[dict[str, str]],
                            cancel_token: CancelToken | None = None) -> int:
        """Use server chat template + tokenizer; no model generation."""
        def post(path, payload):
            self._check_cancel(cancel_token)
            request = Request(self.config.base_url.rstrip('/') + path,
                              data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
                              headers={'Content-Type': 'application/json'}, method='POST')
            try:
                with self._opener.open(request, timeout=self.config.timeout_s) as response:
                    value = json.load(response)
            except (TimeoutError, URLError, OSError, ValueError) as exc:
                self._check_cancel(cancel_token)
                timed_out = isinstance(exc, TimeoutError) or isinstance(getattr(exc, 'reason', None), TimeoutError)
                raise VoiceRAGError(ErrorCode.TIMEOUT if timed_out else ErrorCode.MODEL_UNAVAILABLE,
                                    f'Context tokenizer request failed: {path}') from exc
            self._check_cancel(cancel_token)
            return value
        try:
            prompt = post('/apply-template', {'messages': messages,
                         'chat_template_kwargs': {'enable_thinking': self.config.enable_thinking}})['prompt']
            if not isinstance(prompt, str) or not prompt:
                raise ValueError('Invalid rendered prompt')
            tokens = post('/tokenize', {'content': prompt, 'add_special': True,
                                        'parse_special': True})['tokens']
            if not isinstance(tokens, list) or not tokens or any(type(t) is not int for t in tokens):
                raise ValueError('Invalid token IDs')
            return len(tokens)
        except (KeyError, TypeError, ValueError) as exc:
            raise VoiceRAGError(ErrorCode.MODEL_UNAVAILABLE, 'Invalid context tokenizer response') from exc

    def generate(self, messages: list[dict[str, str]],
                 cancel_token: CancelToken | None = None) -> GenerationResult:
        self._check_cancel(cancel_token)
        if not messages or not all(m.get("role") in {"system", "user", "assistant"}
                                   and isinstance(m.get("content"), str)
                                   and m["content"].strip() for m in messages):
            raise ValueError("Expected non-empty chat messages with valid roles")
        c = self.config
        payload = {"model": c.model_alias, "messages": messages, "stream": False,
                   "max_tokens": c.max_tokens, "temperature": c.temperature,
                   "top_p": c.top_p, "top_k": c.top_k, "min_p": c.min_p,
                   "presence_penalty": c.presence_penalty, "seed": c.seed,
                   "chat_template_kwargs": {"enable_thinking": c.enable_thinking}}
        request = Request(c.base_url.rstrip("/") + "/v1/chat/completions",
                          data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                          headers={"Content-Type": "application/json"}, method="POST")
        start = perf_counter()
        try:
            with self._opener.open(request, timeout=c.timeout_s) as response:
                data = json.load(response)
        except HTTPError as exc:
            self._check_cancel(cancel_token)
            raise VoiceRAGError(ErrorCode.MODEL_UNAVAILABLE,
                                f"llama-server HTTP {exc.code}") from exc
        except (TimeoutError, URLError) as exc:
            self._check_cancel(cancel_token)
            timed_out = isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError)
            code = ErrorCode.TIMEOUT if timed_out else ErrorCode.MODEL_UNAVAILABLE
            raise VoiceRAGError(code, f"Local LLM request failed: {exc}") from exc
        except (ValueError, OSError) as exc:
            self._check_cancel(cancel_token)
            raise VoiceRAGError(ErrorCode.MODEL_UNAVAILABLE, "Invalid LLM response") from exc
        self._check_cancel(cancel_token)
        elapsed_ms = (perf_counter() - start) * 1000
        try:
            choice = data["choices"][0]
            text = choice["message"]["content"]
            if not isinstance(text, str):
                raise TypeError("Expected text content")
            # Do not return reasoning text to the caller/TTS. If a backend leaks
            # an unfinished or unmatched tag, reject rather than speak it.
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
            if not text or re.search(r"</?think\b", text, re.IGNORECASE):
                raise ValueError("Missing final answer or unclosed reasoning tag")
            usage = data.get("usage") or {}
            return GenerationResult(text, elapsed_ms, usage.get("prompt_tokens"),
                                    usage.get("completion_tokens"), choice.get("finish_reason"))
        except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
            raise VoiceRAGError(ErrorCode.MODEL_UNAVAILABLE,
                                "LLM did not return a usable final answer") from exc
