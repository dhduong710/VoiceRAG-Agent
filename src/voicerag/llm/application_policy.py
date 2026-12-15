"""Interactive course assistant policy, separate from frozen evaluation methods."""
from concurrent.futures import CancelledError
from dataclasses import replace
import re

from voicerag.common.schemas import Answer, PreparedQuery
from voicerag.llm.router import FOLLOW, explicit_route, normalize

IDENTITY = ('Mình là VoiceRAG, trợ lý AI tiếng Việt. '
            'Bạn có thể trò chuyện bằng văn bản hoặc giọng nói, đặt câu hỏi và tìm hiểu tài liệu kèm trích dẫn.')
GREETING = 'Chào bạn! Mình là VoiceRAG. Hôm nay mình có thể giúp gì cho bạn?'
# Only whole, standalone requests: do not hijack translation or compound questions.
_IDENTITY = re.compile(r'(?:bạn là ai|bạn tên gì|(?:hãy )?(?:tự )?giới thiệu (?:bản thân|về bạn|về mình)(?: trong một câu)?|(?:xin chào,? )?hãy tự giới thiệu trong một câu|bạn có thể làm gì|bạn làm được gì)[.!? ]*')
_GREETING = re.compile(r'(?:xin chào|chào bạn|chào|hello|hi)[.!? ]*')
# Narrow course-domain defaults; explicit news, personal names and translation still use legacy routing.
_DEFINITION = re.compile(r'(?:(?:giải thích|định nghĩa) )?(?:cnn|adam|auto[ -]?encoder)(?: là gì| nghĩa là gì)?[.!? ]*')


def identity_answer(query):
    t = normalize(query)
    if _IDENTITY.fullmatch(t):
        return IDENTITY
    if _GREETING.fullmatch(t):
        return GREETING
    return None


def course_route(text):
    return explicit_route(text) or ('document' if _DEFINITION.fullmatch(normalize(text)) else None)


def wrap_application_services(services, *, documents=True):
    """Do not change ASR transcripts, gold evidence or the experimental repair path."""
    original_prepare = services.prepare_query
    original_respond = services.respond_prepared

    def prepare(transcript, history, confidence_proxy=None):
        if identity_answer(transcript):
            return PreparedQuery(transcript, transcript, 'general')
        base = original_prepare(transcript, history, confidence_proxy)
        if not documents:
            return base
        if _DEFINITION.fullmatch(normalize(transcript)):
            return PreparedQuery(transcript, transcript, 'document')
        if FOLLOW.search(normalize(transcript)):
            # Walk past dependent follow-ups only; never cross a new independent topic.
            for message in reversed(history[-12:]):
                if message.role != 'user' or message.status != 'completed' or not message.content.strip():
                    continue
                if FOLLOW.search(normalize(message.content)):
                    continue
                if course_route(message.content) == 'document':
                    return PreparedQuery(transcript, message.content + '\n' + transcript, 'document')
                break
        return base

    def respond(prepared, history, passages, cancel_token):
        if cancel_token.cancelled:
            raise CancelledError('QA cancelled')
        text = identity_answer(prepared.transcript) if prepared.route == 'general' else None
        if text is not None:
            return Answer(text)
        return original_respond(prepared, history, passages, cancel_token)

    return replace(services, prepare_query=prepare, respond_prepared=respond)
