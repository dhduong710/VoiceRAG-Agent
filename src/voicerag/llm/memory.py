"""Stateless context selection from TV6's committed, conversation-scoped history."""
from dataclasses import dataclass
from typing import Callable, Sequence
from voicerag.common.schemas import ChatMessage
from voicerag.llm.prompts import build_general_prompt, DEFAULT_PROFILE


@dataclass(frozen=True)
class MemoryPolicy:
    context_size: int = 4096
    max_history_turns: int = 6
    safety_tokens: int = 128


@dataclass(frozen=True)
class ContextSelection:
    messages: list[dict[str, str]]
    prompt_tokens: int
    included_turns: int
    dropped_turns: int


def build_context(query: str, history: Sequence[ChatMessage], count_tokens: Callable,
                  max_output_tokens: int, policy: MemoryPolicy = MemoryPolicy(),
                  profile: str = DEFAULT_PROFILE, *, mark_interrupted: bool = False) -> ContextSelection:
    """Keep a contiguous suffix of complete turns; never truncate current input.

    Caller passes only prior committed messages (not current question), in order.
    Interrupted assistant content MUST already be the ACK-confirmed spoken prefix.
    Empty interrupted assistant turns are omitted as a pair, not invented.
    """
    return select_context(build_general_prompt(query, profile), history, count_tokens,
                          max_output_tokens, policy, mark_interrupted=mark_interrupted)


def select_context(base: list[dict[str, str]], history: Sequence[ChatMessage],
                   count_tokens: Callable, max_output_tokens: int,
                   policy: MemoryPolicy = MemoryPolicy(), *, mark_interrupted: bool = False) -> ContextSelection:
    """Shared budget selection for a fixed system message and final user message."""
    if (len(base) != 2 or [m.get('role') for m in base] != ['system', 'user']
            or any(not isinstance(m.get('content'), str) or not m['content'].strip() for m in base)):
        raise ValueError('Expected system and user base messages')
    if policy.max_history_turns < 0 or policy.safety_tokens < 0 or max_output_tokens < 1:
        raise ValueError('Invalid memory policy')
    budget = policy.context_size - max_output_tokens - policy.safety_tokens
    if budget <= 0:
        raise ValueError('Invalid context budget')
    if len(history) % 2:
        raise ValueError('History must contain prior complete user/assistant pairs')
    pairs = []
    for i in range(0, len(history), 2):
        u, a = history[i:i+2]
        if (u.role != 'user' or a.role != 'assistant' or u.status != 'completed'
                or a.status not in ('completed', 'interrupted')
                or not isinstance(u.content, str) or not u.content.strip()
                or not isinstance(a.content, str)):
            raise ValueError('Invalid committed history pair')
        if mark_interrupted and a.status == 'interrupted':
            # Explicit metadata, not a claim that the marker was spoken.
            content = ('[Playback interrupted; only the following text was confirmed played: ' +
                       a.content + ']') if a.content.strip() else '[Playback interrupted; no assistant text was confirmed played.]'
            pairs.append([{'role': 'user', 'content': u.content},
                          {'role': 'assistant', 'content': content}])
            continue
        if not a.content.strip():
            if a.status == 'interrupted':
                continue
            raise ValueError('Empty completed assistant message')
        pairs.append([{'role': 'user', 'content': u.content},
                      {'role': 'assistant', 'content': a.content}])
    if mark_interrupted and any(m.status == 'interrupted' for m in history):
        base = [{'role': 'system', 'content': base[0]['content'] +
                 "\nPlayback markers describe confirmed playback only, not spoken words. Do not infer unplayed content."}, base[-1]]
    n = count_tokens(base)
    if n > budget:
        raise ValueError('Current question exceeds context budget; shorten it')
    kept = []
    for pair in reversed(pairs[-policy.max_history_turns:] if policy.max_history_turns else []):
        candidate = [base[0], *pair, *kept, base[-1]]
        measured = count_tokens(candidate)
        if measured > budget:
            break
        kept = [*pair, *kept]
        n = measured
    return ContextSelection([base[0], *kept, base[-1]], n, len(kept)//2,
                            len(history)//2-len(kept)//2)
