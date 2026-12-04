"""In-memory text-only demo. TV6 owns actual shared history and ACKs."""
import argparse
import json
from pathlib import Path
import yaml
from voicerag.common.schemas import ChatMessage
from voicerag.common.errors import VoiceRAGError
from voicerag.llm.backend import LLMConfig, LocalLLMBackend
from voicerag.llm.conversation import answer_conversation
from voicerag.llm.memory import MemoryPolicy
from voicerag.llm.prompts import DEFAULT_PROFILE, PROMPTS
ROOT = Path(__file__).resolve().parents[1]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT/'configs/llm.yaml')
    p.add_argument('--profile', choices=tuple(PROMPTS), default=DEFAULT_PROFILE)
    p.add_argument('--no-memory', action='store_true')
    a = p.parse_args()
    b = LocalLLMBackend(LLMConfig.from_yaml(a.config))
    policy = MemoryPolicy(context_size=int(yaml.safe_load(a.config.read_text())['context_size']))
    history = []
    print('Text-only local demo; /reset clears context; /exit quits.')
    while True:
        try: q = input('You: ').strip()
        except (EOFError, KeyboardInterrupt): return 0
        if q == '/exit': return 0
        if q == '/reset': history.clear(); print('History cleared'); continue
        if not q: continue
        try: r = answer_conversation(q, [] if a.no_memory else history, b, policy, a.profile)
        except (VoiceRAGError, ValueError) as e: print('ERROR:', e); continue
        print('Agent:', r.generation.text)
        print(json.dumps({'included_turns':r.context.included_turns,'dropped_turns':r.context.dropped_turns,
                          'estimated_prompt_tokens':r.context.prompt_tokens,'actual_prompt_tokens':r.generation.prompt_tokens,
                          'elapsed_ms':r.generation.elapsed_ms,'finish_reason':r.generation.finish_reason}))
        # text demo commits actual displayed content; never simulates voice playback ACKs.
        history.extend([ChatMessage('user', q), ChatMessage('assistant', r.generation.text)])
if __name__ == '__main__': raise SystemExit(main())
