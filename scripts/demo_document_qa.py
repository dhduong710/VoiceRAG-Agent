"""Try Document QA with explicitly synthetic fixed evidence."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import yaml
from voicerag.common.schemas import ChatMessage, Passage
from voicerag.llm.backend import LLMConfig, LocalLLMBackend
from voicerag.llm.document import answer_document
from voicerag.llm.memory import MemoryPolicy
ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', default='D01')
    parser.add_argument('--config', type=Path, default=ROOT/'configs/llm.yaml')
    args = parser.parse_args()
    cases = json.loads((ROOT/'evaluation/qa/document_pilot_v1.json').read_text(encoding='utf-8'))
    case = next((c for c in cases if c['id'] == args.case), None)
    if case is None:
        parser.error('Unknown case; choose D01–D12')
    b = LocalLLMBackend(LLMConfig.from_yaml(args.config))
    policy = MemoryPolicy(context_size=int(yaml.safe_load(args.config.read_text())['context_size']))
    result = answer_document(case['query'], [ChatMessage(**m) for m in case['history']],
                             [Passage(**p) for p in case['passages']], b, policy)
    print('Synthetic fixture:', case['id'], case['query'])
    print('Agent:', result.answer.text)
    print(json.dumps({'action': result.answer.action, 'reason': result.reason,
                      'citations': [asdict(p) for p in result.answer.citations],
                      'generation': asdict(result.generation) if result.generation else None}, ensure_ascii=False, indent=2))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
