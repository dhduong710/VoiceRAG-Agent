"""Presence-only private-input inventory. Does not read questions or test labels."""
import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    def path(p):
        return ROOT / p
    def count_jsonl(p):
        return sum(bool(line.strip()) for line in p.open(encoding='utf-8-sig')) if p.is_file() else None
    cfg = yaml.safe_load(path('configs/rag.yaml').read_text(encoding='utf-8'))
    corpus, index = path(cfg['corpus_dir']), path(cfg['index_dir'])
    inputs = ['data/qa/draft_v0/questions_draft.jsonl', 'data/qa/draft_v0/dialogs_dev.jsonl',
        'data/qa/draft_v0/source_manifest.json', 'data/qa/questions.jsonl', 'data/splits/split_map.csv',
        'data/speech/audio_manifest.csv', 'data/asr/asr_outputs.jsonl', 'data/retrieval/evaluation_lock.json']
    result = {'status':'presence_only_not_approved', 'files':{p:path(p).is_file() for p in inputs},
        'raw_pdf_count':len(list(path('data/corpus/raw_docs').rglob('*.pdf'))),
        'draft_questions_count':count_jsonl(path(inputs[0])), 'corpus_dir':cfg['corpus_dir'],
        'corpus_files':{n:(corpus / ('corpus/' + n if n != 'manifest.json' else n)).is_file() for n in ('chunks.jsonl','documents.jsonl','manifest.json')},
        'index_dir':cfg['index_dir'], 'index_manifest_present':(index/'manifest.json').is_file(),
        'min_score':cfg.get('min_score'), 'llm_model_present':path(yaml.safe_load(path('configs/llm.yaml').read_text(encoding='utf-8'))['model_path']).is_file()}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
