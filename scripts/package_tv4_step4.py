"""Package only TV4 development evidence and source; never weights or runtime data."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
ROOT = Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--environment',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path.home()/'tv4_step4_submission.zip')
    a=p.parse_args(); run=a.run.resolve(); env=a.environment.resolve(); runs=(ROOT/'artifacts/runs').resolve()
    if run.parent!=runs or env.parent!=runs or not run.name.startswith('tv4_step4_gpu_') or not env.name.startswith('tv4_step4_environment_'):
        p.error('Expected Step 4 directories under artifacts/runs')
    required=['cases.json','effective_config.json','run_manifest.json','general_prompt.txt','document_prompt.txt','predictions.jsonl','review.csv','review_key.json','summary.json']
    for name in required:
        if not (run/name).is_file():p.error(f'Missing {run/name}')
    for name in ['tests.txt','scaffold.txt','environment.txt','gpu_server.log']:
        if not (env/name).is_file():p.error(f'Missing {env/name}')
    rows=[json.loads(l) for l in (run/'predictions.jsonl').read_text(encoding='utf-8').splitlines()]
    keys={(r['case_id'],r['arm'],r['repeat']) for r in rows}
    expected={(f'D{i:02d}',arm,j) for i in range(1,13) for arm in ('general_control','document') for j in range(1,4)}
    if len(rows)!=72 or keys!=expected:p.error('Incomplete or duplicate benchmark attempts (expected 72)')
    paths=[run,env,ROOT/'src/voicerag',ROOT/'configs',ROOT/'tests',ROOT/'evaluation/qa',ROOT/'docs/handover/tv4.md',ROOT/'requirements.txt',ROOT/'requirements-tv4.txt',ROOT/'pyproject.toml',ROOT/'.gitignore']
    paths.extend(ROOT/'scripts'/name for name in ['demo_llm.py','demo_conversation.py','demo_document_qa.py','benchmark_llm_pilot.py','benchmark_general_qa.py','benchmark_memory.py','benchmark_document_qa.py','check_scaffold.py','package_tv4_step4.py'])
    # Only the five prior review artifacts, not previous raw logs or private data.
    prior=runs/'tv4_step3_gpu_20261204_095608'
    paths.extend(prior/name for name in ['review.csv','quality_summary.json','quality_by_case.csv','review_report.md','review_provenance.json'] if (prior/name).is_file())
    output=a.out.expanduser().resolve();seen=set()
    with ZipFile(output,'x',ZIP_DEFLATED) as z:
        for path in paths:
            if not path.exists():p.error(f'Missing {path}')
            for f in sorted(path.rglob('*') if path.is_dir() else [path]):
                if not f.is_file() or f.is_symlink() or '__pycache__' in f.parts or f.suffix in {'.pyc','.gguf','.wav','.mp3','.pt','.pth','.sqlite3','.db','.pdf'}:continue
                name=f.relative_to(ROOT)
                if name not in seen:z.write(f,name);seen.add(name)
    with ZipFile(output) as z:
        if z.testzip() is not None:raise RuntimeError('ZIP integrity failure')
    print('PASS:',output,'files:',len(seen),'bytes:',output.stat().st_size)
    return 0
if __name__=='__main__':raise SystemExit(main())
