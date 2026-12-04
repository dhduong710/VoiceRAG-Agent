"""Package Step 5 source, fixed-fixture results and runtime evidence only."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--environment',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path.home()/'tv4_step5_submission.zip');a=p.parse_args()
    run=a.run.resolve();env=a.environment.resolve();runs=(ROOT/'artifacts/runs').resolve()
    if run.parent!=runs or env.parent!=runs or not run.name.startswith('tv4_step5_gpu_') or not env.name.startswith('tv4_step5_environment_') or run.name.removeprefix('tv4_step5_gpu_')!=env.name.removeprefix('tv4_step5_environment_'):
        p.error('Expected matching Step 5 run/environment timestamp directories under artifacts/runs')
    required=['cases.json','effective_config.json','run_manifest.json','general_prompt.txt','document_prompt.txt','predictions.jsonl','review.csv','review_key.json','summary.json']
    env_files=['tests.txt','scaffold.txt','environment.txt','gpu_server.log']
    for directory,names in ((run,required),(env,env_files)):
        for name in names:
            if not (directory/name).is_file():p.error(f'Missing {directory/name}')
    rows=[json.loads(l) for l in (run/'predictions.jsonl').read_text(encoding='utf-8').splitlines()]
    cases=json.loads((run/'cases.json').read_text(encoding='utf-8'))
    expected={(f'S{i:02d}',j) for i in range(1,25) for j in range(1,4)}
    if len(rows)!=72 or {(r['case_id'],r['repeat']) for r in rows}!=expected or cases!=json.loads((ROOT/'evaluation/qa/service_pilot_v1.json').read_text(encoding='utf-8')):
        p.error('Expected frozen 24 cases x 3 repeats, exactly 72 unique attempts')
    paths=[*(run/n for n in required),*(env/n for n in env_files), ROOT/'src/voicerag',ROOT/'configs',ROOT/'tests',ROOT/'evaluation/qa',ROOT/'docs/handover/tv4.md',ROOT/'requirements.txt',ROOT/'requirements-tv4.txt',ROOT/'pyproject.toml',ROOT/'.gitignore']
    paths.extend(ROOT/'scripts'/name for name in ['demo_llm.py','demo_conversation.py','demo_document_qa.py','benchmark_llm_pilot.py','benchmark_general_qa.py','benchmark_memory.py','benchmark_document_qa.py','benchmark_service.py','package_tv4_step4.py','package_tv4_step5.py','check_scaffold.py'])
    # Include CI source if present and previous reviewed summaries (not raw runtime logs).
    paths.extend(sorted((ROOT/'.github/workflows').glob('*.yml')));paths.extend(sorted((ROOT/'.github/workflows').glob('*.yaml')))
    for prior in ('tv4_step2_gpu_20261204_091758','tv4_step3_gpu_20261204_095608','tv4_step4_gpu_20261204_104841'):
        paths.extend(runs/prior/n for n in ['review.csv','quality_summary.json','quality_by_case.csv','quality_by_question.csv','review_report.md','review_provenance.json'] if (runs/prior/n).is_file())
    for path in paths:
        if not path.exists():p.error(f'Missing {path}')
    output=a.out.expanduser().resolve();seen=set()
    with ZipFile(output,'x',ZIP_DEFLATED) as z:
        for path in paths:
            for f in sorted(path.rglob('*') if path.is_dir() else [path]):
                if not f.is_file() or f.is_symlink() or '__pycache__' in f.parts or f.suffix in {'.pyc','.gguf','.wav','.mp3','.pt','.pth','.sqlite3','.db','.pdf'}:continue
                name=f.relative_to(ROOT)
                if name not in seen:z.write(f,name);seen.add(name)
    with ZipFile(output) as z:
        if z.testzip() is not None:raise RuntimeError('ZIP integrity failure')
    print('PASS:',output,'files:',len(seen),'bytes:',output.stat().st_size)
    return 0
if __name__=='__main__':raise SystemExit(main())
