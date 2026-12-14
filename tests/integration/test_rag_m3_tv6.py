"""Optional actual TV6 pipeline boundary probe; no TV6 checkout is changed."""
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest


def test_real_retrieval_at_tv6_pipeline_boundary(tmp_path):
    root = Path(__file__).resolve().parents[2]
    snapshot = root / "runtime/tv3-m1/integration-baseline/VoiceRAG-Agent-feature-tv6-integration"
    if not snapshot.is_dir():
        pytest.skip("Optional supplied TV6 snapshot is unavailable")
    pytest.importorskip("yaml", reason="Install RAG dependencies for the optional TV6 probe")
    from voicerag.rag.config import load_settings
    configured_index = load_settings(root / "configs/rag.yaml").index_dir
    if not (configured_index / "manifest.json").is_file():
        pytest.skip("Optional TV6 snapshot and explicit M3 index build required")
    code = textwrap.dedent('''
        import asyncio,json,sys,faulthandler,os
        faulthandler.enable()
        print('checkpoint:child-started',flush=True)
        from pathlib import Path
        from dataclasses import replace
        import voicerag.rag
        root=Path(sys.argv[1])
        # Use TV6's actual harness and shared classes, with TV3's RAG package only.
        voicerag.rag.__path__=[str(root/'src/voicerag/rag')]
        from voicerag.agent.cancel import CancelToken
        from voicerag.agent.mock import MockServices
        from voicerag.agent.orchestrator import Pipeline,Turn,StageFailure
        from voicerag.agent.services import Services
        from voicerag.common.errors import ErrorCode
        from voicerag.common.schemas import PreparedQuery,Answer
        from voicerag.rag.config import load_settings
        from voicerag.rag.service import RAGService
        calls=[]; observed=[]
        settings=load_settings(root/'configs/rag.yaml')
        # Optional diagnostic override; normal integration uses the actual config.
        if 'TV3_M3_TEST_THREADS' in os.environ:
            settings=replace(settings,threads=int(os.environ['TV3_M3_TEST_THREADS']))
        real=RAGService(settings)
        print('checkpoint:imports-ready',flush=True)
        def retrieve(query,k):
            print('checkpoint:retrieve-enter',flush=True)
            calls.append(query)
            result=real.retrieve(query,k)
            print('checkpoint:retrieve-exit',flush=True)
            return result
        def prepare(transcript,history,confidence):
            route=transcript if transcript in ('general','clarify') else 'document'
            return PreparedQuery(transcript,'Dropout regularization overfitting',route,
                                 'clarify' if route=='clarify' else 'answer')
        def respond(prepared,history,passages,token):
            observed.append(prepared.transcript)
            return Answer('Synthetic QA adapter, not a model answer.',passages[:1])
        demo=MockServices()
        services=Services(demo.feed,demo.transcribe,retrieve,prepare,respond,demo.synthesize)
        async def check():
            pipeline=Pipeline(services,60,5)
            try:
                turn=await pipeline.answer(Turn(transcript='original ASR transcript'),[],CancelToken())
                print('checkpoint:document-complete',flush=True)
                assert len(turn.passages)==5 and turn.answer.citations[0].chunk_id==turn.passages[0].chunk_id
                assert calls==['Dropout regularization overfitting'] and observed[0]=='original ASR transcript'
                for mode in ('general','clarify'):
                    await pipeline.answer(Turn(transcript=mode),[],CancelToken())
                assert len(calls)==1
                print('checkpoint:routes-complete',flush=True)
            finally: pipeline.close()
            missing=RAGService(replace(load_settings(root/'configs/rag.yaml'),index_dir=Path(sys.argv[2])/'missing'))
            pipeline=Pipeline(replace(services,retrieve=missing.retrieve),60,5)
            try:
                try: await pipeline.answer(Turn(transcript='document request'),[],CancelToken())
                except StageFailure as exc:
                    assert exc.stage=='retrieve' and exc.code is ErrorCode.MODEL_UNAVAILABLE
                else: raise AssertionError('Missing index must remain a stage failure')
            finally: pipeline.close()
        asyncio.run(check())
        print('checkpoint:pipeline-complete',flush=True)
        print(json.dumps({'status':'passed','real_retrieval':True,'llm_asr_tts':'mocked/not_executed'}))
    ''')
    env = {**os.environ, "PYTHONPATH": str(snapshot / "src"), "HF_HUB_OFFLINE": "1", "USE_TORCH": "1", "PYTHONIOENCODING": "utf-8"}
    result = subprocess.run([sys.executable, "-c", code, str(root), str(tmp_path)],
                            cwd=snapshot, env=env, text=True, capture_output=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1])["status"] == "passed"
