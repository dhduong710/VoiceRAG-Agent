from concurrent.futures import CancelledError
import pytest
from voicerag.agent.cancel import CancelToken
from voicerag.agent.services import load_services
from voicerag.common.schemas import ChatMessage
from voicerag.llm.application_policy import wrap_application_services, identity_answer
from voicerag.llm.service import prepare_query, respond_prepared
from dataclasses import replace


def policy(documents=True):
    original = replace(load_services('mock'), prepare_query=prepare_query, respond_prepared=respond_prepared)
    return wrap_application_services(original, documents=documents)

@pytest.mark.parametrize('q',['Bạn là ai?', 'Xin chào, hãy tự giới thiệu trong một câu.', 'Chào bạn', 'Bạn làm được gì?'])
def test_identity(q):
    p=policy(); prepared=p.prepare_query(q,[])
    result=p.respond_prepared(prepared,[],[],CancelToken())
    assert prepared.route=='general' and 'VoiceRAG' in result.text and not result.citations

@pytest.mark.parametrize('q',['CNN là gì?', 'Adam là gì?', 'Auto encoder là gì?'])
def test_domain_defaults(q):
    p=policy().prepare_query(q,[])
    assert p.route=='document' and p.transcript==q and p.query==q

@pytest.mark.parametrize('q',['CNN là kênh truyền hình nào?', 'Dịch từ CNN sang tiếng Việt', 'Adam là tên người nào?'])
def test_explicit_general(q):
    assert policy().prepare_query(q,[]).route=='general'

def test_follow_up():
    history=[ChatMessage('user','CNN là gì?'),ChatMessage('assistant','Mạng tích chập'),ChatMessage('user','Nó có ưu điểm gì?'),ChatMessage('assistant','Có thể học đặc trưng')]
    p=policy().prepare_query('Cho ví dụ?',history)
    assert p.route=='document' and p.query=='CNN là gì?\nCho ví dụ?'
    history += [ChatMessage('user','Thời tiết thế nào?')]
    assert policy().prepare_query('Cho ví dụ?',history).route=='general'

def test_legacy_and_no_document_policy():
    assert prepare_query('CNN là gì?',[]).route=='clarify'
    assert policy(False).prepare_query('CNN là gì?',[]).route=='clarify'
    assert identity_answer('Dịch câu bạn là ai') is None

def test_cancelled_identity():
    p=policy(); t=CancelToken(); t.cancel()
    with pytest.raises(CancelledError): p.respond_prepared(p.prepare_query('Bạn là ai?',[]),[],[],t)


def test_citation_display_labels():
    import json
    from pathlib import Path
    import shutil
    import subprocess
    node = shutil.which('node')
    if not node:
        pytest.skip('Node.js unavailable')
    path=Path(__file__).resolve().parents[2]/'src/voicerag/ui/static/citation-labels.js'
    script=f'import {{citationLabel}} from "{path.as_uri()}"; console.log(JSON.stringify([citationLabel({{doc_id:"doc_dl_l02_6c1cee7ebb13980f",page:6}}),citationLabel({{doc_id:"new-doc",page:1}})]));'
    result=subprocess.run([node,'--input-type=module','-e',script],capture_output=True,text=True,check=True)
    assert json.loads(result.stdout)==['L2 · Convolutional Networks · Trang 6','new-doc · Trang 1']
