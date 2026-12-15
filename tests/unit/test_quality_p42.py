import pytest
from voicerag.agent.cancel import CancelToken
from voicerag.common.schemas import ChatMessage, Passage
from voicerag.llm.application_policy import wrap_application_services
from voicerag.llm.service import prepare_query, respond_detailed
from voicerag.llm.quality_policy import quality_prepare, QualityBackend, GENERAL_QUALITY, DOCUMENT_QUALITY
from voicerag.llm.prompt_templates.general import BASELINE_V1
from voicerag.llm.prompt_templates.document import DOCUMENT_V1

@pytest.mark.parametrize('query,route', [('Với ảnh 7x7, kernel 3x3, stride 1, padding 1, kích thước output là gì?', 'document'), ('Kernel Linux hoạt động thế nào?', 'general'), ('Dịch từ attention sang tiếng Việt','general'), ('Kênh truyền hình CNN là gì?', 'general'), ('U-Net dùng làm gì?', 'document'), ('Vì sao?', 'clarify'), ('Theo tài liệu, seed là bao nhiêu?', 'document')])
def test_route(query,route):
    p=quality_prepare(prepare_query,query,[])
    assert p.route==route and p.transcript==query

def test_followup():
    q='Tính output với kernel 3 và padding 1'; h=[ChatMessage('user',q),ChatMessage('assistant','Đáp án')]
    assert quality_prepare(prepare_query,'Vì sao?',h).query==q+'\nVì sao?'
    h.extend([ChatMessage('user','Thời tiết thế nào?'),ChatMessage('assistant','Không có dữ liệu')])
    assert quality_prepare(prepare_query,'Vì sao?',h).route=='general'

def test_prompts():
    for old,new in [(BASELINE_V1,GENERAL_QUALITY),(DOCUMENT_V1,DOCUMENT_QUALITY)]:
        m=[{'role':'system','content':old+'\nmarker'},{'role':'user','content':'query'}]
        assert QualityBackend.messages(m)[0]['content']==new+'\nmarker'
        assert m[0]['content']==old+'\nmarker'
        assert QualityBackend.messages(m)[1]==m[1]

def test_conflict_and_no_evidence():
    q='Theo tài liệu, seed của cùng thí nghiệm X là bao nhiêu?'
    ps=[Passage('a','d',1,'Thí nghiệm X sử dụng seed 17. Không có thông tin phiên bản.',.8),Passage('b','d',2,'Thí nghiệm X sử dụng seed 83. Không có thông tin phiên bản.',.8)]
    assert respond_detailed(q,[],ps,CancelToken(),route='document').reason=='scoped_seed_conflict'
    assert respond_detailed(q,[],[],CancelToken(),route='document').reason=='no_evidence'
