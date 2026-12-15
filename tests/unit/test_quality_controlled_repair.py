import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/quality_upgrade'))
from controlled_repair import messages, parse_candidate, guard, distance


def test_parser():
    raw='Sích moi là gì?'
    assert parse_candidate('{"query":"Sigmoid là gì?"}','stop',raw)==('Sigmoid là gì?','valid')
    for text,finish in [('```json\n{}\n```','stop'),('{"query":"x","extra":1}','stop'),('{"query":"x"}','length'),('{"query":""}','stop')]:
        assert parse_candidate(text,finish,raw)[0]==raw


def test_guard():
    assert guard('Sích moi là gì?','Sigmoid là gì?')[0]
    assert not guard('Tại sao không dùng 2 lớp?','Tại sao dùng 3 lớp?')[0]
    assert guard('Tại sao không dùng CNN?','Tại sao dùng CNN?')[1]=='negation_changed'
    assert not guard('CNN là gì?','CNN là mạng tích chập thường dùng trong xử lý hình ảnh.')[0]
    assert guard('CNN là gì?','cnn là gì')[1]=='unchanged'
    assert distance(['a','b'],['a','c'])==1


def test_prompt_has_no_reference_fields():
    m=messages('test transcript','CNN, RNN')
    assert len(m)==2 and 'test transcript' in m[1]['content'] and 'CNN, RNN' in m[1]['content']
    assert 'gold' not in m[1]['content']
