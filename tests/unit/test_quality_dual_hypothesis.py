import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/quality_upgrade'))
from dual_hypothesis import canonical,confidence,should_try,weighted_rrf


def row(text,p=-.4,status='ok'):
    return dict(transcript=text,status=status,segments=[dict(avg_logprob=p,start_ms=0,end_ms=100)])


def test_gate():
    assert not should_try(row('CNN!'),row('cnn'))
    assert should_try(row('sai'),row('đúng'))
    assert not should_try(row('CNN',-.1),row('RNN',-.2))
    assert not should_try(row('CNN'),row('',status='error'))
    assert should_try(row('',status='error'),row('CNN'))
    assert confidence({'segments':[]}) is None


def test_fusion():
    assert weighted_rrf([(['a','b','c'],1),(['x','b','c'],.5)],protect=2)[:2]==['a','b']
    r=weighted_rrf([(['a','a','b'],1),(['b','x'],.5)])
    assert len(r)==len(set(r))==3
    assert weighted_rrf([([],1),(['x'],.5)],protect=2)==['x']
