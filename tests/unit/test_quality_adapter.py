import sys
from pathlib import Path
import random
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/quality_upgrade'))
from adapter_core import QueryAdapter, variants, fit

def test_variants_deterministic():
    q='Tại sao mô hình neural network cần gradient descent?'
    assert variants(q,random.Random(9))==variants(q,random.Random(9))
    assert all(t.strip() for t in variants(q,random.Random(9)))

def test_identity_and_training():
    torch.set_num_threads(1)
    x=torch.eye(8)
    model=QueryAdapter(8)
    assert torch.allclose(model(x),x)
    m,h=fit(x,x,torch.eye(8),42)
    assert len(h)==12
    assert torch.isfinite(m(x)).all()
    assert torch.allclose(m(x).norm(dim=1),torch.ones(8),atol=1e-6)
