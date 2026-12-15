"""Train-only synthetic text noise and a frozen-E5 residual query adapter."""
import random
import unicodedata
import torch
from torch import nn
from torch.nn import functional as F

SEEDS=(42,43,44)
EPOCHS=12
BATCH=16
LR=0.001
TEMPERATURE=0.05
ANCHOR=1.0

def strip_accents(s):
    return ''.join(c for c in unicodedata.normalize('NFD',s) if unicodedata.category(c)!='Mn').replace('đ','d').replace('Đ','D')

def variants(text, rng):
    """Three generic proxies, NOT recorded ASR: accent loss, character edits, token deletion/join."""
    words=text.split()
    def choose():
        eligible=[i for i,w in enumerate(words) if len(w)>=3 and any(c.isalpha() for c in w)]
        return rng.choice(eligible) if eligible else 0
    w=words.copy()
    for i in rng.sample(range(len(w)),max(1,len(w)//3)):
        w[i]=strip_accents(w[i])
    accent=' '.join(w)
    w=words.copy();i=choose();s=w[i]
    if len(s)>=3:
        j=rng.randrange(1,len(s)-1)
        w[i]=s[:j]+s[j+1:] if rng.random()<.5 else s[:j]+s[j+1]+s[j]+s[j+2:]
    typo=' '.join(w)
    w=words.copy()
    if len(w)>3:
        i=rng.randrange(1,len(w)-1)
        if rng.random()<.5: w.pop(i)
        else: w[i:i+2]=[w[i]+w[i+1]]
    drop=' '.join(w)
    return [accent,typo,drop]

class QueryAdapter(nn.Module):
    def __init__(self, dimension=384, bottleneck=32):
        super().__init__()
        self.down=nn.Linear(dimension,bottleneck)
        self.up=nn.Linear(bottleneck,dimension)
        nn.init.zeros_(self.up.weight);nn.init.zeros_(self.up.bias)
    def forward(self,x):
        return F.normalize(x+0.2*self.up(F.gelu(self.down(x))),dim=-1)

def objective(model,x,passages,positive):
    y=model(x)
    logits=(y @ passages.T)/TEMPERATURE
    logp=F.log_softmax(logits,dim=1)
    # Equal contribution of each annotated positive; other passages are weak negatives.
    loss=-(logp*positive).sum(dim=1)/positive.sum(dim=1)
    anchor=(1-(y*x).sum(dim=1)).mean()
    return loss.mean()+ANCHOR*anchor

def fit(x,passages,positive,seed):
    torch.manual_seed(seed)
    g=torch.Generator().manual_seed(seed)
    m=QueryAdapter(x.shape[1])
    opt=torch.optim.AdamW(m.parameters(),lr=LR,weight_decay=0.01)
    history=[]
    for epoch in range(EPOCHS):
        total=0.
        for ix in torch.randperm(len(x),generator=g).split(BATCH):
            opt.zero_grad()
            loss=objective(m,x[ix],passages,positive[ix])
            if not torch.isfinite(loss): raise ValueError('Non-finite training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
            total+=float(loss.detach())*len(ix)
        history.append(total/len(x))
    return m.eval(),history
