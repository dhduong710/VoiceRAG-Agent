"""Research-only character n-gram + dense rank fusion. No labels or query rewrites."""
from collections import Counter
import math
import re
import unicodedata


def fold(text):
    text=unicodedata.normalize('NFKD',text.casefold()).replace('đ','d')
    return ' '.join(re.findall(r'\w+', ''.join(c for c in text if not unicodedata.combining(c))))


def grams(text):
    text=fold(text)
    return Counter(text[i:i+n] for n in (3,4) for i in range(len(text)-n+1) if text[i:i+n].strip())


class CharIndex:
    def __init__(self, chunks):
        self.docs={}
        df=Counter()
        for c in chunks:
            cid=c['chunk_id']
            if not cid or cid in self.docs: raise ValueError('Duplicate/empty chunk ID')
            g=grams(c['text']);self.docs[cid]=g;df.update(g.keys())
        self.idf={g:math.log((1+len(self.docs))/(1+n))+1 for g,n in df.items()}
        self.norms={cid:math.sqrt(sum((v*self.idf[g])**2 for g,v in counts.items())) for cid,counts in self.docs.items()}

    def rank(self, query, k=20):
        q={g:v*self.idf[g] for g,v in grams(query).items() if g in self.idf}
        qnorm=math.sqrt(sum(v*v for v in q.values()))
        if not qnorm or k<=0:return []
        results=[]
        for cid,counts in self.docs.items():
            dot=sum(v*counts[g]*self.idf[g] for g,v in q.items() if g in counts)
            if dot and self.norms[cid]:results.append((cid,dot/(qnorm*self.norms[cid])))
        return [cid for cid,_ in sorted(results,key=lambda x:(-x[1],x[0]))[:k]]


def fuse(dense, lexical, k=5, constant=60):
    if k<=0 or constant<=0:raise ValueError('Positive fusion parameters required')
    score=Counter()
    for ranking in (dense,lexical):
        for rank,cid in enumerate(dict.fromkeys(ranking),1):score[cid]+=1/(constant+rank)
    return sorted(score,key=lambda cid:(-score[cid],cid))[:k]
