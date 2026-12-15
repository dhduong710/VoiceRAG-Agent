"""P2.2: transcript-only candidate generation and conservative acceptance.
No references, QA labels, retrieval passages or validation error aliases in prompt.
"""
import json
import math
import re
import unicodedata

SYSTEM = '''Bạn sửa lỗi nhận dạng giọng nói tiếng Việt cho câu hỏi học tập về Deep Learning.
Chỉ sửa từ nghe nhầm rõ ràng, đặc biệt thuật ngữ kỹ thuật tiếng Anh. Giữ nguyên ý định, từ phủ định, con số, tên riêng và ngôn ngữ câu hỏi. Không dịch toàn bộ câu, không trả lời, không thêm kiến thức hay tự hoàn thành câu bị thiếu. Nếu không chắc chắn hoặc câu đã đúng, giữ nguyên. Danh sách thuật ngữ chỉ là gợi ý, không ép dùng.
Trả về đúng một JSON object có duy nhất trường "query" (chuỗi). Không markdown, không giải thích.'''


def messages(raw, glossary):
    return [{'role':'system','content':SYSTEM}, {'role':'user','content':json.dumps({'transcript':raw,'course_vocabulary':glossary},ensure_ascii=False)}]


def tokens(text):
    return re.findall(r'\w+', unicodedata.normalize('NFC',text).casefold())


def distance(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1):
            cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]


def parse_candidate(text, finish_reason, raw):
    if finish_reason != 'stop': return raw,'unfinished'
    try:
        v=json.loads(text)
    except (ValueError, TypeError): return raw,'invalid_json'
    if not isinstance(v,dict) or set(v)!={'query'} or not isinstance(v['query'],str): return raw,'invalid_schema'
    q=v['query'].strip()
    if not q or len(q)>max(160,2*len(raw)) or '\n' in q or '\r' in q or any(ord(c)<32 for c in q): return raw,'invalid_query'
    return q,'valid'


def guard(raw, candidate):
    a,b=tokens(raw),tokens(candidate)
    if a==b: return False,'unchanged'
    if not a or not b: return False,'empty'
    # Preserve numerical tokens including decimal punctuation and explicit negations.
    if re.findall(r'\d+(?:[.,]\d+)*',raw)!=re.findall(r'\d+(?:[.,]\d+)*',candidate): return False,'numbers_changed'
    neg={'không','chưa','chẳng','chả','not','never','no'}
    if [t for t in a if t in neg]!=[t for t in b if t in neg]: return False,'negation_changed'
    if distance(a,b)>max(2,math.floor(.4*len(a))): return False,'edit_budget'
    if len(b)>len(a)+2: return False,'expansion'
    return True,'accepted'
