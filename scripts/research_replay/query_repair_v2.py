"""Validation-developed v2: context-gated technical aliases.
No QA IDs, gold labels, reference text, test transcripts or retrieval scores are
inputs to repair. The additional rules were authored from validation errors.
This is a development candidate; do not enable in the default app.
"""
import re
from dataclasses import dataclass
from voicerag.common.schemas import PreparedQuery
from voicerag.llm.query_repair import repair_detailed as v1, RepairResult
from voicerag.llm.router import normalize

METHOD_ID = "tv4_validation_alias_v2"

@dataclass(frozen=True)
class AliasGroup:
    id: str
    aliases: tuple[str, ...]
    target: str
    context: str

# Deliberately exclude ambiguous valid terms such as ANN, U-Net vs U-Net++,
# ordinary Vietnamese words (e.g. tăng), numbers and severely corrupted spans.
GROUPS = (
    AliasGroup("V201", ("địp lên link","điếp lên link","diếp nên linh","điếp lên linh","điếp lần đình"), "Deep Learning", r"học|đặc trưng|dữ liệu|lập trình|mô hình"),
    AliasGroup("V202", ("sig moi","sức moi","sích moi","sick moi","xích mai"), "sigmoid", r"giá trị|tanh|hàm|gradient"),
    AliasGroup("V203", ("bắt đình","bắt đỉnh","bắt định"), "padding", r"convolution|stride|kernel|output"),
    AliasGroup("V204", ("instant normalization",), "Instance Normalization", r"chuẩn hóa|chuẩn hòa|phạm vi|phạm v"),
    AliasGroup("V205", ("vanishing radiant","managing radiant","managing gradient"), "vanishing gradient", r"sigmoid|tanh|sích moi|xích mai|rnn|lstm"),
    AliasGroup("V206", ("bài ask correction","biaz correction","mayas correction","by ask correction","biax correction"), "bias correction", r"adam"),
    AliasGroup("V207", ("roboel","rommel","róm áo","robo","rockout"), "Dropout", r"forward pass|overfitting|regularization"),
    AliasGroup("V208", ("old fitting","all fitting"), "Overfitting", r"dropout|test|regularization"),
    AliasGroup("V209", ("baby u","bay bay u"), "TPU", r"phần cứng|phần tính|gpu|cpu"),
    AliasGroup("V210", ("dynamic wrap","static wrap"), "", r"phép tính|computational|tái sử dụng"),
    AliasGroup("V211", ("lo s tê mờ","lo s tê mở","là stm","là sd mở"), "LSTM", r"gradient|suppression|suspression|rnn|trạng thái"),
    AliasGroup("V212", ("by directional","by direction no","by direction.no"), "Bidirectional", r"các hướng|hướng nào|rnn|chuỗi"),
    AliasGroup("V213", ("nờ mà tê","nơi mà tê"), "NMT", r"ngôn ngữ|quân ngữ|dịch|mô hình"),
    AliasGroup("V214", ("đau sampling",), "downsampling", r"mạng|segmentation|simulation|sementation"),
    AliasGroup("V215", ("sementation",), "segmentation", r"sampling|mạng|pixel|ảnh"),
    AliasGroup("V216", ("name entity recognition","names entity recognition","nêm entity recognition","nên entity recognition"), "Named Entity Recognition", r"nhận|nlp|thực thể|recognition"),
    AliasGroup("V217", ("relax extraction","relate extraction","relation is section","relation x-section"), "Relation extraction", r"tìm|thông tin|nlp|thực thể"),
    AliasGroup("V218", ("auto encode","auto en có đợi","auto enquadder"), "Autoencoder", r"học|đặc trưng|biểu diễn|latent"),
    AliasGroup("V219", ("sampling layout","xăm linh đây à","xăm linh gây và","xamplingao"), "sampling layer", r"vae|v.a.e|đồ thị"),
    AliasGroup("V220", ("reparameterization check","parameterization check","parameter realization check"), "reparameterization trick", r"vae|variational|latent"),
)
def pattern(alias):
    return re.compile(r"(?<!\w)" + r"\s+".join(re.escape(t) for t in alias.split()) + r"(?!\w)", re.I)
PATTERNS = [(g, pattern(a)) for g in GROUPS for a in g.aliases]
EXCLUDE = re.compile(r"\b(?:dịch sang|phiên dịch|phát âm|đánh vần|chính tả|tên riêng|tên người|tin tức|kênh truyền hình|resident evil|bỏ học|subscribe|video tiếp theo)\b")

def repair_detailed(transcript, history, confidence_proxy=None):
    if not isinstance(transcript,str) or not transcript.strip():
        return v1(transcript,history,confidence_proxy)
    norm=normalize(transcript)
    if EXCLUDE.search(norm):
        return RepairResult(PreparedQuery(transcript,transcript,"document"),"keep","v2_excluded")
    matches=[]
    for g,p in PATTERNS:
        for m in p.finditer(transcript):
            other=normalize(transcript[:m.start()]+" "+transcript[m.end():])
            if not re.search(r"(?<!\w)(?:"+g.context+r")(?!\w)",other):continue
            target=g.target or ("Dynamic graph" if m.group().casefold().startswith("dynamic") else "Static graph")
            matches.append((m.start(),m.end(),g.id,target))
    matches.sort()
    if not matches:
        return v1(transcript,history,confidence_proxy)
    if len(matches)>2 or any(a[1]>b[0] for a,b in zip(matches,matches[1:])):
        return RepairResult(PreparedQuery(transcript,transcript,"document"),"keep","v2_conflicting_spans")
    text=transcript
    for start,end,rid,target in reversed(matches):
        text=text[:start]+target+text[end:]
    return RepairResult(PreparedQuery(transcript,text,"document"),"repair","v2_context_alias",tuple(m[2] for m in matches))
