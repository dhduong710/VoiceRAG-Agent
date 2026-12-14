# TV3 — RAG và neural retrieval

Kiểm tra đồng bộ cuối ngày 14/12/2026: xem [ma trận đối chiếu yêu cầu](tv3-final-audit.md).
Requirements TV3 và runtime profile TV6 đã đối chiếu; còn các gate dữ liệu/model/
review chính thức, nên không tuyên bố 100% nghiệm thu toàn nhóm.

## Tiến độ mới nhất: M8, bàn giao kỹ thuật; release real còn pending

Đã thêm pretest-freeze checker, snapshot/export báo cáo và citation provenance,
checklist reviewer và draft PR. Rebuild index 660 chunk byte-identical với M3;
không lấy tác giả rerun thay reviewer sạch. M8 toàn nhóm còn thiếu official test
B0–B2, QA/grounding và demo real. Xem [bàn giao M8](tv3-m8.md),
[checklist](tv3-reviewer-checklist.md) và [draft PR](tv3-pr-draft.md).

### M7: công cụ và ablation fixture hoàn thiện

Đã kiểm chứng 8 cấu hình k/cutoff trên cache fixture E5 thật, giữ đủ 112 records
và ghi cả kết quả âm. B3/B4 NO-GO vì thiếu điều kiện dữ liệu/review/budget train;
giữ k=5, chưa cutoff. Validation và lựa chọn cấu hình chính thức vẫn pending;
không dùng fixture hoặc test để chọn production. Xem [bàn giao M7](tv3-m7.md).

### M6: phần TV3 hoàn thiện; B2 thật BLOCKED

Đã chuẩn bị term/error support pack, paired B2 replay, semantic audit và actual
TV6 boundary tests. TV4 query repair và Services real trong snapshot vẫn chưa
bàn giao; giữ B1 mặc định, không gọi scripted fixture là B2 thật. Xem
[bàn giao M6](tv3-m6.md) và [ticket phụ thuộc](tv3-m6-dependencies.md).

### M5: công cụ sẵn sàng; chờ dữ liệu chính thức

Đã triển khai validator và benchmark retrieval-only B0/B1 với top10, metric
Recall@5/MRR@10, paired aggregation question/audio, coverage và error cases.
Theo xác nhận của người dùng, kiểm chứng bằng fixture có nhãn rõ; chưa có dữ
liệu QA/ASR/split khóa để nghiệm thu M5. Xem [bàn giao M5](tv3-m5.md).

### M4: phần TV3 sẵn sàng; chờ model thật

Đã thêm readiness, harness API/WebSocket/SQLite và 11 nhóm ca M4 trên fixture
và index lecture thật. Service-test pass, model LLM/ASR/TTS còn giả lập;
**chưa nghiệm thu M4 end-to-end**. Theo xác nhận của người dùng, bàn giao phần
TV3 và ghi rõ các ca chờ model/audio. Xem [bàn giao M4](tv3-m4.md) và
[PR draft local](tv3-m4-pr-draft.md).

### M3 đã hoàn thành

Đã triển khai E5/FAISS retrieval và API đồng bộ trên CPU cho toàn bộ 660 chunk
lecture ứng viên, có manifest/checksum, CLI build/probe và test ranh giới TV6.
Xem [bàn giao M3](tv3-m3.md) cho kết quả kiểm chứng, vấn đề Windows/RAM và lệnh
chạy lại. Người khác phụ trách merge TV6; chưa coi đây là voice end-to-end M4.

### Corpus M2

Đã triển khai ingest/chunking/validator và xử lý 11 lecture do người dùng cung cấp:
658 trang PDF, 660 chunk. Xem [bàn giao M2](tv3-m2.md) cho lệnh chạy, fingerprint,
audit 20 chunk và các gate còn mở. Corpus đang là ứng viên, chưa freeze/duyệt gold;
112 trang có cờ ít text thân bài cần phân loại thêm. Branch vẫn là `feature/tv3-rag`.

## M1: phạm vi và branch

Owner theo kế hoạch: Nguyễn Anh Đức (TV3). Ngày thực hiện: 13/12/2026.
Branch làm việc: `feature/tv3-rag`, tạo từ main
`fd231f9a9ad71c1b4308496833ddcd4f3e066578` theo xác nhận của người dùng.
Người phụ trách tích hợp sẽ gộp vào TV6 riêng. Không coi đối chiếu mã nguồn là
xác nhận/review của TV6.

M1 chuẩn bị môi trường, contract, fixture và log kiểm chứng. Ingest/chunking,
production index/retrieval và đánh giá corpus thật thuộc các milestone sau.
Tại thời điểm M1, `rag.service.retrieve` vẫn là skeleton; M3 đã thay bằng service thật.

Đã đối chiếu với snapshot TV6 `b1fdfef641b3109b96af7b196c82bd7104dad613`
và bốn snapshot Audio/ASR/LLM/TTS do người dùng cung cấp. Chi tiết nguồn,
khác biệt dependencies và điểm ghép nối nằm trong
[báo cáo tương thích](tv3-m1-compatibility.md).

## Contract giữ nguyên

```python
rag.service.retrieve(query: str, top_k: int) -> list[Passage]
# Passage(chunk_id: str, doc_id: str, page: int, text: str, score: float)
```

- TV3 nhận `PreparedQuery.query` từ TV4/TV6; không tự sửa transcript, routing hay
  query repair. LLM tiếp tục nhận transcript gốc.
- Chỉ trả chunk thực sự tìm thấy, ID duy nhất, score hữu hạn giảm dần. `page` là
  trang PDF vật lý, số nguyên bắt đầu từ 1; source/chunk metadata cần truy vết.
- Miss hợp lệ trả `[]`. Index/model thiếu, sai phiên bản hoặc hỏng phải báo lỗi
  hạ tầng. Đề xuất dùng `VoiceRAGError(ErrorCode.MODEL_UNAVAILABLE, ...)` với các
  mã có sẵn; không dùng exception `NO_EVIDENCE` cho miss bình thường vì TV6 sẽ
  biến exception thành stage failure.
- API đồng bộ; người tích hợp gọi ngoài event loop. M1 không thay shared schema
  hoặc service của thành viên khác, không bật Document QA công khai.

## Môi trường và cách chạy lại

Môi trường thực nghiệm là Windows x64, Python 3.11.15, CPU. Chưa chứng nhận
mọi phiên bản Python >=3.10 hoặc WSL. Dùng `.venv` riêng; không cài lên Python hệ
thống. [requirements-rag.txt](../../requirements-rag.txt) là đề xuất bổ sung riêng
cho TV3, không thay `requirements.txt`/`pyproject.toml` chung.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install torch==2.11.0+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-rag.txt
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
.\.venv\Scripts\python.exe scripts/check_scaffold.py
```

Khi kiểm tra TV1 cùng môi trường, cài cặp `torch==2.11.0+cpu` và
`torchaudio==2.11.0+cpu` từ index CPU trước, rồi dependencies Audio/ASR của TV6.
Không cài toàn bộ lock TTS vào môi trường chung: pin FastAPI/uvicorn/pytest của
lock đó khác TV6. `PyYAML==6.0.3` và NumPy 2.2.6 khớp ràng buộc TV6/ASR/Audio.
Giữ Hugging Face Hub 0.34.4 với Sentence Transformers 5.1.2 và Transformers
4.55.4; cấu hình deploy TV6 yêu cầu Hub <2. Không cần CUDA.

### Model và embedding fixture

Model: `intfloat/multilingual-e5-small`, revision cố định
`614241f622f53c4eeff9890bdc4f31cfecc418b3`. Theo
[model card](https://huggingface.co/intfloat/multilingual-e5-small), dùng prefix
`query: ` / `passage: ` kể cả tiếng Việt; kiểm tra độ dài trước giới hạn 512 token,
normalize L2, vector 384 chiều. Revision và cách tải được lưu trong
[model manifest](../../models/manifest.json).

```powershell
# Lần đầu: chỉ lệnh có cờ này mới được tải model công khai.
.\.venv\Scripts\python.exe scripts/smoke_rag_m1.py --download-model
# Lần sau: chỉ dùng model cache local, không tải ngầm.
.\.venv\Scripts\python.exe scripts/smoke_rag_m1.py
```

Cache nằm dưới `models/rag/hub/`, đã gitignore. Script tạo run directory mới dưới
`artifacts/runs/`; từ chối ghi đè `--out` đã tồn tại. `report.json` lưu model/file
hash, fixture hash, phiên bản, commit/dirty, load/encode/search time, thiết bị và
RSS lấy mẫu. Cache Windows không có symlink vẫn dùng được nhưng tốn thêm dung lượng.
Load lần đầu gồm download; phải dùng lượt offline mới để mô tả cached cold load.

## Fixture và kiểm thử

[Fixture M1](../../tests/fixtures/rag_m1/README.md) gồm 3 tài liệu tổng hợp tự soạn,
4 chunk, 3 câu có evidence và 1 câu không có evidence. Tách riêng bằng
`fixture_tv3_m1_v1` và prefix ID `m1_`, không đưa vào `data/corpus/`, index thật,
train hay đánh giá QA chính thức. Hash nguồn được tính trên pages JSON chuẩn hóa.

Test offline kiểm tra ID, source hash, trang/text và liên kết gold; loại fixture
trùng ID, nguồn sai, trang sai, chunk rỗng, gold không tồn tại và lẫn `corpus_v1`.
Probe thực chạy E5 trên CPU, FAISS IndexFlatIP, metadata sang `Passage`, vector
hữu hạn/L2 và roundtrip serialize trong RAM. Gold chỉ được ghi vào báo cáo sau
search, không đưa vào encoder hay ranking.

Câu không evidence vẫn có nearest neighbors. M1 không chọn ngưỡng cosine để giả
lập abstain; score không phải xác suất. Đây là kiểm tra môi trường với fixture nhỏ,
không phải Recall@5/MRR@10 trên lecture corpus.

## Bằng chứng và trạng thái nghiệm thu

Kết quả đo, full environment lock và giới hạn kiểm thử được ghi trong
[báo cáo kiểm chứng M1](tv3-m1-validation.md). Raw logs, báo cáo embedding và
snapshot TV6 dùng để kiểm thử nằm riêng trong `artifacts/runs/tv3-m1/` và
`runtime/tv3-m1/`, không commit.

M1 được bàn giao trong phạm vi branch TV3 theo chỉ đạo của người dùng. TV6 chưa
review/merge; phần xác nhận tích hợp trong gate gốc vẫn do người tích hợp thực hiện.
Đây là trạng thái bàn giao M1. Tiến độ M2 được cập nhật riêng phía trên;
M3 được cập nhật trong báo cáo riêng phía trên; M4–M8 chưa nghiệm thu.

## Phụ thuộc và việc bàn giao tiếp

- Đã nhận 11 lecture PDF và tạo registry/corpus ứng viên ở M2. Chưa nhận QA/gold,
  audio/ASR/split chính thức; TV4 vẫn cần review evidence và các ca nội dung ảnh.
- TV4 có QA draft riêng chưa phát hành, chưa chốt gold chunk IDs; chỉ tìm ứng viên
  theo trang không đủ để coi là gold. Không tự dùng draft/test labels cho inference.
- M2 triển khai ingest/chunking; M3 đã triển khai index/service tại
  `artifacts/indexes/corpus_v1-m3-v1/`, vẫn gắn trạng thái corpus ứng viên.
- M5 cần ASR gắn đúng `question_id`/`audio_id` và split; FLEURS không thay thế QA
  theo corpus. Runtime top_k=5 khác MRR@10; benchmark TV3 cần search top-10 riêng.
- M6 chờ query repair thật của TV4 và adapter của TV6; không dùng mock làm B2 thật.
- Người tích hợp review contract/error mapping, dependencies, index/config path,
  quyền dữ liệu và test lại sau khi gộp. Chưa có reviewer con người nghiệm thu.
