# TV3 M8 — Bàn giao kỹ thuật; chưa nghiệm thu release real

Ngày: 14/12/2026. Owner TV3: Nguyễn Anh Đức. Branch `feature/tv3-rag`, nền M7
`6754903`. Commit bàn giao cuối và SHA các file được pin trong evidence local
`artifacts/runs/tv3-m8/validation-final.json`; dùng `git rev-parse HEAD` để đối chiếu.

**Phần công cụ/bàn giao TV3 đã chuẩn bị; M8 toàn nhóm chưa đạt.** Chưa có test
QA/ASR/splits được duyệt, lựa chọn validation chính thức, repair thật của TV4/
adapter TV6, model LLM/ASR/TTS và demo audio. Không mở test để chọn threshold,
không công bố số fixture là số real, không tạo release tag hay tự ghi reviewer.
Public Document QA và các module owner giữ nguyên.

## Những gì được bàn giao

- E5/FAISS retrieval đồng bộ, corpus/index checksums, build/reload và readiness.
- M5 B0/B1 evaluator, M6 paired repair replay/audit, M7 k/cutoff ablations.
- `check_rag_test_freeze.py`: preflight khóa trước test; không chạy test.
- `prepare_rag_handover.py`: snapshot index/model/environment và export reports
  từ run đã có; không gọi inference, thay cấu hình hoặc duyệt release.
- [Draft PR](tv3-pr-draft.md), [checklist người nhận](tv3-reviewer-checklist.md),
  lịch sử và chi tiết M1–M7 từ [handover chính](tv3.md).

## Môi trường, model và dữ liệu riêng

Đã chạy Windows x64/Python 3.11.15, Torch/torchaudio 2.11.0+cpu, ST 5.1.2,
Transformers 4.55.4, safetensors 0.8.0, FAISS CPU 1.16.1, NumPy 2.2.6.
Dependencies TV3 nằm trong `requirements-rag.txt`; không thay lock TTS hoặc
dependencies chung của owner. Full package snapshot nằm trong gói handover
private `environment-packages.txt`, không phải lock đa nền tảng đã chứng nhận.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install torch==2.11.0+cpu torchaudio==2.11.0+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-rag.txt
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m pip check
# Chỉ lần đầu và có mạng: tải model công khai đã pin.
.\.venv\Scripts\python.exe scripts/smoke_rag_m1.py --download-model
```

Model `intfloat/multilingual-e5-small`, revision
`614241f622f53c4eeff9890bdc4f31cfecc418b3`; snapshot có 9 file được kiểm SHA,
vector 384 chiều/L2, `query: ` và `passage: `, giới hạn 512 token. Cache local
`models/rag/hub/`; các lệnh khác không tải ngầm. CPU 4 threads, batch 16.

Người nhận lấy 11 lecture PDF được cấp quyền, registry và corpus bundle qua
kênh riêng của nhóm. Không lấy PDF, transcript, test labels, model weights hoặc
index chứa text từ Git. Không giả định quyền phát hành tài liệu từ quyền dùng
local của người gửi. Cách dựng lại corpus/tokenizer/audit: [M2](tv3-m2.md).
Corpus vẫn candidate: 658 trang/660 chunk, 112 trang ít body text cần review.

Fingerprint corpus:
`c6f1a207af795948bd95db57acfe7817191f8b7b7d0d9cf72cf5a0f644f5c475`.
Index ID:
`295285d7092957c2a6c47fd20e78d11728938141cce5a6b2ccf12a865da2ece2`.
Chunk 350 token/overlap 60, không OCR; không tái dùng gold IDs nếu đổi chunking.

## Standalone, API và kiểm thử

```powershell
# Output index phải là thư mục MỚI; cập nhật index_dir trong YAML riêng nếu dùng nó.
.\.venv\Scripts\python.exe scripts/build_index.py --config configs/rag.yaml --out artifacts/indexes/reviewer-new
.\.venv\Scripts\python.exe scripts/check_rag_ready.py
.\.venv\Scripts\python.exe scripts/benchmark_retrieval.py --check-reload
.\.venv\Scripts\python.exe -c "import os; os.environ['USE_TORCH']='0'; import pytest; raise SystemExit(pytest.main(['-q','-p','no:cacheprovider','--tb=short']))"
.\.venv\Scripts\python.exe scripts/check_scaffold.py
```

Parent test chỉ nạp tokenizer để giảm RAM; các child model đặt `USE_TORCH=1`
và dùng E5 thật. Thiếu đầu vào local có thể skip optional integration tests;
người nhận phải ghi skips và không coi đó là bằng chứng real đã chạy. Bộ test
pass trên máy tác giả không thay xác nhận của người review môi trường sạch.

```python
from voicerag.rag.service import retrieve, check_ready
check_ready()  # Nạp/kiểm model và index theo config local.
passages = retrieve("Dropout hoạt động như thế nào?", 5)  # Development probe.
# list[Passage(chunk_id, doc_id, page, text, score)], không phải câu trả lời QA.
```

API đồng bộ; TV6 gọi ngoài event loop. `page` là trang PDF vật lý bắt đầu từ 1.
Query trắng/k<=0 trả `[]` mà không nạp model; miss hợp lệ trả `[]`. Model/index
thiếu/hỏng/sai phiên bản báo `VoiceRAGError` / `MODEL_UNAVAILABLE`, không biến
lỗi hạ tầng thành no-evidence. Không có cutoff hiệu chỉnh: nearest neighbors
không chứng minh câu hỏi có evidence. Config đường dẫn tính từ repo root;
chọn YAML bằng `VOICERAG_RAG_CONFIG` trước lần gọi đầu tiên.

TV3 nhận `PreparedQuery.query`; LLM vẫn dùng transcript gốc, TV4/TV6 sở hữu
repair/routing/history/cancel. M6 giữ B1 mặc định, không triển khai repair thay
owner. Snapshot tương thích và ticket: [M1](tv3-m1-compatibility.md), [M6](tv3-m6-dependencies.md).

## Thứ tự khóa và test chính thức — chưa chạy

1. TV4/TV6 duyệt/freeze corpus, gold, splits; bàn giao đúng bốn input M5 và ASR
   model/revision/decoder. Chạy validation B0/B1 và B2 thật, audit lỗi/ý nghĩa.
2. Reviewer chọn config/method từ validation, khóa code commit sạch, corpus/
   index/model/config, SHA input và danh sách test cases **trước khi chạy test**.
   Template `evaluation/retrieval/test_freeze.example.json` là DRAFT, không là
   approval. Copy ra data riêng và điền bằng evidence đã duyệt, không tự gán GO.
3. `test_cases.jsonl` chỉ có `baseline`, `question_id`, `audio_id`, `condition`;
   gồm B0 một lần/câu và toàn bộ cặp B1/B2, kể cả placeholder missing-audio.
   Checker kiểm checksum rồi đối chiếu split/audio IDs, không parse QA gold
   hoặc transcript. Nó yêu cầu đúng M5/M6 validation identity, method, reviewer
   record và handoff B2 thật. M6 replay đơn lẻ không chứng minh live B2.
4. Chạy preflight bên dưới; chỉ tiếp tục khi pass và checkout vẫn sạch/không
   thay artifact đã khóa. Checker không tự gọi runner hoặc cấp release approval.
5. TV3 chạy retrieval-only top-10; TV6 chạy real B0/B1/B2 và QA top-5 theo cùng
   freeze. Không chỉnh threshold/prompt/checkpoint từ test; thay đổi cần protocol
   mới và không gọi lượt đã xem là test chưa mở. B3/B4 đã NO-GO ở M7.

```powershell
.\.venv\Scripts\python.exe scripts/check_rag_test_freeze.py --freeze C:/private/test_freeze.json --cases C:/private/test_cases.jsonl --data-dir C:/private/data --validation-report C:/private/m5-validation/report.json --repair-validation-report C:/private/m6-validation/report.json
.\.venv\Scripts\python.exe scripts/validate_retrieval_data.py --scope official --split test --asr-model MODEL_ID --data-dir C:/private/data --validation-report C:/private/m5-validation/report.json
.\.venv\Scripts\python.exe scripts/benchmark_retrieval.py evaluate --scope official --split test --asr-model MODEL_ID --data-dir C:/private/data --validation-report C:/private/m5-validation/report.json
```

Các path trên là ví dụ, không phải đầu vào đã được cung cấp. Thêm `--config`
trỏ YAML đã khóa nếu khác mặc định. B2 retrieval replay dùng `benchmark_repair.py`
với repair lock/method-selection/validation report theo [M6](tv3-m6.md); báo rõ
recorded replay, không gọi là repair inference latency hay full real pipeline.

`scripts/validate_data.py` và `scripts/run_experiment.py` trên branch TV3 hiện
vẫn là scaffold TV6. Người tích hợp dùng runner đã review trong checkout TV6
để chạy các lệnh trong kế hoạch gốc, không thay nội dung owner bằng tool TV3.

## Reports, citations và demo review

```powershell
.\.venv\Scripts\python.exe scripts/prepare_rag_handover.py --scope official --base-run C:/private/m5-test --repair-run C:/private/m6-test --config C:/private/rag.yaml
# Thiếu source: tạo snapshot inventory và M8_BLOCKED (exit 2), không tạo scores.
.\.venv\Scripts\python.exe scripts/prepare_rag_handover.py
```

Exporter kiểm SHA nguồn, exact index/config/scope/split, paired support, metric
tính lại từ ranking và B0/B1 cache trong B2. Giữ nguyên mọi missing/error/clarify;
không gọi inference mới. Official exports cũng luôn `NOT_RELEASED`,
`m8_complete:false`: export thành công không thay review/E2E.

| File TV3 | Nội dung / mapping với TV6 |
|---|---|
| `retrieval_eval.csv` | Per-observation B0/B1 và B2 nếu có; Recall@5/MRR@10, timing nguồn |
| `metrics.csv` | Paired summaries; cột comparison phân biệt B0−B1 và B2−B1 |
| `run_manifest.json` | Provenance export; khác `manifest.json` của experiment TV6 |
| `citation_audit.csv` | Doc/physical-page/source SHA khớp index; top5 prefix được gắn cờ |
| `index_manifest.json` | Corpus/index/embedding identity, không copy vector hoặc mapping text |
| `handover_report.json` | Counts, source timing p50/p95, scope, blockers, semantic audit pending |

Không ghi đè/đổi tên các `scores.csv`, `summary.csv`, `predictions.jsonl` hay QA
scores của TV6. Prefix top-5 retrieval không thay QA tích hợp; citation check
khớp index không chứng minh đoạn PDF đã nhìn đúng hoặc câu trả lời grounded.
TV4 còn phải chấm semantic grounding/source-page; TV6 lưu >=10 câu demo real
có follow-up/no-evidence/history/cancel, failure/clarify và no-evidence thực tế.

## Kiểm chứng và phần chờ nghiệm thu

Tái tạo đủ 660 chunk trong index mới: `index.faiss`, `mapping.jsonl` giống từng
byte và index ID giống M3. Đây là tác giả chạy lại trong môi trường hiện có;
**reviewer độc lập từ môi trường sạch vẫn pending**. Hash/log nằm ở
`artifacts/runs/tv3-m8/reproducibility-final.json` và build report kèm theo.

Exporter đã kiểm fixture M5/M6 bằng E5 thật: 4 B0 + 10 B1 + 10 B2 scripted,
24 records; 160 vị trí citation khớp index, không query mới, không ASR/repair/
LLM inference thật. Metric, counts và p50/p95 vẫn gắn nguồn/scope validation
fixture. Không có official fixed-test Recall@5/MRR@10 hoặc QA/E2E latency.

**255 tests pass, 0 skipped**, 119,11 giây; trong đó 39 test mới kiểm export và
pretest freeze. `pip check` và scaffold pass. Không mở test chính thức.

Full tests, snapshot/export runs, freeze BLOCKED, publication status và commit
cuối ghi trong `artifacts/runs/tv3-m8/validation-final.json`. Checklist còn mở:
official pretest freeze/test B0–B2; TV4 grounding/citation review; TV6 real demo;
reviewer rerun; PR review và release approval. Không tuyên bố realtime hoặc
cải thiện chất lượng từ fixture. Người phụ trách tích hợp quyết định merge.
