# TV3 M6 — Handoff và replay B2, repair thật BLOCKED

Ngày thực hiện: 13/12/2026. Branch `feature/tv3-rag`, nền M5 `e997f9d`.
**Đã hoàn thiện phần TV3 và fallback offline của M6; chưa đạt gate B2 thật.**
TV4 sở hữu query repair/routing; TV6 sở hữu adapter. Các snapshot đã gửi vẫn
pending, nên không triển khai thay LLM hoặc lấy mock làm phương pháp thật.

## Dependency và kết luận hiện tại

[Ticket TV3-M6-DEP-01](tv3-m6-dependencies.md) ghi commit/hash, module thiếu,
contract và tiêu chí mở khóa. Cả ZIP TV4 `4b04759a...` và TV6 `b1fdfef...` đều
có `llm/query_repair.py` chỉ 62 byte docstring pending. Real Services không gắn
repair; mock `demo.prepare_query` không phải B2 thật.

Probe real trả **B2_BLOCKED**, không gọi model repair. Replay official thiếu
handoff/input cũng trả **B2_BLOCKED** và không tạo điểm B2. Chưa có validation
ASR/QA thật từ M5; chưa chọn hoặc công bố cải thiện của phương pháp repair.
**Giữ B1 mặc định**. B2 vẫn là baseline bắt buộc đang chờ, không bị xóa khỏi kế hoạch.

## Phần đã bàn giao

| Sản phẩm | Cách dùng / phạm vi |
|---|---|
| `export_repair_support.py` | Corpus-only term candidates và B1 validation error sidecar |
| `benchmark_repair.py` | Replay file output owner/fixture đã khóa; không sinh repair |
| `probe_b2_pipeline.py` | Actual TV6 Pipeline + TV4 responder với RAG thật; fixture scripted hoặc readiness real |
| `smoke_rag_m6.py` | Dựng M5 fixture, bank và repair scripted, chạy paired replay riêng |
| `repair_lock.example.json` | Template chưa duyệt, không dùng để giả release |
| `repair_rubric.md` | Đề xuất audit nghĩa để TV4/TV6 thống nhất |

Không sửa shared schema, `llm/query_repair.py`, Services real hay evaluator của
TV6. Không mở public Document QA hoặc merge sang TV6. Chỉ bổ sung tương thích
metadata `split_group` của owner vào validator M5, cùng test chống cross-split.

## Thuật ngữ và lỗi B1

Đã xuất 500 ứng viên từ 660 chunk lecture thật, index M3 vẫn candidate. Generator
chỉ đọc text/provenance trong index, dùng NFC/casefold, unigram/bigram trong
line/sentence, stopwords cố định và ngưỡng tần suất. Mỗi term có forms, count,
doc/chunk frequency và tối đa 5 nguồn chunk/doc/page/hash/quality flags. Count
theo chunk có overlap, không giả thành số lần xuất hiện độc lập trên toàn PDF.

`bank_manifest.json` luôn `requires_tv4_review`, `glossary_approved:false`.
Đây là ứng viên, không phải từ điển sửa ASR hoặc danh sách đã duyệt. Không dùng
QA/gold/ASR, lỗi test hoặc clean questions để chọn term.

Sidecar lỗi B1 là file **analysis-only riêng**: chỉ nhận M5 val/validation đúng
scope/index/hash, kiểm SHA predictions/error CSV; từ chối test hoặc file bị
đổi. Không đưa sidecar vào generator/inference. Lecture hiện chưa có B1 thật
để xuất; sidecar kiểm chứng đi cùng index fixture riêng, không trộn với bank
lecture. Các lỗi vẫn là candidates, không tự gán acoustic/semantic cause.

## Replay và metric đối chứng

M6 kiểm hash/cache M5 rồi **reuse B0/B1**, không chạy lại clean baseline theo
số audio. Mỗi B2 pair phải tương ứng đúng question/audio/condition/gold của B1,
kể cả missing-audio placeholder. Chỉ query mới được search top-10; corpus/index,
E5, ASR revision/decoder và RAG YAML/cutoff identity phải giữ nguyên.

Repair record khóa original transcript/hash, method ID, repaired query, reason,
status, decision, action/route và recorded latency. Clean question/gold không
được đưa vào repair/retrieval. B2 prediction và audit vẫn giữ transcript gốc.

- `keep`: query phải đúng nguyên transcript.
- `repair`: query phải đổi; action answer, route document.
- `clarify`: action/route clarify, không search; answerable metrics bằng 0 trong
  mẫu số chính, có clarify/coverage rate riêng.
- Missing/error repair cho ASR hợp lệ: giữ `missing_repair`/`repair_error`,
  không fallback B1. Input ASR thiếu/trắng/lỗi giữ trạng thái gốc.
- Retrieval error tách khỏi clarify/repair error. Backend chưa sẵn sàng trước
  query không bị ghi là search đã thực thi.

`paired_b1_b2.csv` dùng matched audio và question/condition macro như M5,
delta **B2−B1**, có counts tăng/giảm/tie cho từng metric. Không đổi nhãn per-audio
B1 thành B0 để dùng nhầm aggregator. `b0_b1_b2.csv` gồm B0 cache và bảng B1/B2;
prediction có đầy đủ cả 3 baseline. Timing B2 là search thật; replay file không
được báo là latency inference repair. Provider timing được giữ riêng.

## Audit nghĩa và khóa trước test

Mọi changed query vào `repair_audit.csv`: original/repaired, reason, decision,
status, hashes và reviewer fields. Khi chưa review, wrong-rate là **unknown**,
không phải 0. Semantic audit riêng chỉ nhận các nhãn trong
[rubric](../../evaluation/retrieval/repair_rubric.md), gắn hashes cả hai query;
giữ visible edited/reviewed/wrong/uncertain/pending và mẫu số known judgments.
Tăng Recall hoặc embedding similarity không thay cho kiểm ý định câu nói.

Repair lock bind exact M5 identity/predictions, repair file, method/config,
term bank, TV4/TV6 revisions và adapter SHA. Official cần review records của
adapter/term bank. Trước test còn cần validation replay hoàn tất cùng identity,
method-selection review và hash validation report. Template đang DRAFT, không
tự điền approval. B1 được giữ mặc định; tool không tự quyết metric loss hoặc
tỷ lệ sửa nghĩa “nghiêm trọng” khi nhóm chưa thống nhất rubric/ngưỡng.

Một mismatch phải được owner chốt: TV6 hiện normalize mọi non-clarify thành
Document/answer, nên prepare-stage `abstain` không được giữ. Validator TV3 từ
chối action này, không suy diễn shared Action có giá trị đó là đã hỗ trợ.

## Kiểm chứng đã chạy

**165 tests pass, 0 skipped**, 84,96 giây, gồm 46 unit M6, hai integration M6 và
test `split_group`. Fixture replay dùng E5/FAISS thật, B0/B1 scripted từ M5;
không có audio/ASR/repair inference thật:

- Reuse 4 B0 + 10 B1; giữ đủ 10 B2 pairs.
- 5 search B2, 1 clarify, 1 missing repair và 3 input-error pairs giữ nguyên.
- Hai changed query còn pending semantic review, wrong-rate null.
- Fixture không đủ chọn phương pháp; kết luận vẫn `retain_B1_default`.

Bảng **chỉ từ scripted fixture**, mỗi ô là Recall@5 / MRR@10:

| Tổng hợp | B0 cache | B1 cache | B2 replay | B2−B1 |
|---|---:|---:|---:|---:|
| Question macro | 1 / 1 | 0,5833 / 0,5833 | 0,5 / 0,5 | −0,0833 / −0,0833 |
| Audio-weighted | 1 / 1 | 0,625 / 0,625 | 0,5 / 0,5 | −0,125 / −0,125 |

Có 1 answerable pair suy giảm và 7 tie, không che kết quả âm của fixture.
Không suy ra chất lượng repair thật hoặc sai nghĩa từ các con số tổng hợp này.

Actual TV6/TV4 boundary có 3 trace: query mới tới retrieval; LLM prompt dùng
transcript ASR gốc kể cả fixture cố thay transcript; clarify không gọi retrieve/
backend; thiếu repair bị chặn mà counters không tăng. Repair/backend được
scripted rõ ràng, không lấy `demo.prepare_query` làm B2 thật. Probe real chỉ
khởi tạo factory lazy và báo BLOCKED, không model warm-up/inference.

## Lệnh chạy và artifact

```powershell
.\.venv\Scripts\python.exe scripts/export_repair_support.py
# Optional --validation-run phải cùng index/scope và là validation, không test.
.\.venv\Scripts\python.exe scripts/smoke_rag_m6.py
.\.venv\Scripts\python.exe scripts/probe_b2_pipeline.py --mode fixture
.\.venv\Scripts\python.exe scripts/probe_b2_pipeline.py --mode real
.\.venv\Scripts\python.exe scripts/benchmark_repair.py --scope official --base-run C:/path/m5-validation --config C:/path/rag.yaml --repairs C:/path/repairs.jsonl --repair-lock C:/path/repair-lock.json --bank-manifest C:/path/bank_manifest.json
```

Đây là replay outputs được cung cấp, không gọi TV4 để tạo outputs. Khi TV4/TV6
bàn giao thật, người tích hợp còn phải chạy B0/B1/B2 real runner theo kế hoạch
và review audit. Exit 2 biểu thị BLOCKED; `--out` luôn cần thư mục mới.
`--semantic-review` nhận file review đã gắn hash; `--validation-report` dùng cho
gate trước test. Không có official scores khi thiếu input/handoff.

Mọi evidence local, bank chứa từ lecture, traces, predictions và repair files
giữ ignored dưới `artifacts/runs/tv3-m6/`. `validation-final.json` ghi run, hash,
tests và commit. Git chỉ chứa công cụ, fixture, template/rubric và tài liệu.
Ticket phụ thuộc vẫn mở; **M6/B2 thật chưa được nghiệm thu**.
