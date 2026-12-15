# TV3 M7 — Ablation đã kiểm chứng bằng fixture; B3/B4 NO-GO

Ngày thực hiện: 13–14/12/2026. Branch `feature/tv3-rag`, nền M6 `37cbf57`.
Đã hoàn thiện công cụ và ablation fixture cho phần TV3. **Chưa nghiệm thu M7
trên validation chính thức hoặc chọn cấu hình production**; `m7_complete:false`.
Không mở M8/test để chọn tham số. Việc gộp TV6 vẫn do người tích hợp thực hiện.

## Sản phẩm và phạm vi

| Sản phẩm | Chức năng |
|---|---|
| `evaluation/retrieval/ablation_plan.json` | Grid khai báo trước, một yếu tố mỗi lượt |
| `scripts/run_retrieval_ablation.py` | Kiểm cache validation, chạy ablation và xuất evidence |
| `scripts/smoke_rag_m7.py` | Dựng cache fixture bằng E5/FAISS thật rồi phân tích riêng |
| `rag/ablation.py` | Identity/checksum gates, protocol, inventory go/no-go |
| `rag/ablation_metrics.py` | Metric tại k, paired aggregation và coverage/error rates |

Mỗi run tạo `ablation_config.json`, `ablation.csv`,
`ablation_predictions.jsonl`, `go_no_go.json`, `report.json` và `manifest.json`.
Config ghi từng variant; manifest ghi commit/môi trường, index/model identity,
hash source report/predictions, YAML/grid và đường dẫn inventory dữ liệu.
Go/no-go có đường dẫn và hash các file bằng chứng nếu được cung cấp.
Output không ghi đè run cũ. Lecture/ASR/predictions và báo cáo local giữ ignored.

## Protocol và tính tương thích

Grid có **8 variant**: reference `k=5, min_score=null`; thay k thành 1/3/10;
hoặc giữ k=5 và thử cutoff 0,75/0,8/0,85/0,9. Thay một yếu tố mỗi lần, dùng
cùng corpus/index, E5 revision, ASR identity, gold và tập observation.
Grid được chụp trước khi smoke dựng source cache, không sửa theo kết quả.

Runner tái dùng **cache dense top-10 đầy đủ, chưa lọc** của M5. Nó kiểm SHA,
scope/index/config, cardinality, metadata doc/page, gold membership và thứ tự
score/chunk-ID. Không nhận cache thiếu top-10, đã cutoff, stale ranking ở ca
lỗi, hay gold của index khác. Depth thực là `min(10, index_count)`.
Official còn cần lock schema/identity/input hashes/ASR selection khớp, corpus
frozen, gold approved và splits locked với review record. Cờ origin scope
`official` của index ứng viên không thay cho duyệt corpus/gold.

Chỉ nhận `val`/`validation`; từ chối test trước khi đọc predictions hoặc dựng
runtime. Official thiếu nguồn trả `M7_BLOCKED`, exit 2 và không tạo điểm giả.
Index-only readiness không warm encoder; ablation không gọi query mới.

Cutoff là điều kiện `score >= min_score`, sau đó lấy tối đa k passage. Vì cùng
exact dense ranking, prefix/filter từ cache đủ để đo chất lượng retrieval cho
grid này. **Không đo latency retrieval riêng cho từng k/cutoff**; cache processing
time và warm latency tham chiếu M5 được ghi riêng. Không suy ra context budget,
latency LLM hoặc chất lượng câu trả lời từ số passage.

CSV dùng `Recall@k`, `MRR@k`, `Hit@k`, `NDCG@k`; không gọi MRR của prefix ngắn
là MRR@10. B0 một lần/câu, B1 theo audio; question macro và audio-weighted dùng
đúng paired support M5, giữ condition scopes và missing-audio placeholder.
Ca lỗi answerable vẫn bằng 0 trong mẫu số, unanswerable retrieval metrics null.
`nonempty/empty` chỉ tính lượt retrieval thành công, tách lỗi riêng;
`unanswerable_nonempty_rate` là chỉ báo trả passage, không phải semantic wrong-rate.

Không đổi chunking trong lượt này. Muốn so 250/350/500 token phải tạo index
version riêng và duyệt mapping evidence/span tương đương; không tái dùng gold
chunk IDs của cấu hình 350 token cho index mới. BM25/hybrid là tùy chọn và chưa
triển khai; không có RRF/reranker hoặc latency bổ sung để báo cáo.

## Kết quả fixture và phân tích lỗi

Fixture có 12 chunk tổng hợp, 4 câu validation, 10 audio metadata và 9 ASR records
scripted, **không có audio/ASR inference thật**. Source chạy E5 revision
`614241f622f53c4eeff9890bdc4f31cfecc418b3` + FAISS thật trên CPU. Giữ 4 B0 +
10 B1 = 14 observations; 8 variant sinh 112 records, gồm đủ missing-ASR,
transcript trắng và NO_SPEECH. Lúc phân tích có 0 query calls mới, cache nguồn
và YAML mặc định không đổi.

Kết quả dưới đây chỉ là fixture. Mỗi ô là Recall@k / MRR@k, question macro:

| Variant | B0 | B1 | Unanswerable nonempty B0/B1 |
|---|---:|---:|---:|
| k=5, không cutoff | 1 / 1 | 0,5833 / 0,5833 | 1 / 1 |
| k=1, k=3 hoặc k=10, không cutoff | 1 / 1 | 0,5833 / 0,5833 | 1 / 1 |
| k=5, cutoff 0,75 | 1 / 1 | 0,5833 / 0,5833 | 1 / 1 |
| k=5, cutoff 0,8 hoặc 0,85 | 1 / 1 | 0,5833 / 0,5833 | 0 / 0 |
| k=5, cutoff 0,9 | 1 / 1 | 0,4167 / 0,4167 | 0 / 0 |

Các query fixture thành công có gold ở rank 1 nên thay k không làm đổi metric;
đây không phải bằng chứng k=1 đủ cho lecture thật. Cutoff 0,9 loại evidence của
`S-q1-noisy-a` (score khoảng 0,8805) và `S-q1-noisy-b` (khoảng 0,8956), làm B1
giảm 0,1667 question-macro. Các lỗi ASR không được cutoff khắc phục, vẫn giữ
trong mẫu số. Cutoff 0,8/0,85 chỉ làm trống kết quả của câu không evidence trong
fixture; chưa phải ngưỡng abstain đã được chọn cho production.

Kết luận: **giữ k=5, min_score=null** của `configs/rag.yaml`, không tự chọn
fixture winner. Chờ validation chính thức và đánh giá context/tài nguyên trước
khi khóa cấu hình cuối. Không phát hành threshold validation ID giả.

## Quyết định B3/B4

**NO-GO; không huấn luyện, không tạo checkpoint hoặc train pairs giả.**
Chưa có B0/B1 validation chính thức đã review ổn định, QA/gold train được duyệt,
train pairs với negative đã kiểm nghĩa, hay ngân sách thời gian/VRAM huấn luyện
đã đo. File hiện diện chỉ là inventory; ngay cả đủ file tool cũng yêu cầu review,
không tự cấp GO. `training.py` không thay đổi và không được chứng nhận triển khai.

B2 có owner TV4/TV6 xử lý theo [ticket M6](tv3-m6-dependencies.md); trạng thái
B2 pending tự nó không phải lý do cấm fine-tuning. Máy có RTX 4050 Laptop khoảng
6 GiB VRAM, nhưng môi trường hiện dùng Torch CPU và chưa đo budget training;
không kết luận không có GPU. Không cài CUDA hoặc đổi snapshot E5 để thử train.

Nếu mở lại B3/B4, cần review train-only pairs có `pair_id`, `question_id`,
`query`, `positive_chunk_id`, `negative_chunk_ids`, `split=train`; positive từ
gold train, hard negative từ retrieval train và audit không phải evidence đúng
khác. Không dùng validation/test queries để huấn luyện. Cần ghi seed, hyperparams,
loss/logs/checkpoint revision, rebuild index toàn corpus và đánh giá validation
cùng B1/B2. TV6 còn phải review runner B3/B4; tool M7 này không làm bước đó.

## Chạy lại và các gate còn mở

```powershell
.\.venv\Scripts\python.exe scripts/smoke_rag_m7.py
# Source M5 phải validation, khóa unfiltered top10 và đúng YAML/index.
.\.venv\Scripts\python.exe scripts/run_retrieval_ablation.py --scope official --base-run C:/path/m5-validation --config C:/path/rag.yaml
# Thiếu source sẽ ghi M7_BLOCKED, exit 2.
.\.venv\Scripts\python.exe scripts/run_retrieval_ablation.py --scope official
```

`--plan` nhận grid cố định; `--data-root` chỉ trỏ inventory go/no-go, không đọc
pairs để train. Khi thiếu model local, smoke không tự tải. Full suite trên máy
Windows RAM hạn chế chạy parent tokenizer-only và giữ model inference trong
child process như M6:

```powershell
.\.venv\Scripts\python.exe -c "import os; os.environ['USE_TORCH']='0'; import pytest; raise SystemExit(pytest.main(['-q','-p','no:cacheprovider','--tb=short']))"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts/check_scaffold.py
```

**216 tests pass, 0 skipped**, 101,53 giây; `pip check` và scaffold pass.
Run cuối: `artifacts/runs/tv3-m7/fixture-smoke-20261213T144424493269Z/`.
Official readiness tại `official-20261213T144447362728Z/` trả BLOCKED, exit 2.

Bằng chứng cuối nằm ở `artifacts/runs/tv3-m7/validation-final.json`: số test,
run paths, hashes, default/source immutability và quyết định NO-GO. Full suite
bao gồm negative gates và fixture E5 thật; kết quả chính thức vẫn pending.
M4 còn thiếu model/audio thật, M5 còn thiếu QA/splits/ASR đã khóa, M6 còn thiếu
repair thật và audit owner. Không suy ra các gate đó đã đóng từ việc test pass.
