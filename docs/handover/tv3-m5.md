# TV3 M5 — Công cụ B0/B1, chờ dữ liệu chính thức

Ngày thực hiện: 13/12/2026. Nền M4 `63b65f0`, branch `feature/tv3-rag`.
Người dùng xác nhận chưa có bộ dữ liệu M5 và yêu cầu hoàn thiện công cụ, kiểm
chứng bằng fixture có nhãn rõ. **Phần công cụ TV3 đã triển khai; chưa nghiệm thu
M5 trên validation chính thức.** Không có kết quả ASR thực hoặc accuracy lecture
chính thức trong bàn giao này.

## Phạm vi và sản phẩm

- `scripts/validate_retrieval_data.py`: validate joins, gold/index, split và lock.
- `scripts/benchmark_retrieval.py evaluate`: benchmark retrieval-only B0/B1.
  Cách gọi probe M3 cũ vẫn giữ nguyên. Không sửa evaluator, `validate_data.py`
  hay `run_experiment.py` của TV6; không cần LLM/TTS hoặc ASR inference để chấm
  **transcript đã được TV2 xuất**.
- `scripts/smoke_rag_m5.py`: dựng index E5/FAISS tổng hợp riêng rồi chạy fixture
  trong process mới. Không tải model hoặc tạo transcript giả mang nhãn ASR thật.
- Output: `predictions.jsonl`, `retrieval_eval.csv`, `summary.csv`,
  `error_cases.csv`, `join_coverage.json`, `manifest.json`, `report.json`.
  Mỗi output mới được giữ riêng; không ghi đè run/index cũ.

## Đầu vào và đối chiếu owner

TV6 snapshot: `b1fdfef641b3109b96af7b196c82bd7104dad613`. Các ZIP và workspace
không có bốn file M5 hoặc QA draft riêng của TV4. Corpus lecture M3 vẫn
`candidate_not_frozen`; `corpus_scope:official` không có nghĩa đã freeze.

| File | Trường chính và quy tắc TV3 |
|---|---|
| `qa/questions.jsonl` | ID duy nhất; question_text, category, split, source_version; bool answerable; gold duy nhất và tồn tại trong index; reference khi answerable |
| `splits/split_map.csv` | Tập question ID bằng QA; label khớp chính xác; không alias `val`/`validation` |
| `speech/audio_manifest.csv` | audio_id duy nhất, question_id, condition; split nếu có phải khớp QA; source_audio_id cùng question và lineage không cycle |
| `asr/asr_outputs.jsonl` | Exact model_id, checkpoint_version, decoding_parameters, status, transcript; metadata nếu có phải khớp manifest |

ASR TV2 xuất `model_id=config.model`, thường là `small`, hoặc chính path model
local. Beam1/3/5 đều có thể cùng ID này; validator khóa cả revision và decoder.
Không tự gộp run. `NO_SPEECH`, `BAD_AUDIO`, thiếu output và transcript trắng
được phân biệt; không thay bằng clean question. ASR model khác được đếm là
ignored, không nhập lẫn vào B1. Condition giữ nguyên literal, không tự đổi
`noisy-light` thành `gaussian_20db` hoặc suy diễn condition/SNR.

Questions không có audio vẫn có B0 và một observation B1 `missing_audio` với
`audio_id:null`; không phát minh ID. Questions thiếu ASR giữ nguyên audio ID và
status `missing_asr`. Self-root lineage được hỗ trợ để tương thích export TV2;
chuỗi nối sang question khác hoặc cycle dài bị từ chối. Group/topic_family đã
khai báo không được cắt qua split.

## Lock và chống leakage

Lock riêng tại `data/retrieval/evaluation_lock.json` nối chính xác corpus hash,
index ID, bốn input SHA-256, hash YAML RAG, search_k=10/cutoff/validation ID,
revision/decoder ASR và số câu mỗi split. Xem
[mẫu chưa duyệt](../../evaluation/retrieval/evaluation_lock.example.json).
Mẫu này cố ý **không hợp lệ để nghiệm thu**; không tự đổi flag để giả phê duyệt.

Official cần record review ngoài công cụ: corpus frozen, gold approved, splits
locked và đúng các hash đã duyệt. Index có thể giữ nhãn candidate lịch sử lúc
build; lock review sau đó phải ràng buộc đúng cùng bytes/identity. Validator chỉ
kiểm attestation/hash được cung cấp, không tự xác minh thẩm quyền reviewer hoặc
semantic gold. Không sửa nhãn corpus/index hiện tại để vượt gate.

Mặc định chạy `validation`; `test` yêu cầu `--validation-report` của một lượt
validation hoàn thành trên cùng input/index/ASR/config/cutoff identity. Đổi cutoff
hoặc config sau validation phải chạy validation mới. Không có tuning, repair,
history, QA generation hoặc training trong runner. Inference chỉ nhận query và
k=10; gold được chấm sau retrieval.

## Định nghĩa phép đo

- B0 chạy **một lần/question** bằng question_text gốc. B1 chạy một lần/audio
  bằng transcript nguyên bản; không sinh B0 lặp theo các bản noise.
- Mỗi query lấy top-10 một lần. Recall@5 = số gold trong 5 đầu / tổng gold;
  MRR@10 = nghịch đảo rank gold đầu trong 10 đầu, không hit bằng 0. Có thêm
  Hit@5 và binary NDCG@5. App vẫn top_k=5, evaluator QA TV6 không bị đổi tên metric.
- Chỉ answerable vào Recall/MRR. Mọi lỗi/thiếu ASR của answerable đóng góp 0 vào
  metric chính; không loại ca bất lợi. Unanswerable giữ metric null và báo riêng
  theo category/expected_action. Nonempty retrieval không phải bằng chứng semantic
  support, hallucination hay LLM abstention đúng.
- `aggregation=audio`: B1 theo từng recording, B0 cache được cân lại trên đúng
  recording support. `aggregation=question`: trung bình B1 trong mỗi question/
  condition, rồi cân các question bằng nhau. Mỗi delta `B0−B1` dùng cùng cohort;
  B1 tốt hơn B0 có thể cho delta âm. `condition_scope` phân biệt ALL tổng hợp với
  condition literal tên ALL.
- Lỗi ranker (trùng/unknown ID, sai metadata, NaN/order) là `retrieval_error`,
  không giả thành miss. Nếu model warm-up hỏng sau khi index/data đã hợp lệ,
  giữ error observation cho mọi query liên quan và không retry model từng hàng.
- Cold index verification và model warm-up ghi riêng. RSS bắt đầu sau bước
  index, lấy mẫu 50 ms một process; không phải đỉnh OS/VRAM/toàn pipeline.
  Warm timing chỉ tính các execution thật; không nhân latency B0 theo audio.
  Blank/skipped/error không tái sử dụng `last_timings` của query trước.

## Fixture đã kiểm chứng

[Scenario](../../tests/fixtures/rag_m5/scenario.json) có 12 chunk JSON tự soạn,
4 question validation, 10 audio metadata **không có recording**, 9 transcript/status
scripted. ID `synthetic_asr_fixture_v1`, checkpoint nói rõ authored edits, không
phải model ASR. Có 3 ca cố ý: blank `ok`, `NO_SPEECH`, missing output.

B0 có 4 observation/search; B1 có 10 observation và 7 search; cả 3 ca lỗi vẫn trong bảng.
Các câu hỏi unsupported có neighbors với cutoff null. Đây chỉ kiểm tính toán và
coverage của công cụ; không mô tả robustness ASR thực. Fixture nằm ở index/corpus
riêng, không nhập vào 660 chunk lecture hay official QA/gold.

Bảng dưới **chỉ là fixture có lỗi tạo cố ý**, mỗi ô là Recall@5 / MRR@10:

| Tổng hợp, answerable support | B0 | B1 | B0−B1 |
|---|---:|---:|---:|
| Question macro, 3 câu | 1 / 1 | 0,5833 / 0,5833 | 0,4167 / 0,4167 |
| Audio-weighted, 8 metadata rows | 1 / 1 | 0,625 / 0,625 | 0,375 / 0,375 |

Chênh lệch hai cách tổng hợp là chủ ý để kiểm trọng số khi số audio không đều,
không phải số đo thiệt hại do ASR thực.

`error_cases.csv` xuất **toàn bộ** ca lỗi/chẩn đoán; yêu cầu review tối thiểu
min(20, số ca). Các cột text-difference chỉ so query với clean question, **không
phải WER** hoặc kết luận acoustic deletion/substitution. Automatic candidate
tags cần review nội dung/thuật ngữ/tên riêng, noise, chunk boundary và gold.
Fixture có 6 ca để rà: 3 nonempty unsupported và 3 case dữ liệu/trạng thái bị tạo cố ý.
Review fixture riêng không thay cho 20 case ASR thực khi dữ liệu được bàn giao.
Đã rà cả 6 ca trong `fixture_error_review.json` riêng, gắn hash CSV/scenario;
report tự động vẫn giữ review pending để không biến AI fixture review thành
phê duyệt lỗi/gold chính thức.

## Chạy lại

Dùng CPU environment/pins M3. Không cần các model còn thiếu của M4 cho benchmark
retrieval-only nếu đã có recorded ASR outputs.

```powershell
.\.venv\Scripts\python.exe scripts/smoke_rag_m5.py
.\.venv\Scripts\python.exe scripts/validate_retrieval_data.py --data-dir data --split validation --asr-model MODEL_ID
.\.venv\Scripts\python.exe scripts/benchmark_retrieval.py evaluate --data-dir data --split validation --asr-model MODEL_ID
# Chỉ sau validation cùng lock/config:
.\.venv\Scripts\python.exe scripts/benchmark_retrieval.py evaluate --data-dir data --split test --asr-model MODEL_ID --validation-report C:/path/validation/report.json
.\.venv\Scripts\python.exe -c "import os; os.environ['USE_TORCH']='0'; import pytest; raise SystemExit(pytest.main(['-q','-p','no:cacheprovider','--tb=short']))"
```

Thay MODEL_ID bằng exact export ID, không đoán tên mới. Dùng `--scope fixture`
chỉ với synthetic lock/index được chuẩn bị. `--out` phải là thư mục mới.
Exit 2 = blocked/missing/release chưa đủ; exit 1 = validation/technical error hoặc
official evaluation có error observations; fixture hoàn thành trả 0 với các lỗi
cố ý đã ghi rõ. Công cụ không tự đánh dấu milestone hoàn tất: metric/coverage
không thay thế review release và phân tích lỗi.

## Trạng thái bàn giao

**116 test pass, 0 skipped**, 60,91 giây, gồm fixture E5 thật và 45 test mới M5.
Các ca unit có gold ở rank6/10/11, nhiều gold, weighting không đều, delta âm,
missing/duplicate/sai decoder, NaN/metadata, cutoff/config đổi sau validation,
timing trắng không reuse và model readiness thất bại vẫn giữ đủ observation.
Log: `tests-verified-final.log`, `tests-verified-exit.json` trong evidence.
`pip check` và scaffold check pass. Mô hình thực chạy trong subprocess; parent
tokenizer-only theo cách tiết kiệm RAM đã ghi ở M3/M4.

Toàn bộ kết quả local tại `artifacts/runs/tv3-m5/validation-final.json`, gồm run,
test, hash và commit. Log, gold, transcripts, index và report chi tiết giữ ignored;
Git chỉ có code, fixture tổng hợp, template chưa duyệt và tài liệu.

M5 thực tế còn chờ QA/gold đã duyệt, frozen release lock, split/audio và recorded
ASR đúng model/revision/config. Kế hoạch 200 câu (100/40/60) và audio/noise chỉ là mục
tiêu nhóm hiện chưa có dữ liệu để nghiệm thu. FLEURS không thay corpus QA này.
Chưa có Recall@5/MRR@10 hoặc delta B0–B1 chính thức trên lecture.
