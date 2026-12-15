# TV3 — Đối chiếu yêu cầu và đồng bộ cuối

Ngày 14/12/2026. Phạm vi: code TV3 trên `feature/tv3-rag`, tài liệu cấu trúc/
bàn giao DOCX, slide tổng quan PPTX, kế hoạch TV3 M1–M8 PDF, interfaces, các
requirements local và năm ZIP owner ban đầu. Đây là audit của tác giả/agent,
không thay phê duyệt của TV4/TV6 hoặc reviewer độc lập.

**Không thể xác nhận 100% mọi điều kiện nghiệm thu ban đầu đã đạt.** Code và
công cụ TV3 đã được kiểm chứng trong phạm vi dưới đây; dữ liệu QA/ASR/split được
duyệt, live B2, real QA/voice demo và review vẫn chưa được bàn giao. Không biến
fixture hoặc test pass thành official metrics. Yêu cầu optional fine-tune được
xử lý bằng NO-GO có lý do, không phải một baseline bắt buộc bị bỏ.

## Nguồn và đồng bộ owner

Các nguồn người dùng cung cấp được đọc để đối chiếu yêu cầu, không được coi là
lệnh độc lập vượt phạm vi TV3. Theo chỉ đạo người dùng, TV3 làm branch riêng;
người khác phụ trách tích hợp TV6. Không merge các branch owner vào TV3.

`git ls-remote --heads origin` ngày audit xác nhận các head vẫn trùng ZIP:

| Branch | Commit |
|---|---|
| `main` | `fd231f9a9ad71c1b4308496833ddcd4f3e066578` |
| `feature/asr` | `10c521316a148406e1857afa3009171b671f39c5` |
| `feature/tv1-audio` | `221f25942357ad7b7e32fa516739653506a9224c` |
| `feature/tv4-llm` | `4b04759a0d2049924b74ed75891008f17a8bbd42` |
| `feature/tv5-tts` | `3cebd12807bc2696b14ce050b9c19040280d9ea7` |
| `feature/tv6-integration` | `b1fdfef641b3109b96af7b196c82bd7104dad613` |

Diff với main xác nhận không sửa common schema, Audio/ASR/LLM/TTS, agent/API/UI/
storage, app/space config, runner TV6, workflow CI, requirements.txt hoặc
pyproject.toml. Thay README chỉ cập nhật trạng thái/lệnh TV3 đã được triển khai.
RAG public API và Passage không đổi; không bật public Document QA.

## Ma trận yêu cầu

| Yêu cầu gốc | Kết quả kiểm tra | Phần còn chờ |
|---|---|---|
| Cấu trúc package/public service, không sửa owner | Đạt trong diff/code/tests; package `voicerag.rag`, shared Passage | TV6 review/merge |
| Query TV4 → retrieval; transcript gốc → LLM | Boundary tests actual TV6/TV4 với RAG thật và dependency scripted pass | Repair/model thật của owner |
| Source registry/hash, raw private, page PDF 1-based | 11 tài liệu/658 trang/660 chunk, provenance và validators | Duyệt corpus/gold; 112 low-body pages còn review |
| Chunk token thật, 350/60, không truncation âm thầm | Tokenizer pinned, page-bounded, source coverage/hash tests | Kiểm ngữ nghĩa hình/công thức/gold của reviewer |
| E5 prefixes/L2/384, model revision, CPU | Model checksums, real embedding tests, manifest và CPU config | Deployment profile TV6 sau ghép |
| FAISS IndexFlatIP, metadata/checksum/load một lần | Unit corrupt/reload/tie/concurrency tests; rebuild 660 rows byte-identical | Reviewer độc lập tái tạo ở môi trường sạch |
| Synchronous retrieve; rỗng/k<=0; lỗi khác miss | Contract/error/empty/invalid-k tests pass; lazy thread-safe service | Owner review error mapping; threshold chưa hiệu chỉnh |
| M4 follow-up, General/Clarify, history/cancel/citation | Actual transport/SQLite/pipeline harness pass; RAG thật, ASR/LLM/TTS scripted | Real text/voice end-to-end chưa đạt |
| M5 clean/ASR pairs, top10, Recall@5/MRR@10, errors/condition/latency | Strict lock/joins, paired question/audio summaries, giữ missing/error, fixture thật E5 | 200 QA 100/40/60 và audio/ASR/lock chính thức chưa có |
| Phân tích ASR lỗi, không đưa gold vào inference | Error candidates/audit xuất riêng; retrieval chỉ nhận query/k; không tự gán WER/cause | Review ít nhất 20 lỗi thật (hoặc tất cả nếu ít hơn) |
| M6 paired B2, transcript gốc, clarify denominator, wrong-meaning audit | Replay/audit/adapter tests pass; missing/error không fallback thành B1 | Live query repair/adapter + validation + semantic reviewer |
| M7 ablation một yếu tố, log âm, fine-tune optional | 8 variant fixture, lưu kết quả âm; B3/B4 NO-GO, giữ k5/no cutoff | Chọn config cuối từ validation chính thức, không test |
| M8 khóa code/data/model/config/cases trước test | Freeze checker kiểm review/hash/IDs, không parse gold/transcript; thiếu approval trả BLOCKED | Pretest freeze được duyệt và fixed-test B0–B2 |
| M8 reports/citation/manifest/handover | Export kiểm metrics/hash/pairing; citation source/page khớp index; đủ 6 mục handover | Grounding PDF/QA real và >=10 demo TV6 có reviewer |
| Không commit PDF/audio/transcript/weights/data hạn chế | Tracked-path/type/size inventory; artifacts/data/model ignored, fixture được gắn nhãn | Người nhận được cấp nguồn riêng đúng quyền |
| PR/release/reviewer, không tuyên bố realtime | Có draft PR local/checklist; publication ghi riêng bằng evidence | Chỉ push branch theo chấp thuận hiện tại; không merge; PR/review do bước tiếp theo |

Không dùng tỷ lệ phần trăm gộp các dòng trên vì mỗi gate khác nhau và nhiều gate
cần dữ liệu hoặc xác nhận của người khác. Cờ scope `official` trong manifest
index chỉ mô tả nguồn lecture, không tự freeze corpus/gold.

## Đối chiếu các requirements

Môi trường TV3 hiện thỏa **16/16 khai báo áp dụng** trong bốn file local:
`requirements.txt` (1), `requirements-rag.txt` (10),
`requirements-rag-dev.txt` (1), `requirements-rag-integration.txt` (4).
`torch==2.11.0` chấp nhận bản CPU `2.11.0+cpu` theo quy tắc version specifier.
`pip check` pass; đây là pin/profile được thử trên Windows x64/Python 3.11.15.

Không thể cài đồng thời nguyên trạng mọi lock độc lập của các ZIP vào một env:

| Profile ban đầu | Khác biệt quan trọng | Cách xử lý |
|---|---|---|
| TV6 runtime và Audio/ASR tích hợp | FastAPI 0.121.3, uvicorn 0.38.0, PyYAML 6.0.3; NumPy >=1.26,<3 | Giữ profile TV6; TV3 NumPy 2.2.6 phù hợp |
| TV1 ZIP độc lập | PyYAML 6.0.2 khác pin TV6 6.0.3 | Không ghi đè pin TV6, yêu cầu owner hòa giải khi ghép |
| TTS lock độc lập | FastAPI 0.165.0, uvicorn 0.54.0, pytest 9.2.0, NumPy 2.5.5 | Không áp nguyên lock này lên RAG/TV6; chốt extra/env riêng với owner |
| FLEURS export | Python >=3.12, datasets 5.2.0, NumPy 2.5.5, soundfile 0.14.0 | Tool export ASR riêng, không phải dependency retrieval/runtime TV3 |
| Ruff/dev tools của ZIP TV6/TV5 | Ruff 0.17.6 chưa cài trong env TV3 | Chưa chứng nhận lint profile owner; không nhầm với yêu cầu runtime TV3 |

Vì vậy **khớp requirements TV3 không có nghĩa khớp tất cả lock owner đồng thời**.
Không sửa lock owner hoặc tự nâng/hạ dependency để che xung đột. Full inventory
với installed version/conflict/missing nằm local ở
`artifacts/runs/tv3-final-audit/dependencies.json`.

## Hai lỗi audit phát hiện và đã sửa

Chạy source sạch chỉ với `requirements.txt` ban đầu từng có 2 failed:

1. TV6 optional integration test đọc YAML trước khi kiểm snapshot có tồn tại.
   Đã kiểm snapshot trước, rồi mới đọc config/dependencies khi chạy probe thật.
2. M4 real preflight crash khi thiếu PyYAML. Đã chuyển thành blocker rõ ràng
   `missing_dependency:PyYAML` + `asr_config_unavailable`, không fake fallback.
   Có regression test cố tình thiếu YAML.

Kiểm tra lại setup gốc: **198 passed, 11 skipped**, không failed. Skips là các
module/test cần RAG dependencies, model, index hoặc snapshot không có trong
scaffold env, không phải full-RAG nghiệm thu. Dependency/model env đầy đủ được
kiểm riêng; Linux/Python 3.10 GitHub Actions không được suy ra từ Windows 3.11.
README đã sửa dòng cũ còn gọi `build_index.py` là unimplemented.

Môi trường RAG đầy đủ: **256 passed, 0 skipped**, 98,07 giây. `pip check` và
scaffold pass. Không chạy lại index/ablation khi source retrieval không thay đổi;
bằng chứng byte-identical 660 chunk ở M8 vẫn áp dụng.

Evidence/log/full-suite count, final commit và remote push SHA được pin ở
`artifacts/runs/tv3-final-audit/validation-final.json`. Không merge main/TV6,
không force push, không tự tạo release tag. PR online không được tạo trong bước
chỉ push branch này; [draft nội dung](tv3-pr-draft.md) sẵn cho người tích hợp.
