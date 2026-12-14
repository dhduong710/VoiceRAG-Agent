# Checklist nhận bàn giao TV3

Trạng thái khởi tạo 14/12/2026: **PENDING**, không phải chứng nhận của reviewer.
Ghi reviewer, ngày, code commit, paths và SHA evidence ở bản review riêng.

| Gate | Owner / điều kiện | Hiện trạng |
|---|---|---|
| Code/API | TV6 review sync retrieve, Passage/error mapping, config paths, startup readiness | Chưa review/merge |
| Data quyền dùng | Người nhận được cấp corpus/registry riêng; kiểm source SHA | Chưa xác nhận người nhận |
| Corpus/gold/split | TV4/TV6 freeze corpus, kiểm low-text/image/formula pages và gold IDs | Candidate, pending |
| Clean setup | Reviewer Python 3.11 + package versions, model revision, pip check | Tác giả pass; reviewer pending |
| Rebuild | Reviewer build index mới, so index ID/vector/mapping SHA | Tác giả tái tạo byte-identical; reviewer pending |
| Tests | Reviewer full suite; ghi rõ passed/failed/skipped và log | Tác giả pass; reviewer pending |
| Validation selection | B0/B1 và B2 thật cùng identity, error/meaning audit; chọn config trước test | Chưa có official inputs/repair |
| Pretest freeze | Code sạch, dataset/model/config/index/method và toàn bộ cases khóa; preflight pass | DRAFT/missing; test chưa chạy |
| Fixed test | B0/B1/B2 retrieval top10 + QA top5, condition/counts/metrics/p50/p95/failures | Chưa chạy official |
| Grounding/citations | TV4 kiểm câu trả lời/evidence/doc/trang PDF, ghi rubric và reviewer | Chưa review; index-location check không thay gate |
| Demo real | TV6 >=10 câu có follow-up/no-evidence/history/cancel; trace thật | Thiếu model/audio/B2 |
| PR/release | Draft PR, owner review, commit cuối, private artifact transfer/hash | Xem publication status trong evidence M8 |

B3/B4 optional đã NO-GO, không là điểm bắt buộc để ép chạy training. B0–B2 và
Document QA real vẫn bắt buộc cho nghiệm thu toàn nhóm. Không ghi dấu hoàn
thành các gate chưa có evidence; không điền synthetic scores vào bảng test real.

Trước merge, người tích hợp kiểm lại timeout model/pipeline, CPU/RAM/VRAM và
config khi ghép ASR/LLM/TTS. Không commit PDF, transcript, QA/test labels, index
mapping có text, DB/logs hoặc weights. Chỉ chuyển artifact riêng qua kênh được cấp
quyền; copy artifact không thay quyền sử dụng nguồn.
