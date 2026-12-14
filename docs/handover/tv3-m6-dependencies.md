# TV3-M6-DEP-01 — B2 thật đang BLOCKED

Trạng thái: **BLOCKED, chưa gửi ticket ra hệ thống ngoài**. Ngày 13/12/2026.
TV3 đã chuẩn bị support pack, paired replay và boundary tests; không triển khai
query repair thay owner. Không lấy `demo.prepare_query` làm B2 thật.

## Bằng chứng từ các bản đã gửi

| Nguồn | Revision archive |
|---|---|
| TV4 | `4b04759a0d2049924b74ed75891008f17a8bbd42` |
| TV6 | `b1fdfef641b3109b96af7b196c82bd7104dad613` |

Trong cả hai ZIP, `src/voicerag/llm/query_repair.py` chỉ có docstring pending,
62 byte, SHA-256 `8b799789a1321debc74d5516cb6e913192f69dd2ef5b625e3dcef13f69129451`.
TV6 Services chỉ gắn repair cho mock; pilot/real không gắn. Đây là trạng thái
các snapshot đã nhận, không khẳng định tình trạng mọi branch ở ngoài máy.

## Đầu vào bàn giao để mở khóa

TV4:

- Function repair thật và commit/model/config revision; transcript/history/
  confidence là input. Không nhận clean question, answer/gold hoặc test labels.
- Policy keep/repair/clarify và reason; trường hợp không chắc hoặc có thể đổi
  nghĩa phải theo policy đã duyệt. Duyệt term bank từ corpus cùng extraction
  rules/hash; không tự coi ứng viên tần suất là thuật ngữ chuẩn.
- Rubric sửa sai nghĩa; audit ý định câu nói, thực thể, phủ định, số liệu và quan
  hệ. Xác định ngưỡng suy giảm metric/sai nghĩa trước test, không tối ưu theo test.

TV6:

- Gắn function thật vào `Services.repair_query` của real mode và xác nhận
  signature `(transcript, history, confidence_proxy) -> PreparedQuery`.
- Chứng minh retrieval nhận query mới, LLM nhận transcript gốc, clarify không
  retrieve, thiếu repair không fallback và lỗi/timeout/cancel có trace rõ.
- Chốt action: code hiện chỉ giữ clarify/answer, mọi action khác bị ép về
  Document/answer. **Prepare-stage abstain chưa được hỗ trợ đúng nghĩa** dù
  shared Action/handover có nhắc abstain. TV3 validator hiện từ chối action này;
  owner cần review nếu muốn bổ sung, không suy diễn nó đã hoạt động.
- Chốt timeout/device và adapter source SHA-256; public Document QA vẫn chưa mở.

TV2 + TV4 + TV6:

- Bộ M5 QA/gold/split/audio/recorded ASR đã khóa, cùng frozen corpus/index.
  Hiện vẫn thiếu bốn file và reviewed release lock; không thay bằng FLEURS.

## Tiêu chí đóng ticket

B2 thật chạy trên validation với toàn bộ matched B1 pairs và audit; clarify/
missing/error vẫn ở mẫu số. Báo Recall@5/MRR@10 và delta B2−B1, coverage, sửa sai
nghĩa có mẫu số review rõ, số case tăng/giảm/tie. Nếu không đạt gate đã thống
nhất, báo kết quả âm và giữ B1. Sau quyết định được review mới khóa cấu hình
test. Fixture/replay không tự đóng ticket hoặc thay nghiệm thu thật.
