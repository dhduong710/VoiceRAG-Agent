# TV3 M4: readiness và bộ kiểm tra tích hợp riêng với TV6

RAG đã chạy độc lập nhưng TV6 chưa có bước kiểm tra model/index sẵn sàng và
bằng chứng text/voice qua shared history. Thay đổi này bổ sung readiness TV3,
CLI kiểm tra 11 nhóm ca trên fixture rồi index lecture thật, audit citation trước
bộ lọc pipeline và kiểm tra kết quả retrieval về muộn sau timeout/cancel.

Harness dùng nguyên snapshot TV6, TV4 policy và SQLite; không sửa UI, ASR, LLM,
storage hoặc mở public Document QA. Service-test dùng RAG thật nhưng LLM/voice
dependencies giả lập, luôn báo `m4_complete:false`. Real mode chỉ chạy khi
đầu vào model/audio đủ và không fallback.

Kiểm chứng: 71 test pass, 39 test unit pass sau public readiness
forwarder; 22 trace chính và 4 trace bổ sung pass với dependency mocks. Ca real
đang blocked vì thiếu llama.cpp, ASR/Piper models và audio. Gate M4 end-to-end
còn mở; người dùng đã xác nhận bàn giao phần TV3 với giới hạn này.

Người tích hợp cần review dependencies/config/index path và phối hợp timeout
LLM 120 s so với pipeline 60 s, chuẩn bị model/audio, chạy lại `--mode real`, rồi
quyết định phát hành Document QA. Hướng dẫn và bằng chứng: [M4 handover](tv3-m4.md).
