---
title: VoiceRAG Agent
emoji: 🎙️
colorFrom: indigo
colorTo: pink
sdk: docker
app_port: 7860
pinned: false
short_description: Trợ giảng giọng nói tiếng Việt cho môn Deep Learning
---

# VoiceRAG-Agent (bản demo)

Trợ giảng bằng giọng nói tiếng Việt, đồ án IT3320E. Bản này chạy trên CPU miễn phí:
Whisper small nhận dạng giọng nói, Qwen3-1.7B trả lời, Piper đọc câu trả lời.

Hỏi đáp chung đã dùng được. Hỏi đáp theo tài liệu môn học (RAG) và bộ phát hiện
giọng nói (VAD) đang được hoàn thiện; câu hỏi về tài liệu sẽ nhận thông báo này.

Mã nguồn: https://github.com/dhduong710/VoiceRAG-Agent (nhánh `feature/tv6-integration`).
