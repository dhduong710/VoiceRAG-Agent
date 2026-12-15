# Hợp đồng tích hợp TTS

TV5 chịu trách nhiệm text-to-WAV; TV4 chịu nội dung câu trả lời; TV6 chịu
orchestration, UI, phục vụ file, timeout và logging toàn pipeline.

## Input TV4 cần cung cấp

- `answer_text`: câu trả lời có dấu câu, UTF-8, tối đa 5.000 ký tự.
- Ưu tiên citations ở trường riêng để UI hiển thị, không ghép URL/JSON vào câu đọc.
- 10–20 ví dụ answer có số, thuật ngữ, follow-up và câu không đủ bằng chứng.
- Glossary các thuật ngữ/viết tắt thường xuất hiện, phối hợp TV3.

Trong khi chờ LLM, TV5 dùng `data/tts/reference_scripts.csv` để làm độc lập.

## Gọi bằng Python trong backend chung

```python
from pathlib import Path
from voicerag.tts.service import create_default_service
from voicerag.tts.errors import TTSError

# Tạo một instance lúc backend khởi động; dùng lại cho các lượt.
tts = create_default_service(
    model_dir=Path("models/tts"), output_dir=Path("runtime/tts")
)
try:
    result = tts.synthesize(
        "Tỷ lệ dropout là 20%.", request_id="session1-turn1"
    )
    wav_path = result.audio_path
except TTSError as exc:
    # UI vẫn giữ text; TV6 đưa thông báo lỗi phù hợp.
    error_code, message = exc.code, exc.message
```

`audio_path` dành cho Python/backend cùng máy. Trình duyệt cần URL được phục vụ
bởi backend, không thể sử dụng trực tiếp đường dẫn `C:\...` của server.

## Gọi bằng HTTP

Khởi động `python -m voicerag.tts serve` tại repo. API docs: `/docs`.

`POST /tts/synthesize`, JSON minh họa:

```json
{
  "answer_text": "Tỷ lệ dropout là 20% [1].",
  "request_id": "session1-turn1",
  "voice_id": "vi_VN-vais1000-medium",
  "length_scale": 1.0,
  "normalize": true
}
```

`voice_id`, `request_id`, `length_scale`, `normalize` là tùy chọn. `request_id`
gồm chữ/số/gạch dưới/gạch ngang, dài 1–80; không dùng làm tên file.
Server tự tạo `audio_id` ngẫu nhiên riêng cho từng kết quả.

Kết quả thành công có `status`, `request_id`, `audio_id`, `audio_url`,
`voice_id`, engine/voice version, `normalized_text`, `segments_count`,
`sample_rate_hz`, `audio_duration_ms`, `processing_ms`, `normalization_ms`,
`synthesis_ms`, `rtf`, `length_scale`, `normalization_enabled`.

`GET /tts/audio/{audio_id}` trả WAV (`audio/wav`). URL tương đối cùng API origin.
HTTP response không trả đường dẫn backend. WAV giữ sample rate của voice (22.050 Hz,
mono PCM16 ở voice mẫu), không mặc định đổi sang chuẩn 16 kHz của ASR.

`GET /health` trả model availability/loaded/version/load time mà không tự nạp model.
`status=ok` nghĩa service sống; xem thêm `model_available` để biết đã tải voice chưa.

## Lỗi

| HTTP | Ví dụ mã lỗi | TV6 xử lý |
|---|---|---|
| 400 | EMPTY_TEXT, INVALID_INPUT, TEXT_TOO_LONG, VOICE_NOT_FOUND | Hiển thị lỗi input; giữ text |
| 422 | INVALID_REQUEST | Kiểm tra schema JSON/kiểu dữ liệu |
| 503 | MODEL_NOT_FOUND, ENGINE_UNAVAILABLE | Báo TTS chưa sẵn sàng; kiểm tra cài đặt |
| 500 | SYNTHESIS_FAILED | Giữ text, ghi mã lỗi và cho thử lại |
| 404 | AUDIO_NOT_FOUND | Audio đã mất/dọn; tạo lại nếu cần |

Lỗi chuẩn: `{"status":"error","error_code":"...","message":"..."}`.
Không gọi lặp vô hạn khi TTS lỗi.

## Các điểm TV6 cần chốt

1. Dùng Python service trong backend chung hay HTTP service riêng.
2. Quy tắc `request_id`/session và nơi lưu WAV.
3. Timeout theo máy demo; timeout của HTTP client không tự hủy công việc CPU đang chạy.
4. Khi phát câu mới, UI dừng câu cũ và chỉ dùng audio đúng request mới nhất.
5. Stop = pause + đưa playback về đầu; Replay dùng lại audio hiện có.
6. Dọn WAV sau khi không còn cần replay; CLI cleanup chỉ dọn UUID WAV đủ tuổi, không đệ quy.
7. Đo riêng LLM, TTS, tải audio và playback; không cộng thời lượng phát thành synthesis latency.
8. Nếu UI khác origin, nối qua backend/router chung hoặc cấu hình origin rõ ràng ở tầng tích hợp.

TV1/TV5/TV6 thống nhất audio format khi tích hợp. TV5 không cần nhận microphone
audio hoặc transcript ASR để bắt đầu tạo tiếng nói.
