# Kết quả kiểm tra module TTS

Ngày kiểm tra: 21/11/2026. Đây là kiểm tra module TV5 trên máy local,
chưa phải kết quả end-to-end của cả hệ thống VoiceRAG-Agent.

Các lệnh bên dưới được chạy trên bản độc lập trước khi chuyển vào khung nhóm
(gói `tts`, kết quả trong `results/tts/`). Trong repo nhóm, dùng `python -m voicerag.tts`.

## Môi trường và tính tái lập

- Windows 11 x64, Python 3.12.9, CPU Intel Family 6 Model 186.
- Piper 1.8.0, ONNX Runtime 1.32.0, chạy CPU.
- Voice `vi_VN-vais1000-medium`, revision `v1.0.0`, WAV 22.050 Hz mono PCM16.
- Model/config được tải từ nguồn chính thức và khớp hai SHA-256 trong `VOICE_SOURCES.md`.
- Dependency cụ thể nằm trong `requirements-tts.lock.txt`.
- Bộ câu CSV SHA-256: `0ce7a0ad18273250b5a6590a96a81c315b540d78ab4c7e90adb51c1da8236921`.

## Kiểm thử code

Chạy từ repo thật sau khi cài editable:

```text
python -m pytest -q
92 passed, 53 subtests passed

python -m ruff check src tests
All checks passed!

python -m pip check
No broken requirements found.
```

Có một deprecation warning của dependency Starlette TestClient về httpx;
không phải test failure. Kiểm thử thông thường dùng WAV fixture tổng hợp/blank
cho boundary tests, không gọi đó là audio tiếng Việt hoặc dùng để đánh giá nghe.

Các trường hợp đã kiểm tra gồm bảo toàn dấu/ngày/version/mã số/công thức,
chuẩn hóa phần trăm/citation có quy ước, chia đoạn không mất từ, input sai kiểu,
Unicode/control không hợp lệ, WAV bị truncate, lỗi engine, cleanup có giới hạn,
request đồng thời không ghi đè, HTTP/schema/error mapping và lấy WAV theo ID.

## Benchmark giọng thật trên dev

Chạy hai cấu hình theo thứ tự, không chạy song song để tránh tranh CPU:

```text
python -m tts benchmark --split dev --repeats 2 --output-dir results/tts/normalized
python -m tts benchmark --split dev --no-normalize --repeats 2 --output-dir results/tts/raw
```

Mỗi cấu hình dùng 24 câu dev độc lập, mỗi câu hai lượt, tổng 48 lượt.
Sáu câu test mẫu chưa chạy để giữ cho bước đánh giá sau khi chốt cấu hình.

| Chỉ số | Bật chuẩn hóa | Text gốc |
| --- | ---: | ---: |
| Tạo WAV hợp lệ | 48/48 | 48/48 |
| Lỗi | 0 | 0 |
| Processing p50, tất cả lượt thành công | 348,610 ms | 365,429 ms |
| Processing p95, tất cả lượt thành công | 969,442 ms | 920,861 ms |
| Processing p50, model đã nạp (47 lượt) | 348,272 ms | 364,505 ms |
| Processing p95, model đã nạp (47 lượt) | 847,394 ms | 897,036 ms |
| RTF p50, model đã nạp | 0,108114 | 0,107726 |

RTF = tổng thời gian xử lý TTS / thời lượng WAV. Timing không bao gồm LLM,
tải audio qua trình duyệt hoặc thời gian nghe hết WAV. Lượt đầu chứa chi phí
nạp model; summary có model_load_ms và metrics riêng cho model đã nạp.
Các số này là quan sát trên một máy/bộ câu nhỏ, không phải cam kết SLA.
Không suy ra chuẩn hóa cải thiện phát âm từ latency hoặc tỷ lệ tạo file.

CSV từng lần chạy, config, thông tin máy và summary nằm trong `results/tts/`.
Listening sheet đã tạo, các trường điểm người nghe giữ trống.

## Kiểm tra API và trang demo thực

- Khởi động local server 127.0.0.1:8765; health xác nhận voice đã có và model nạp được.
- Từ giao diện, tạo WAV bằng giọng thật với câu tiếng Việt có `20%`.
- Kết quả hiển thị lời đọc `hai mươi phần trăm`, metadata 22.050 Hz và WAV khoảng 4,11 giây.
- Bấm Phát lại: audio element chuyển sang trạng thái phát.
- Bấm Dừng: trạng thái paused=true, currentTime=0, readyState=4.
- Kiểm tra trang có thể hiển thị text đã chuẩn hóa và metadata mà không lộ path backend.

Đây là xác nhận luồng browser/API/WAV hoạt động. Chưa có người chấm
độ dễ hiểu/độ tự nhiên, chưa có MOS và chưa khẳng định mọi thuật ngữ đọc đúng.

## Việc tiếp theo cần nhóm

1. TV4 đưa answer text/citations thật và thống nhất lời đọc thuật ngữ.
2. TV6 nối module vào pipeline chung, chốt timeout/session/playback và stage logs.
3. Nhóm nghe, chấm theo rubric và ghi lỗi phát âm trên dev.
4. Chốt config rồi mới chạy sáu câu test; mở rộng benchmark nếu muốn kết luận rộng hơn.
5. Tập demo speech-to-speech của cả nhóm và chuẩn bị các audio dự phòng.
