# VoiceRAG Agent — TTS & Speech UX

Module của TV5: **văn bản → chuẩn hóa cách đọc → Piper tiếng Việt → WAV**.
Chạy độc lập bằng CLI hoặc API/demo local; TV6 có thể nối vào ứng dụng chung.
Module không phụ thuộc ASR/RAG/LLM đang chạy. Mô hình được nạp lại từ file local,
không huấn luyện mới và không gửi nội dung sang dịch vụ TTS bên ngoài.

## Chạy ngay trên máy hiện tại

Mở terminal tại thư mục repository, hoặc bấm đúp `scripts\start_tts.cmd`:

```powershell
.\.venv\Scripts\python.exe -m voicerag.tts serve
```

Mở **http://127.0.0.1:8765**. Nhập text, chọn tốc độ/chuẩn hóa, bấm **Tạo giọng đọc**,
sau đó **Phát** hoặc **Phát lại**. **Dừng** chỉ dừng playback.
API có tài liệu tương tác tại **http://127.0.0.1:8765/docs**.

## Cài lại trên máy khác

Cần Python 3.10+; môi trường đã kiểm tra là Windows x64/Python 3.12.9.
Mở terminal tại repository rồi chạy:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-tts.lock.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
.\.venv\Scripts\python.exe -m voicerag.tts download-voice
.\.venv\Scripts\python.exe -m voicerag.tts serve
```

Hoặc bấm đúp `scripts\setup_tts.cmd`, đợi xong rồi chạy `scripts\start_tts.cmd`.
Đường cài thủ công linh hoạt nếu muốn tự resolve dependency:
`python -m pip install -e ".[tts,tts-api]"` trong môi trường riêng.
Lock file ghi môi trường thực tế đã kiểm thử; nếu dùng hệ điều hành/Python khác,
cần kiểm tra lại wheel tương thích.

Voice cố định: `vi_VN-vais1000-medium`, revision `v1.0.0`, 22.050 Hz mono;
model và config đều được kiểm tra SHA-256 khi tải. Tải lần đầu cần mạng (~63 MB).
Sau đó synthesis dùng file local; thiếu model sẽ báo lỗi thay vì tự tải ngầm.
Piper đã thử: `1.8.0`; model card và nguồn nằm cạnh model trong `models/tts/`.

## Các lệnh hữu ích

```powershell
# Chỉ xem text sau chuẩn hóa; không cần model.
.\.venv\Scripts\python.exe -m voicerag.tts normalize --text "Tỷ lệ dropout là 20% [1]."

# Sinh WAV và in JSON chứa vị trí file, text đọc, format, duration, latency.
.\.venv\Scripts\python.exe -m voicerag.tts synthesize --text "Xin chào, tôi là trợ lý hỏi đáp bằng giọng nói."

# Đọc text dài từ UTF-8.
.\.venv\Scripts\python.exe -m voicerag.tts synthesize --text-file answer.txt

# Dev benchmark: 24 câu trong bộ mẫu; test được giữ riêng.
.\.venv\Scripts\python.exe -m voicerag.tts benchmark --split dev --repeats 2 --output-dir artifacts/runs/tts-normalized

# Baseline cùng tập/cấu hình, không chuẩn hóa. Dùng thư mục kết quả khác.
.\.venv\Scripts\python.exe -m voicerag.tts benchmark --split dev --no-normalize --repeats 2 --output-dir artifacts/runs/tts-raw

# Chỉ dùng sau khi cố định cấu hình: 6 câu test mẫu, không đủ để kết luận tổng quát.
.\.venv\Scripts\python.exe -m voicerag.tts benchmark --split test --output-dir artifacts/runs/tts-final

# Dọn WAV do service tạo, cũ hơn 24 giờ; chỉ chạy khi không còn cần phát lại.
.\.venv\Scripts\python.exe -m voicerag.tts cleanup --older-than-hours 24

# Kiểm thử và lint; tests thông thường dùng fixture, không cần tải model.
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src/voicerag/tts
```

Mỗi lệnh benchmark tạo `tts_eval.csv`, `summary.json`, `listening_sheet.csv`.
Điểm nghe để trống cho người nghe chấm. Có n/số lỗi, phân nhóm, môi trường,
checksum bộ câu, engine/voice/config; thống kê latency và RTF chỉ trên lượt thành công.
`model_loaded_before` và `warm_model_metrics` giúp tách các lượt đã nạp model.
RTF ở đây = `processing_ms / audio_duration_ms`; thời gian bao gồm xử lý TTS và
có thể có nạp model/đợi lock/ghi file, không bao gồm LLM hoặc playback.
Các lần lặp không phải các câu hỏi độc lập.

`--length-scale 1.2` đọc chậm hơn; `0.85` nhanh hơn. Khoảng hợp lệ: 0.5–2.0.
Đây là tham số của Piper, không sửa sample rate của WAV để đổi tốc độ.
Tất cả input text có giới hạn 5.000 ký tự; một token quá 350 ký tự bị từ chối
thay vì cắt ngang URL/mã số. Câu dài được chia theo từ/dấu câu rồi tổng hợp đúng thứ tự.

## Hợp đồng với pipeline nhóm

TV6 gọi `voicerag.tts.service.synthesize(text, voice_id, response_id, cancel_token)`
theo `docs/interfaces.md`. Hàm chia câu trả lời thành từng câu, tạo WAV cho mỗi câu
và trả về lần lượt các `AudioChunk` (bytes WAV, sample rate, thời lượng, `segment_id`,
`sequence`, text của câu). Nếu `cancel_token.cancelled` thì dừng trước câu kế tiếp.
Thư mục model/đầu ra lấy từ biến môi trường `TTS_MODEL_DIR`/`TTS_OUTPUT_DIR`
(mặc định `models/tts`, `runtime/tts`).

## Tổ chức code

```text
src/voicerag/tts/
  normalize.py       # NFC, quy tắc đọc và chia đoạn
  voices.py          # tải voice cố định + xác minh hash
  engine.py          # adapter Piper, nạp một lần, lock khi synthesize
  service.py         # validate, WAV atomic, ID/metadata, cleanup
  cli.py             # chạy độc lập
  api.py             # FastAPI factory và hợp đồng HTTP
  evaluation.py      # CSV benchmark và listening sheet
  web/index.html    # giao diện thử TTS local
data/tts/reference_scripts.csv   # bộ 30 câu thử, chia sẻ riêng (data/ bị Git ignore)
docs/tts/                        # tài liệu TV5
```

Theo `.gitignore` của nhóm: `models/`, `data/`, `runtime/` (WAV do service tạo) và
`artifacts/` (kết quả benchmark) không được commit. Không commit model/đầu ra nặng vào repo.

## Tài liệu để học và phối hợp

- [Kế hoạch cá nhân và phụ thuộc nhóm](TTS_PLAN_VI.md)
- [Lý thuyết TTS cho người mới](TTS_THEORY_VI.md)
- [Quy tắc chuẩn hóa và giới hạn](NORMALIZATION.md)
- [API và đầu vào cần từ TV4/TV6](INTEGRATION.md)
- [Cách chấm nghe](LISTENING_RUBRIC.md)
- [Nguồn voice và attribution](VOICE_SOURCES.md)

## Giới hạn hiện tại

- Một voice local; acronym glossary nhỏ, số chỉ được mở rộng trong ngữ cảnh đã mô tả.
- Code/URL/công thức được giữ để bảo toàn nội dung; giọng đọc các dạng này có thể chưa tốt.
  TV4 nên tạo lời giải thích dễ đọc và tách citation khỏi text khi có thể.
- `voicerag.tts.service.synthesize` (hợp đồng nhóm) tạo và trả từng câu, dừng giữa các câu
  khi `CancelToken` bị hủy; một câu đang tạo dở không bị ngắt giữa chừng.
- Khóa một voice bảo vệ trạng thái model; nhiều request sẽ chờ lần lượt.
- Demo/API mặc định chỉ bind localhost; TV6 quyết định integration, timeout và phục vụ audio.
- Chất lượng phát âm/độ tự nhiên cần người nghe chấm. Tạo được WAV không đồng nghĩa
  mọi thuật ngữ đã được phát âm đúng hoặc câu trả lời có nội dung đúng.
- Bộ 30 câu là fixture ban đầu (24 dev/6 test), chưa đại diện mọi tiếng Việt/miền kiến thức.

Xem `VALIDATION.md` để biết chính xác những kiểm tra thực tế đã chạy.
