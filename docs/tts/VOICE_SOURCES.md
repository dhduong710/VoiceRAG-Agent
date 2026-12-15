# Nguồn engine và voice

- Engine: [OHF-Voice/Piper](https://github.com/OHF-Voice/piper1-gpl), Python package `piper-tts`;
  bản đã thử `1.8.0`. Engine upstream có giấy phép GPL-3.0-or-later.
- Voice: [rhasspy/piper-voices, vi_VN-vais1000-medium, v1.0.0](https://huggingface.co/rhasspy/piper-voices/tree/v1.0.0/vi/vi_VN/vais1000/medium).
- [Model card của đúng revision](https://huggingface.co/rhasspy/piper-voices/blob/v1.0.0/vi/vi_VN/vais1000/medium/MODEL_CARD)
  ghi ngôn ngữ vi_VN, một speaker, medium, 22.050 Hz; dataset VAIS-1000 và CC BY 4.0.
- Model được công bố bởi Michael Hansen/Rhasspy. Giữ `MODEL_CARD` gốc và
  `voice_manifest.json` khi chia sẻ artifacts để lưu nguồn/attribution chính xác.

SHA-256 model:
`ec7c89e2c85f4d1edc24b6120c18aaf1bda614f06b511567eb9c7c0de15e2dab`

SHA-256 config:
`fafb9da1354ed4b77c31af228ed41fb41cd825c14cffa105454b25e6ae751ee0`

Downloader cố định revision và kiểm tra cả hai hash. Không tải voice từ `main`
ngầm vì model/config upstream có thể thay đổi yêu cầu phiên bản.
Tài liệu này ghi nguồn dependency; giấy phép code chung của project do nhóm thống nhất.
