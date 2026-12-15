# TV3 M1 - Kết quả kiểm chứng

Ngày: 13/12/2026 (Asia/Bangkok). Branch `feature/tv3-rag`, nền main
`fd231f9a9ad71c1b4308496833ddcd4f3e066578`. Kết quả được thu trước khi commit
thay đổi M1; báo cáo raw ghi `git_dirty: true`. Không có merge hoặc push TV6.

## Phạm vi đã hoàn thành

- Đọc kế hoạch M1, đối chiếu contract và dữ liệu với snapshot các TV.
- Tạo branch riêng theo chỉ đạo người dùng; dựng `.venv` riêng trong workspace.
- Chọn và cài dependencies, import thực, kiểm tra `pip check`.
- Tạo fixture tổng hợp 3 tài liệu/4 chunk/4 câu hỏi và kiểm tra toàn vẹn dữ liệu.
- Chạy embedding E5 thật trên CPU và FAISS trong RAM, không tạo production index.
- Ghi model revision/checksum, log baseline và hồ sơ cho người tích hợp review.

Trạng thái: **M1 kỹ thuật TV3 đã bàn giao**. Phê duyệt/merge của TV6 và review
con người chưa thực hiện. Người dùng đã chỉ định làm trên branch TV3, việc gộp
TV6 thuộc người khác. Không coi kết quả này là nghiệm thu RAG thật của M3/M4.

## Môi trường đã kiểm tra

Windows x64 build 22621, Python 3.11.15, RAM hệ thống 16.79 GB (15.64 GiB).
Probe dùng 4 CPU threads; PyTorch CPU build, không nạp model lên GPU.

| Package chính | Phiên bản thực tế cuối cùng |
|---|---|
| torch / torchaudio | 2.11.0+cpu / 2.11.0+cpu |
| sentence-transformers | 5.1.2 |
| transformers / huggingface-hub | 4.55.4 / 0.34.4 |
| faiss-cpu / numpy | 1.16.1 / 2.2.6 |
| pypdf / psutil | 6.14.2 / 7.2.2 |
| PyYAML | 6.0.3 |
| pytest | 8.3.5 |
| fastapi / uvicorn / websockets / httpx | 0.121.3 / 0.38.0 / 15.0.1 / 0.28.1 |
| silero-vad / faster-whisper / jiwer | 6.2.0 / 1.2.1 / 4.0.0 |

[Lock môi trường thực](tv3-m1-windows-py311.lock.txt) gồm cả dependency dùng để
kiểm tra snapshot TV6, không phải yêu cầu runtime tối thiểu của TV3. Chỉ chứng nhận
Windows/Python nêu trên; WSL và Python 3.10 chưa được chạy lại. Cài cặp Torch/
TorchAudio CPU từ index chính thức trước khi dùng full lock. Không cài full lock
này đè môi trường của các thành viên khác; người tích hợp review phần cần thêm.

## Baseline và regression

| Kiểm tra | Kết quả quan sát | Phạm vi/giới hạn |
|---|---|---|
| Main trước thay đổi: `python -m pytest -q` | 4 passed | Chỉ scaffold/schema, 2 warning cache do sandbox |
| Main trước thay đổi: `scripts/check_scaffold.py` | Exit 0, PASS | Không phải model inference |
| Main trước thay đổi: `scripts/run_experiment.py --mode mock` | Exit 1 | Placeholder TV6 có sẵn; không phải lỗi mới |
| Branch TV3 sau M1: `pytest -q -p no:cacheprovider` | 12 passed | Gồm 8 kiểm tra mới về fixture và 4 baseline |
| `pip check` sau chốt dependencies | Không có dependency hỏng | Không chứng minh chất lượng mô hình |
| Import E5/FAISS/PDF/Torch và Audio/ASR libs | Thành công | Model E5 được chạy thật; chưa chạy model ASR/LLM/Piper |
| Toàn bộ test snapshot TV6 đã cung cấp | 178 passed, 1 skipped | Không sửa snapshot; tắt network Hugging Face khi test |
| `run_experiment.py --mode mock` của snapshot TV6 | 9 baseline rows, 0 failed | Dữ liệu giả lập, không báo thành B0-B2 thật |

Snapshot TV6 là `b1fdfef641b3109b96af7b196c82bd7104dad613`, ZIP SHA-256 trong
[báo cáo tương thích](tv3-m1-compatibility.md). Khi chạy test, `PYTHONPATH` trỏ vào
`src/` của snapshot, không trộn mã ứng dụng TV6 vào branch TV3. Browser module bị
skip vì chưa cài Playwright; có 1 deprecation warning AnyIO/Starlette. Các unit và
integration test dùng mocks/fixtures, không chứng minh toàn bộ voice pipeline
với model thật hoạt động. RAG và TTS trong snapshot vẫn có test skeleton riêng.

Trước khi đủ dependency Audio, lượt test chọn lọc có 116 pass/1 fail do thiếu
`silero_vad`. Sau cài dependency và chốt cặp Torch/TorchAudio, toàn bộ test trên
đã pass. Không chỉnh test hoặc code TV6 để làm xanh kết quả.

## Embedding/FAISS thực trên fixture tổng hợp

Model `intfloat/multilingual-e5-small`, revision
`614241f622f53c4eeff9890bdc4f31cfecc418b3`.
SHA-256 `model.safetensors`:
`1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477`.
Fixture SHA-256:
`350a8df6620ec8afac8ad98eb643eb2a191fcca68b90440618e5f767ca90dc83`.

Lượt cuối `artifacts/runs/tv3-m1/embedding-final-offline/report.json` dùng
dependencies cuối cùng, **không tải mạng**, khởi tạo model mới từ cache local.

| Phép đo | Quan sát một lượt |
|---|---:|
| Cached model load, chưa tính imports | 925.264 ms |
| Encode 4 passages | 287.867 ms |
| Encode 4 queries, sau passage encode | 22.040 ms |
| FAISS search cả batch | 1.982 ms |
| Process RSS trước load, sau imports | 396,083,200 bytes |
| Process RSS lớn nhất lấy mẫu | 769,966,080 bytes (~734 MiB) |
| Token dài nhất trong fixture sau prefix | 55 |
| Vector | 384 chiều, L2 norm xấp xỉ 1, hữu hạn |
| FAISS roundtrip trong RAM | Ranking giống nhau, score sai số <= 1e-6 |

RSS lấy mẫu mỗi 50 ms trong process, không phải peak toàn hệ thống/VRAM. Đây là
một lượt smoke, không phải latency p50/p95 hay benchmark tốc độ tổng quát. Lượt
download đầu dùng Torch 2.14.0, gồm thời gian mạng, được giữ riêng và không dùng
để so sánh với lượt cuối đã đổi dependency.

Probe dùng prefix E5, không truncation im lặng, không đưa gold vào encoder.
Kết quả map đúng `chunk_id`, `doc_id`, trang từ 1 và score float giảm dần, ID
không lặp. Câu ngoài corpus vẫn có neighbors; không áp ngưỡng chưa hiệu chỉnh
để ép thành no-evidence. Không có claim Recall@5/MRR@10/QA accuracy từ fixture này.

## Log và cách tái lập

Raw evidence được lưu local, gitignored:

```text
artifacts/runs/tv3-m1/
  baseline-main.json
  baseline-main-tests.log
  baseline-main-scaffold.log
  baseline-main-mock.log
  install-*.log
  tv3-tests.log
  tv6-full-tests.log
  tv6-mock.log
  tv6-mock/{predictions.jsonl,scores.csv,summary.csv,manifest.json}
  embedding-download/report.json
  embedding-offline/report.json
  embedding-final-offline/report.json
runtime/tv3-m1/integration-baseline/  # bản ZIP TV6 riêng, không merge
models/rag/hub/                     # model cache, không commit weights
```

Các bước TV3 có trong [handover](tv3.md). Để chạy lại kiểm tra tương thích,
người tích hợp dùng snapshot TV6 đã xác định hash, cài requirements/runtime và
Audio/ASR của snapshot cùng pins RAG; chạy `pytest -q -p no:cacheprovider` tại
root snapshot với `PYTHONPATH=<snapshot>/src`, `HF_HUB_OFFLINE=1` và
`TRANSFORMERS_OFFLINE=1`. Chạy mock runner từ root snapshot và chọn `--out` mới.
Không ghi đè run đã lưu.

Quá trình tạo venv/pytest gặp hạn chế quyền thư mục tạm của sandbox Windows;
đã chạy lại với quyền công cụ phù hợp. Không phải blocker mã nguồn. Thử nghiệm
Torch 2.14.0 chạy được E5 nhưng không có TorchAudio 2.14.0 trên index CPU Windows;
đã chọn cặp có sẵn 2.11.0 và kiểm tra lại. Dependency `kernels` từ lần thử ST6
được gỡ trước kết quả cuối; `pip check` cuối sạch. Các lần thử không được báo là
phiên bản môi trường nghiệm thu.

## Blocker còn lại ngoài M1 kỹ thuật

Chưa nhận lecture/corpus/QA/gold/split/audio/ASR chính thức. Chưa có review con
người hoặc TV6 xác nhận tích hợp. API, dependency bổ sung và index path cần người
tích hợp duyệt khi gộp; M2 cần nguồn được cấp quyền và review evidence với TV4.
Query repair B2 vẫn thuộc TV4/TV6. Không sửa hoặc triển khai thay các phần đó.
