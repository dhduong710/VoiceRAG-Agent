# Chạy VoiceRAG trên máy cá nhân

Để xem kết quả ngay, mở [báo cáo](../report/VoiceRAG-Report.pdf), [slide](../presentation/VoiceRAG-Presentation.pdf), [video demo](../README.md#demo) hoặc [bảng thí nghiệm](../results/README.md). Có thể mở các tệp CSV trực tiếp trên GitHub.

## 1. Chuẩn bị một lần

Môi trường đã thử là Ubuntu 22.04 hoặc WSL2, Python 3.10, RAM 16 GB và khoảng 15 GB trống. Lần cài đầu cần mạng để tải thư viện, model và mã nguồn llama.cpp. Bản GPU cần driver NVIDIA, CUDA Toolkit có `nvcc` và cuDNN tương thích với CTranslate2. Nhóm đã chạy trên RTX 3060 6 GB. Nếu dùng WSL2, cài driver hiển thị NVIDIA trên Windows.

```bash
sudo apt update
sudo apt install -y git python3-dev python3-venv python3-pip build-essential cmake libcurl4-openssl-dev ffmpeg
git clone https://github.com/dhduong710/VoiceRAG-Agent.git
cd VoiceRAG-Agent
python3 --version
```

Nếu đã clone trước đó, vào thư mục dự án và chạy `git pull --ff-only origin main` trên nhánh `main`. Giữ lại các thay đổi cục bộ nếu Git báo xung đột.

## 2. Chọn cấu hình

| Máy | Profile | Backend | Model |
| --- | --- | --- | --- |
| GPU NVIDIA | quality-gpu | cuda | Whisper Turbo với từ khóa môn học, Qwen3-4B-Instruct-2507 |
| CPU | lightweight | cpu | Whisper Small, Qwen3-1.7B |

Chạy cả khối trong cùng một terminal. Với CPU, đổi **cả hai dòng đầu** thành `profile=lightweight` và `backend=cpu`.

```bash
profile=quality-gpu
backend=cuda
bash scripts/team_release/setup.sh "$profile" --install-deps
bash scripts/team_release/build_llama.sh "$backend" ee4671584cbb7da8a281e7ee846c61083fb63f58
export LLAMA_SERVER="$HOME/tools/voicerag-team-llama.cpp/build-team-$backend/bin/llama-server"
bash scripts/team_release/run.sh "$profile"
```

Setup cài model vào máy và tự giải nén, kiểm tra chỉ mục FAISS gồm 660 đoạn từ 11 PDF. Nếu đã có llama-server tương thích, bỏ qua bước build và đặt `LLAMA_SERVER` trỏ tới tệp thực thi đó. PyTorch CPU được dùng cho cả hai cấu hình. Ở bản GPU, CTranslate2 chạy Whisper và llama.cpp chạy Qwen trên GPU.

Những lần sau chỉ cần chạy một lệnh từ thư mục gốc.

```bash
bash scripts/team_release/run.sh quality-gpu
# Hoặc chạy trên CPU
# bash scripts/team_release/run.sh lightweight
```

Để chỉ thử giao diện, dùng `bash scripts/team_release/setup.sh mock` rồi `bash scripts/team_release/run.sh mock`. Bản này phát câu trả lời mẫu.

## 3. Kiểm tra giọng nói và tài liệu

1. Đợi ASR và RAG sẵn sàng ở [trang sức khỏe](http://127.0.0.1:8000/api/health), rồi mở [VoiceRAG](http://127.0.0.1:8000).
2. Bật mic, cho phép trình duyệt thu âm và hỏi “Mình còn 30 phút để ôn thi, chia thời gian thế nào cho hợp lý?”. Kiểm tra câu nhận dạng và tiếng trả lời.
3. Mở hội thoại mới và hỏi “Theo bài giảng, overfitting là gì?”. Mở trích dẫn để đối chiếu nội dung và số trang. Nếu nhận dạng sai thuật ngữ, thử gõ lại cùng câu để kiểm tra riêng bước truy xuất.
4. Hỏi tiếp “Nói đơn giản hơn được không?”, chuyển sang chat và mở lại lịch sử. Nhấn Ctrl+C ở terminal để dừng.

Chỉ chạy một profile tại một thời điểm. Cổng 8000 dành cho web và 8080 dành cho llama.cpp. Nếu GPU báo bận, kiểm tra `nvidia-smi` và đóng ứng dụng đang chiếm VRAM. Nếu sai checksum chỉ mục, thử trong bản clone sạch. Dữ liệu chat và log của từng máy nằm ở `runtime/team/`.

## 4. Đối chiếu nghiên cứu

Sau khi cài một trong hai profile thật, chạy từ thư mục gốc.

```bash
.venv/bin/python report/analysis.py
.venv/bin/python scripts/team_release/restore_experiments.py
.venv/bin/python scripts/quality_upgrade/p5_prepare.py verify
bash scripts/team_release/train_adapter.sh
diff -u results/quality_p3_1_adapter/summary.csv artifacts/runs/adapter_replay/summary.csv
```

Script khôi phục dùng 84 bản thu P5 để tạo lại 120 bản nhiễu, kiểm tra đủ 204 mẫu và từ chối ghi đè tệp khác nội dung. Bước huấn luyện chạy sáu lượt CPU trên dữ liệu validation. Nếu đã có thư mục đầu ra, truyền tên mới như `bash scripts/team_release/train_adapter.sh artifacts/runs/adapter_replay_2`. Xem [quy trình P5](quality_upgrade/P5.md) để chạy lại ASR, retrieval và QA.
