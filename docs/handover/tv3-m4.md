# TV3 M4 — Tích hợp dịch vụ, chờ nghiệm thu model thật

Ngày thực hiện: 13/12/2026. Branch `feature/tv3-rag`, nền M3 `6b104cf`.
Người dùng xác nhận chưa có endpoint/model/audio thật và yêu cầu hoàn thiện
phần TV3, ghi rõ các ca còn chờ. **Phần TV3 đã triển khai; gate M4 end-to-end
chưa đạt.** Người tích hợp phụ trách ghép TV3 vào TV6 và nghiệm thu real mode.

## Đã triển khai

- `RAGService.readiness()` và public `rag.service.check_ready()` kiểm index,
  model/checksum và một lượt encode thật. `check_ready` dùng cùng default
  service với public `retrieve`; API retrieve/schema không đổi.
- `scripts/check_rag_ready.py`: mặc định kiểm cả model; `--index-only` trả
  `index_verified`, `model_checked:false`, không tự nhận model đã sẵn sàng.
- `scripts/smoke_rag_m4.py`: subprocess riêng dùng snapshot TV6 nguyên vẹn,
  chỉ overlay package RAG bằng mã TV3. Lưu trace từng ca qua API text,
  WebSocket voice, TV4 policy và SQLite của TV6.
- Hai mode tách rõ: `service-test` dùng RAG thật và dependency test doubles;
  `real` không fallback sang mock, dừng với báo cáo blocked khi thiếu đầu vào.
- Fixture E5/FAISS 4 chunk chạy trước, sau đó dùng index lecture 660 chunk M3.
  Không trộn fixture vào corpus lecture, không thay cutoff `min_score:null`.

## Phạm vi kiểm chứng

| Thành phần | Trong service-test |
|---|---|
| RAG | E5 CPU + FAISS thật, mapping/index M3 thật |
| TV4 | `prepare_query`, routing/history, `respond_prepared`, parser/grounding thật |
| LLM | Backend scripted; lấy đoạn evidence cho ca thông thường, trả abstain cho ca outside đã định |
| VAD / ASR | Energy fixture và transcript scripted, không nhận dạng giọng nói thật |
| TTS | WAV im lặng tổng hợp cho kiểm tra protocol, không phải Piper |
| TV6 | `create_app`, Pipeline, API/WebSocket, lưu SQLite và quy tắc ACK thật |
| Playback | Gửi ACK bằng test client; không chứng nhận trình duyệt/loa/micro đã phát/thu thật |

Vì có dependency mock, kết quả thành công là `standalone_passed`, luôn
`m4_complete:false`. Owner turn log dùng mode `mock` cho service-test dù riêng
retrieval được inject bằng RAG thật. Không dùng nhãn real để mô tả lượt chạy này.

## Các ca đã chạy

11 nhóm trong [catalog](../../tests/fixtures/rag_m4/cases.json) chạy trên từng
index: **22 trace chính pass**, thêm **4 trace bổ sung pass**.

| ID | Ca | Fixture / lecture | Nghiệm thu với model thật |
|---|---|---|---|
| T01–T02 | Hai câu text theo tài liệu | Pass contract, retrieval thật | Chờ LLM |
| V01–V02 | Hai câu voice theo tài liệu | Pass protocol, retrieval thật | Chờ VAD/ASR/LLM/Piper và audio |
| G01–G02 | General text và voice không gọi retrieve | Pass | Chờ LLM/voice thật |
| O01–O02 | Hai câu ngoài corpus, ép Document route | Pass policy với backend scripted | Chờ LLM abstain/clarify thật |
| F01 | Text→Voice và Voice→Text, history chung và conversation khác | Pass | Chờ voice/LLM thật |
| E01 | Thiếu index | HTTP503, stage retrieve, MODEL_UNAVAILABLE; không lưu answer | Chờ xác nhận trong bản TV6 đã ghép |
| C01 | Timeout và cancel lúc retrieval đang chạy | Pass fault injection và loại kết quả muộn | Chờ xác nhận trong bản TV6 đã ghép |

Hai ca bổ sung trên mỗi index: `M01` dùng index rỗng hợp lệ để kiểm tra `[]`
đến TV4 abstain; `Q01` kiểm Clarify không gọi retrieve. M01 là probe riêng,
không thay index thật cho O01/O02. Hai câu outside vẫn nhận nearest neighbors;
scripted abstention **không chứng minh semantic grounding của LLM thật**, không
được dùng làm căn cứ chọn threshold hoặc báo accuracy.

Mỗi Passage được so doc/page/text với mapping thực. Citation được ghi/kiểm
**trước** bộ lọc của Pipeline và kiểm lại ở payload cuối; vì TV6 có thể bỏ ID
không hợp lệ, chỉ nhìn payload cuối sẽ che mất lỗi từ responder.

C01 đợi retrieval thật hoàn thành với passages sau deadline/cancel rồi kiểm
không gọi responder, không phát audio và không lưu completed answer cũ. Voice
có thể giữ transcript và assistant marker `interrupted` rỗng, đúng thiết kế.
Lượt mới sau đó hoàn thành độc lập. Đây là kiểm chứng ngăn tác dụng kết quả
muộn, không phải khẳng định native inference có thể bị dừng cưỡng bức.

F01 dùng explicit document anchor cho từng hướng đổi channel. Router chỉ thêm
câu user gần nhất vào query; chưa chứng nhận query repair hay follow-up nhiều
tầng. Responder luôn nhận transcript gốc, retrieval nhận prepared query.

## Điểm cần phối hợp TV6

Snapshot kiểm tra: `b1fdfef641b3109b96af7b196c82bd7104dad613`.
Factory `load_services("real")` đã kiểm tra nối đúng public retrieve TV3 và chỉ
khởi tạo ASR idle, chưa inference/download. Pilot của owner vẫn dùng
`demo.retrieve`; bật ASR thật trong pilot không biến nó thành RAG thật.
Nếu môi trường service-test chưa có Silero, chỉ audit factory được ghi
`not_checked`; VAD scripted vẫn chạy. Real preflight kiểm dependency trước khi
khởi tạo factory để luôn báo rõ các ca blocked, không fallback.

- App `top_k: 5`, stage timeout 10 s, model stage timeout 60 s. LLM timeout 120 s dài
  hơn pipeline; cần owner thống nhất. Real harness tạo config LLM riêng trong
  run directory, mặc định timeout 55 s dưới 60 s; không sửa config owner.
- RAG trên CPU, 4 Torch threads, model/index giữ trong cùng service. Dùng
  `check_ready()` ngoài event loop để warm đúng default service trong process
  ứng dụng. CLI riêng chỉ kiểm chứng process của CLI, không warm hộ server
  được khởi động sau đó. Có thể inject một `RAGService` đã warm rồi dùng bound
  `runtime.retrieve` qua Services, như harness.
- Đặt `VOICERAG_RAG_CONFIG` về config tuyệt đối của TV3 trước lần gọi đầu.
  Index hiện tại `artifacts/indexes/corpus_v1-m3-v1/`, model/checksum/thread và
  yêu cầu RAM theo [M3](tv3-m3.md). Không sửa shared schema/storage/LLM/ASR/UI.
- `/api/health` hiện chưa kiểm RAG/LLM/Piper; HTTP health tốt không thay cho
  readiness/inference. `configs/space.yaml` của snapshot vẫn pilot và
  `documents:false`; public Document QA chưa được mở hoặc phê duyệt.

## Lệnh tái lập và đầu vào còn thiếu

Dùng CPU environment M3; pin bổ sung tương thích TV6 nằm trong
[requirements-rag-integration.txt](../../requirements-rag-integration.txt).
Các gói này đã có trong môi trường kiểm tra, `pip check` vẫn cần pass khi ghép.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-rag-integration.txt
.\.venv\Scripts\python.exe scripts/check_rag_ready.py --index-only
.\.venv\Scripts\python.exe scripts/check_rag_ready.py
.\.venv\Scripts\python.exe scripts/smoke_rag_m4.py --mode service-test
# Kiểm thử parent tokenizer-only; subprocess inference đều đặt USE_TORCH=1.
.\.venv\Scripts\python.exe -c "import os; os.environ['USE_TORCH']='0'; import pytest; raise SystemExit(pytest.main(['-q','-p','no:cacheprovider','--tb=short']))"
```

Để chạy real sau này:

```powershell
.\.venv\Scripts\python.exe scripts/smoke_rag_m4.py --mode real --llm-url http://127.0.0.1:18080 --asr-config C:/path/asr-local.yaml --tts-model-dir C:/path/tts --audio-dir C:/path/m4-audio
```

Các đường dẫn ví dụ phải được thay bằng đầu vào có thật. Harness không tải
model, không cài Piper hoặc khởi động llama-server hộ owner:

- llama.cpp localhost với alias/config Qwen3 đã thống nhất; cần health,
  `/apply-template`, `/tokenize`, `/v1/chat/completions`. Health chỉ là preflight;
  các ca real còn phải generation/tokenization thành công.
- ASR config dựa trên bản owner, trường `model` trỏ tới thư mục local tuyệt đối
  có `model.bin`, `config.json`, `tokenizer.json`. Giữ revision/CPU INT8 của owner;
  preflight kiểm file, không chứng nhận weights chỉ bằng tên file.
- Piper dependency và `vi_VN-vais1000-medium.onnx` cùng `.onnx.json` trong thư mục
  model. TTS owner đọc `TTS_MODEL_DIR`/`TTS_OUTPUT_DIR`, không trực tiếp đọc YAML;
  harness chỉ đặt các biến này trong worker riêng.
- Sáu WAV PCM16 mono 16 kHz, không rỗng, tối đa 30 s: V01, V02, G02, F01-follow,
  F01-anchor, C01. Nội dung tương ứng catalog; F01-follow đọc “Nó có ưu điểm gì?”,
  F01-anchor đọc câu T02. Không tự coi âm thanh tổng hợp service-test là input thật.

## Bằng chứng, test và bàn giao

Suite cuối: **71 passed, 0 skipped**, 61,58 giây. Sau bổ sung public readiness
forwarder, **39 test unit RAG/M4 pass**; sau điều chỉnh dependency tùy chọn,
**5 test M4 pass** và toàn bộ 26 trace được chạy lại thành công. Các model checks được chạy trong
subprocess để tránh giữ trùng runtime Torch ở parent, theo giới hạn RAM M3.

Trace/catalog/config/audio và hash các file owner được ghi trong từng run tại
`artifacts/runs/tv3-m4/`; có `report.json`, JSON từng ca, owner turn logs, SQLite,
fixture index và stdout/stderr. Audio bytes không chép vào trace; toàn bộ dữ liệu
chi tiết vẫn gitignored. Timeout toàn worker giữ partial stdout/stderr, mã 124 và
`m4_complete:false`, không biến báo cáo đang chạy thành pass.

Real preflight hiện blocked do chưa có Piper/model ASR/TTS, llama-server và sáu
WAV; 11 ca real đều ghi blocked, CLI trả mã 2, không thay bằng kết quả mock. Xem báo cáo
`validation-final.json` trong thư mục evidence để lấy đường dẫn run cuối và commit.
Corpus vẫn candidate, chưa gold/freeze và chưa đo Recall/MRR chính thức.

[PR draft để người tích hợp review](tv3-m4-pr-draft.md) đã chuẩn bị local.
Không có PR remote/merge hoặc xác nhận nghiệm thu của owner TV6 trong công việc này.
