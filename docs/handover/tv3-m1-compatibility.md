# TV3 M1 - Đối chiếu tương thích để bàn giao tích hợp

Ngày đối chiếu: 13/12/2026. Phạm vi: chuẩn bị M1, đọc mã nguồn và metadata trong các ZIP đã nhận. Tài liệu này không xác nhận kết quả cài đặt, test, embedding hay benchmark.

## 1. Branch và phạm vi bàn giao

- Theo yêu cầu của người dùng, TV3 làm việc trên branch riêng `feature/tv3-rag`, nền local `main` tại `fd231f9a9ad71c1b4308496833ddcd4f3e066578`.
- Người phụ trách tích hợp sẽ đưa thay đổi TV3 vào TV6. Các ZIP thành viên là nguồn đối chiếu, chưa được merge vào branch này.
- Chưa có bằng chứng TV6 đã duyệt contract hoặc dependencies M1. Ghi nhận tương thích dưới đây phục vụ review, không thay thế phê duyệt của owner.
- M1 chuẩn bị môi trường CPU, fixture tổng hợp, probe embedding và hồ sơ bàn giao. Ingest corpus, service truy xuất thật và tích hợp ứng dụng thuộc M2-M4.

## 2. Nguồn đã đối chiếu

Commit trong bảng lấy từ trường comment của ZIP. SHA-256 được tính từ toàn bộ file ZIP đã nhận. ZIP không chứa `.git`. Commit TV6 trùng ref `origin/feature/tv6-integration` hiện có trong Git local; không fetch hoặc xác minh trạng thái mới nhất trên remote.

| ZIP | Commit do archive ghi nhận | SHA-256 ZIP |
|---|---|---|
| `VoiceRAG-Agent-main.zip` | `fd231f9a9ad71c1b4308496833ddcd4f3e066578` | `41c9daf8448f2372022b6ec2357f1715ca2e713bfe8b361a816fdee4a54ca0e9` |
| `VoiceRAG-Agent-feature-tv6-integration.zip` | `b1fdfef641b3109b96af7b196c82bd7104dad613` | `b365f7ae72d77a09f21f49ab6d31d24207b69f019461fc78440d6a8c9d1f94ce` |
| `VoiceRAG-Agent-feature-tv4-llm.zip` | `4b04759a0d2049924b74ed75891008f17a8bbd42` | `8154f49755453c7b85ffb6f7ceaf6f3f1658e84553534e3ad1bde7db105e68c5` |
| `VoiceRAG-Agent-feature-asr.zip` | `10c521316a148406e1857afa3009171b671f39c5` | `fbb1a6745413cf7c642264da84859aaf9e5d328069a3b2af2ea4d3996dc437c2` |
| `VoiceRAG-Agent-feature-tv1-audio.zip` | `221f25942357ad7b7e32fa516739653506a9224c` | `286575c7dee3f18eb8e5ca6049a6ebcd18ca1d3eaef23f4c3bef48be4b478c97` |
| `VoiceRAG-Agent-feature-tv5-tts.zip` | `3cebd12807bc2696b14ce050b9c19040280d9ea7` | `2c985b3ae51c7eab68c9d9ddbfddf7584e2dc4fd6224a46a6df3efb2c3e9206f` |

Các file thuộc `src/voicerag/asr/` (5), `audio/` (8), `llm/` (16), `tts/` (12) trong ZIP riêng khớp byte với module tương ứng trong ZIP TV6. Cấu hình và test ngoài các thư mục này có khác biệt.

Schema chung, error enum, `configs/rag.yaml`, `data/README.md` và skeleton RAG của nền main khớp nội dung TV6 sau chuẩn hóa CRLF/LF. Main vẫn thiếu pipeline và experiment runner đã triển khai trong TV6.

## 3. API và hành vi cần giữ

Các đường dẫn và số dòng trong mục này thuộc snapshot ZIP TV6, không phải nội dung ứng dụng đã có trên branch TV3.

| Điểm ghép nối | Yêu cầu tương thích | Bằng chứng trong TV6 |
|---|---|---|
| Public API | `rag.service.retrieve(query: str, top_k: int) -> list[Passage]`, đồng bộ | `docs/interfaces.md:9`, `src/voicerag/agent/services.py:115` |
| Passage | `chunk_id`, `doc_id`, `page`, `text`, `score`; page là số nguyên từ 1; text/ID không rỗng, chunk ID duy nhất | `common/schemas.py:31`, `llm/grounding.py:12` trong `src/voicerag/` |
| Query và transcript | Retrieval nhận `PreparedQuery.query`; LLM nhận transcript gốc. TV3 không sửa routing hoặc ASR-aware repair | `agent/orchestrator.py:156`, `llm/service.py:80` trong `src/voicerag/` |
| Route | General/Clarify bỏ qua retrieval; chỉ Document gọi RAG | `src/voicerag/agent/orchestrator.py:158` |
| Miss hợp lệ | Trả `[]` để TV4 abstain; không ném `NO_EVIDENCE` cho miss thông thường vì pipeline hiện coi exception là lỗi stage | `docs/interfaces.md:14`, `src/voicerag/agent/orchestrator.py:84` |
| Lỗi hạ tầng | Index thiếu/hỏng hoặc model lỗi phải báo exception. Đề xuất dùng `VoiceRAGError(ErrorCode.MODEL_UNAVAILABLE, ...)` với enum hiện có; chờ owner review | `src/voicerag/agent/orchestrator.py:82` |
| Thread/device | Hàm đồng bộ chạy trên worker TV6; CPU trước, model được tái sử dụng; cancellation là hợp tác | `src/voicerag/agent/orchestrator.py:50` |
| Citations | Chỉ dùng chunk thực sự truy xuất; page theo trang PDF vật lý 1-based. Mỗi chunk một trang ở MVP | `src/voicerag/agent/orchestrator.py:165`, `docs/handover/tv4.md:185` |

Mock/pilot của TV6 dùng `demo.retrieve`; real import service TV3. `configs/space.yaml` đang `mode: pilot`, `documents: false`. M1 không thay các lựa chọn này. Score cần hữu hạn và xếp giảm dần theo kế hoạch TV3; cosine similarity không phải xác suất đúng.

## 4. Dependencies và môi trường

Các pin TV3 đang đề xuất nằm trong [requirements-rag.txt](../../requirements-rag.txt). Kết quả cài đặt/probe và phiên bản Python thực tế được ghi riêng trong handover/run report; bảng dưới chỉ đối chiếu ràng buộc đã có.

| Thành phần | Ràng buộc đã thấy | Hệ quả khi tích hợp |
|---|---|---|
| Python | TV6 `pyproject.toml`: `>=3.10` | Ghi rõ phiên bản đã test của lock TV3; metadata này không chứng minh mọi Python >=3.10 đều đã được kiểm tra |
| NumPy | ASR và TV6 Audio: `>=1.26,<3`; TV3 đề xuất `2.2.6` | Khoảng khai báo tương thích; vẫn cần import/FAISS/embedding smoke thực tế |
| PyYAML | TV6 runtime/Audio/TV4: `6.0.3`; ZIP TV1 riêng: `6.0.2` | Giữ pin đã hòa giải của TV6 là `6.0.3` |
| Hugging Face Hub | Docker TV6 cài `huggingface_hub>=0.24,<2`; TV3 đề xuất `0.34.4` | Giữ trong khoảng này; kiểm tra với faster-whisper khi owner tích hợp |
| Embedding | TV3 đề xuất sentence-transformers `5.1.2`, transformers `4.55.4`, CPU torch `2.11.0` | Dùng cặp torch/torchaudio `2.11.0+cpu` để kiểm tra cùng Silero; xem kết quả thực trong báo cáo kiểm chứng |
| TTS lock độc lập | Lock pin FastAPI `0.165.0`, uvicorn `0.54.0`, pytest `9.2.0`; TV6 dùng `0.121.3`, `0.38.0`, `8.3.5` | Cài nguyên lock TTS cùng pin TV6 gây xung đột trực tiếp. Dùng extra TTS và môi trường tích hợp do owner chốt |
| Silero/Torch | TV6 Audio pin Silero `6.2.0`; TV1 hướng dẫn cài CPU torch/torchaudio riêng | Cần kiểm tra cặp torch/torchaudio tương thích khi ghép; M1 TV3 không đổi môi trường Audio |

## 5. Blocker dữ liệu và các mốc sau

- Trong ZIP TV6, `data/` chỉ có README, dataset card và marker thư mục. Chưa nhận corpus lecture, registry, chunks, QA chính thức, audio/ASR hoặc split map.
- TV4 `docs/handover/tv4.md:183-187` ghi draft QA riêng chưa phát hành, chưa có gold chunk IDs được duyệt. Page overlap chỉ tạo ứng viên evidence; TV4 cần kiểm tra nội dung và cross-review trước khi khóa gold/split.
- Fixture `fixture_tv3_m1_v1` là dữ liệu tổng hợp dành cho kiểm thử. Không trộn fixture vào `corpus_v1`, train hoặc đánh giá B0-B2 chính thức.
- TV6 evaluator hiện tính `mrr_at_k` theo `top_k` (mặc định 5). M5 cần benchmark retrieval top-10 riêng để báo MRR@10 đúng tên.
- Real B2 đang bị runner chặn vì thiếu `repair_query`; TV4/TV6 sở hữu phần này. Đây là phụ thuộc M6, không phải việc TV3 phải triển khai trong M1.

## 6. Các điểm dành cho người tích hợp review

1. Nhận thay đổi từ branch TV3 riêng và chốt commit/branch đích bên TV6; không suy diễn archive comment thành phê duyệt.
2. Duyệt API giữ nguyên, cách phân biệt miss với lỗi hạ tầng và mapping `MODEL_UNAVAILABLE`.
3. Chốt dependencies trên môi trường chung sau khi xem log CPU probe và kiểm tra với ASR/Audio/TTS; không thay pin runtime TV6 bằng lock module độc lập.
4. Chốt cách đọc RAG config và đường dẫn index cho M3-M4; `artifacts/indexes/corpus_v1/` là đường dẫn đề xuất theo cấu trúc nhóm.
5. Chốt revision/checksum model, nguồn dữ liệu được phép dùng, mapping trang và quy trình TV4 duyệt gold.
6. Phân công reviewer; ghi bằng chứng phê duyệt riêng. Tài liệu đối chiếu này không đánh dấu M1 đã được TV6 nghiệm thu.
