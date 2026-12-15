# TV3 M3 — Dense retrieval và service

Ngày thực hiện: 13/12/2026. Branch `feature/tv3-rag`, nền M2 `321dcff`.
TV3 triển khai trên branch riêng; người tích hợp phụ trách merge vào TV6.

## Sản phẩm

Đã thay skeleton bằng retrieval thật: multilingual-e5-small trên CPU, vector
float32 384 chiều chuẩn hóa L2, FAISS `IndexFlatIP`, trả `list[Passage]`.
Nguồn là toàn bộ **660 chunk / 658 trang / 11 lecture** của bundle M2.
Corpus vẫn là `candidate_not_frozen`; không suy ra chất lượng QA từ việc xây index.

Config mặc định: [configs/rag.yaml](../../configs/rag.yaml). Index local:

```text
artifacts/indexes/corpus_v1-m3-v1/
  index.faiss
  mapping.jsonl
  manifest.json
```

Corpus SHA-256:
`c6f1a207af795948bd95db57acfe7817191f8b7b7d0d9cf72cf5a0f644f5c475`.
Index ID:
`295285d7092957c2a6c47fd20e78d11728938141cce5a6b2ccf12a865da2ece2`.
Manifest ghi model/revision, SHA-256 của 9 file snapshot, phiên bản thư viện,
prefix/token limit/normalization, corpus fingerprint/processing/quality status,
build config và hash, hash mapping/index, count/dimension và `index_id`.
Từng hàng mapping giữ chunk ID, doc ID, trang PDF vật lý, raw source hash và cờ
chất lượng M2. Không bỏ các chunk bị gắn cờ để làm đẹp kết quả.

Index được ghi qua staging rồi publish vào thư mục mới; CLI từ chối ghi đè.
Loader xác minh checksum/identity/count/dimension/metadata và toàn bộ vector
hữu hạn, chuẩn hóa trước khi dùng. Sắp hàng theo chunk ID; khi score hòa, xếp
chunk ID tăng dần. Với 660 hàng, search toàn bộ để tie-break ổn định cả tại cutoff.
Đây là baseline exact; cần xem lại chi phí khi corpus lớn hơn đáng kể.

## API và điểm ghép với các thành viên

```python
from voicerag.rag.service import retrieve
passages = retrieve(query, top_k=5)
# Passage(chunk_id, doc_id, page, text, score)
```

- Giữ API đồng bộ và shared schema. Import service không nạp model/index.
  Lần gọi hợp lệ đầu tiên lazy load có khóa; các lần encode/search cùng service
  được tuần tự hóa, giữ model/index trong bộ nhớ.
- Nhận nguyên `PreparedQuery.query` của TV4/TV6; transcript gốc vẫn tới LLM.
  Không sửa routing, query repair, ASR, TTS hoặc mã pipeline TV6.
- Query trắng hoặc `top_k <= 0` trả `[]` và không nạp model. K lớn được chặn theo
  số hàng. Query/k sai kiểu báo `TypeError`; bool không được coi là k hợp lệ.
- Index rỗng hợp lệ hoặc không còn hàng sau cutoff hợp lệ trả `[]`.
  Model/index thiếu, hỏng hoặc không khớp báo
  `VoiceRAGError(MODEL_UNAVAILABLE, ...)`, không giả thành no-evidence.
- Không cắt ngầm input vượt 512 token gồm prefix/special tokens; báo lỗi qua
  service. TV4 cần giới hạn query đã chuẩn bị cho model này.
- Chưa hiệu chỉnh cutoff: `min_score: null`. Query ngoài corpus vẫn có nearest
  neighbors. Cosine không phải xác suất; không lấy development probes làm test
  set để chọn ngưỡng. Nếu cấu hình cutoff phải kèm validation run ID.
- Runtime chỉ log thời gian/số lượng. Probe lưu query ID/hash, passage ID/page/
  score; không log raw query hay text lecture mặc định.

Đã đối chiếu harness TV6 snapshot `b1fdfef641b3109b96af7b196c82bd7104dad613`.
Boundary test dùng **Pipeline/Services/schema thật của TV6**, chỉ thay package
RAG bằng mã TV3: document gọi retrieval thật, general/clarify bỏ qua retrieval,
citations nối được với Passage, missing index thành stage failure `retrieve`.
ASR/LLM/TTS được mock hoặc không thực thi; đây chưa phải voice end-to-end M4.
Test cũ giả định RAG luôn `NotImplementedError` cần đổi sang cấu hình index
thiếu rõ ràng khi kiểm tra đường lỗi sau khi tích hợp.

## Nạp model trên Windows và bộ nhớ

Model/revision giữ nguyên M1. Trước khi nạp, kiểm SHA-256 weights, tokenizer,
pooling và config; không tải ngầm hoặc thực thi remote code.
Snapshot dùng `BertModel` với `XLMRobertaTokenizer`, rồi mean pooling và Normalize.

Đã quan sát access violation `0xC0000005` trong `torch_cpu.dll`, stack ở
`torch/storage.py:471` khi Transformers đọc tensor từ safetensors bằng mmap,
trước inference. Khóa/số luồng khởi tạo riêng không đủ khắc phục đường này.
Loader cuối dùng safetensors `backend="pread"` cho riêng encoder TV3, không
monkeypatch loader của thành viên khác. API backend được mô tả trong
[Safetensors Torch API](https://huggingface.co/docs/safetensors/api/torch).
[Issue upstream #693](https://github.com/safetensors/safetensors/issues/693)
có triệu chứng tương tự; không coi đó là chứng minh nguyên nhân native trên máy này.

Một lượt test chung còn gặp OOM khi cấp phát bảng embedding tạm 384.056.832 byte.
Loader dựng cấu trúc Bert trên `meta`, rồi nạp state dict CPU qua Transformers;
hai buffer không lưu trong checkpoint (position/token-type IDs) được tạo lại
đúng trên CPU. Kiểm tra mọi parameter/buffer đã materialize trên CPU trước khi
encode. Cách dùng thiết bị này được mô tả trong
[PyTorch meta device](https://docs.pytorch.org/docs/2.11/meta.html).
Test E5 nhỏ chạy trong subprocess để giải phóng toàn bộ runtime trước test TV6.

Số luồng Torch là cấu hình toàn tiến trình: TV3 đặt một lần, mặc định 4, trước
model code; encoder khác trong cùng tiến trình phải dùng cùng số luồng. Người
tích hợp cần phối hợp với Audio/ASR khi dùng chung Torch. Không đặt biến môi
trường bỏ qua xung đột OpenMP. Không sửa vòng đời worker của TV6.

## Chạy lại

Dùng môi trường CPU theo [bàn giao TV3](tv3.md), cài thêm pin M3 trong
[requirements-rag.txt](../../requirements-rag.txt), gồm `safetensors==0.8.0`.
Model cache và bundle M2 phải có sẵn. Đường dẫn tương đối trong config tính từ
repo root, kể cả khi TV6 có working directory khác. Có thể chọn config riêng qua
`VOICERAG_RAG_CONFIG` trước lần retrieve đầu tiên.

```powershell
.\.venv\Scripts\python.exe scripts/build_index.py --config configs/rag.yaml
# Khi thư mục mặc định đã tồn tại, chọn output MỚI; không ghi đè index cũ.
.\.venv\Scripts\python.exe scripts/build_index.py --out artifacts/indexes/corpus_v1-m3-recheck
.\.venv\Scripts\python.exe scripts/benchmark_retrieval.py --check-reload
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts/check_scaffold.py
```

Trên máy đang thiếu RAM/pagefile, lệnh nghiệm thu thực tế dưới đây giữ parent
chỉ nạp tokenizer; **cả hai subprocess model đều đặt `USE_TORCH=1` và chạy E5
thật**. Không bỏ test hoặc tự động retry. Biến môi trường chỉ nằm trong process
của lệnh này, không thay cấu hình hệ thống:

```powershell
.\.venv\Scripts\python.exe -c "import os; os.environ['USE_TORCH']='0'; import pytest; raise SystemExit(pytest.main(['-q','-p','no:cacheprovider','--tb=short']))"
```

Muốn phục vụ index build qua `--out`, cập nhật `index_dir` trong config mới;
script không tự đổi config. Model/config/FAISS version thay đổi cần index mới.
Các test offline dùng synthetic vectors; hai test model/TV6 cần cache/index/
snapshot local và sẽ skip nếu các đầu vào tùy chọn đó chưa được chuẩn bị.
Không dùng kết quả có skip thay cho nghiệm thu thực tế của M3.

## Bằng chứng và giới hạn nghiệm thu

Kết quả test cuối: **63 passed, 0 skipped** trong 29,85 giây với cách tách
runtime nêu trên. `pip check` không phát hiện dependency hỏng; scaffold check
pass. Log: `artifacts/runs/tv3-m3/tests-cpu-isolated.log` và file exit JSON kèm
theo. Lệnh pytest thông thường trên máy đang thiếu RAM từng thất bại do
`DefaultCPUAllocator` và `paging file too small` (1455); log được giữ nguyên,
không coi chúng là các lượt pass. Người tích hợp vẫn cần bảo đảm RAM/pagefile
cho toàn pipeline.

Hai build lecture cuối cho mapping/vector bytes và index identity giống
nhau; timestamp build được loại khỏi fingerprint. Toàn bộ vector còn giống từng
byte với baseline mmap trước thay loader. Mapping SHA-256:
`378972b55e30494ee7a5243dc95700ad96ac46fadca13eff1bb688afb6407abd`;
FAISS SHA-256:
`c2abb7da33d84549b7876971f82f73611748e069e70613960c5726cfde46a944`.
Bằng chứng: `artifacts/runs/tv3-m3/reproducibility-final.json`.

Probe cuối `probe-20261213T095713472746Z/report.json`: 10 câu development,
top-5, 5 lượt warm/câu (50 calls), 0 lỗi. Reload bằng service độc lập giữ đúng
ID và score trong sai số tuyệt đối `1e-5`; so với baseline trước thay loader,
10 thứ hạng top-5 và score cũng giống hoàn toàn.

| Phép đo CPU | Kết quả quan sát |
|---|---:|
| Cold retrieve, gồm kiểm hash/nạp model/index | 8.974,05 ms |
| Warm p50 / p95, 50 calls | 15,27 / 18,80 ms |
| RSS đỉnh lấy mẫu trong probe chính | 1.132,43 MiB |
| Build 660 vector, lần 1 / rebuild | 39,027 / 39,146 giây |
| RSS đỉnh build lần 1 / rebuild | 1.279,86 / 1.278,92 MiB |
| Reload chỉ mục sau build lần 1 / rebuild | 46,94 / 50,61 ms |

RSS probe kết thúc trước phần reload service độc lập. Cold là process mới với
model đã có local; không gồm download, không xóa cache OS. Số đo thay đổi theo
tải máy, không phải SLO hoặc latency toàn pipeline.

Đã qua 6 cold-worker subprocess với `pread` trước tối ưu meta, thêm 3 subprocess
với loader cuối và bài boundary trong suite cuối. Bằng chứng phiên bản cuối:
`worker-meta-final-stress/summary.json`, cả 3 pass. Đây là kiểm chứng có giới hạn
trên máy hiện tại, không chứng minh mọi nguyên nhân native upstream đã được sửa.

Fixture nhỏ dùng 4 chunk/3
query có evidence tự soạn từ M1 cùng 1 query ngoài miền, không trộn vào lecture
hay gold chính thức. Có thêm build PDF pilot 3 tài liệu/9 chunk local.
10 câu trong `tests/fixtures/rag_m3/probes.jsonl` chỉ là development probes để
đo runtime và reload, chưa phải QA được duyệt hoặc split chính thức.

Raw index, mapping có text, model cache, nguồn PDF và log chi tiết giữ local,
gitignored. Các lần thử lỗi vẫn được giữ để truy vết. Git chỉ chứa mã, test tổng
hợp, config và báo cáo. Các phép đo là quan sát trên Windows x64/Python 3.11.15/
Torch 2.11.0+cpu; RSS lấy mẫu 50 ms của một process, không phải đỉnh OS chính xác,
VRAM hoặc RAM toàn pipeline. Không chứng nhận mọi môi trường Windows/WSL.

M4 còn cần chạy sau khi người tích hợp ghép TV3 vào TV6 và chuẩn bị các model
thật khác. Corpus/gold chưa freeze; 112 trang ít body text, hình/công thức và
glyph cần review theo [M2](tv3-m2.md). Chưa có Recall@5/MRR@10 chính thức hoặc
ngưỡng no-evidence đã hiệu chỉnh; không có reviewer con người nghiệm thu.

M3 đạt gate kỹ thuật trong phạm vi branch TV3 với môi trường/lệnh nghiệm thu
đã ghi rõ. Tóm tắt nguồn, hash và evidence nằm ở
`artifacts/runs/tv3-m3/validation-final.json`; chưa phải xác nhận merge/review của TV6.
