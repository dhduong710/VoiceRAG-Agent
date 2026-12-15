# TV3 M2 - Ingest, chunking và corpus lecture ứng viên

Ngày thực hiện: 13/12/2026. Branch `feature/tv3-rag`, nền M1 `5f5ff1d`.
Phạm vi: xử lý nguồn, chunk, provenance, audit và kiểm tra liên kết gold được cung
cấp. Retrieval/FAISS production thuộc M3; người khác phụ trách gộp TV6.

## Kết quả hiện tại

Đã nhận ZIP lecture `DL-20261213T042453Z-1-001.zip` do người dùng chỉ định dùng
cho công việc TV3. ZIP SHA-256:
`0cc92064b2d487f24f1d1a533a5e9612c6703d46f708f94cc226a2e761740df0`.
Đã giải nén 15 file: 11 PDF và 4 notebook. Chỉ PDF được chọn làm nguồn;
không thực thi notebook hoặc chỉ dẫn nằm trong tài liệu.

| Nguồn | Trang PDF vật lý | Chunk |
|---|---:|---:|
| L1 Intro to Deep Learning | 79 | 79 |
| L2 ConvNet | 57 | 59 |
| L4 Training neural networks | 46 | 46 |
| L5 Training neural networks part 2 | 70 | 70 |
| L6 Hardware/software | 64 | 64 |
| L7 Object detection | 61 | 61 |
| L8 RNN | 61 | 61 |
| L9 NMT | 58 | 58 |
| L10 Semantic segmentation | 48 | 48 |
| L11 NLP word embeddings | 51 | 51 |
| L12 Generative models | 63 | 63 |
| Tổng | 658 | 660 |

Corpus ID dự kiến `corpus_v1`, trạng thái **candidate_not_frozen**. Fingerprint:
`c6f1a207af795948bd95db57acfe7817191f8b7b7d0d9cf72cf5a0f644f5c475`.
ID duy nhất, liên kết document/page/hash hợp lệ, 0 chunk rỗng; tối đa 345 token
trên ngân sách 350 gồm prefix/special tokens. Không có trang hoàn toàn rỗng text
layer, nhưng điều này không có nghĩa mọi nội dung hình ảnh đã được trích xuất.

## File local để bàn giao qua kênh dữ liệu riêng

```text
data/sources/source_registry.csv
data/sources/dl_archive_manifest.json
data/corpus/raw_docs/dl_20261213/DL/            # PDF gốc và notebook, gitignored
data/corpus/builds/corpus_v1-m2-candidate/
  manifest.json
  sources/source_registry.csv                 # registry kèm doc_id/hash đã tính
  corpus/documents.jsonl
  corpus/pages.jsonl                          # raw_text và text đã chuẩn hóa
  corpus/chunks.jsonl
  audits/page_audit.csv
  audits/chunk_review.csv                     # 20 mẫu phủ đủ 11 nguồn
```

Bundle là một data root độc lập. Đường dẫn con `sources/`, `corpus/`, `audits/`
khớp cấu trúc dữ liệu nhóm. Không ghi đè các file corpus chuẩn hoặc tự thay data
root của TV6 trước khi review/freeze. M3 có thể nhận trực tiếp đường dẫn bundle
này; khi phát hành, người tích hợp chốt đường dẫn/copy dữ liệu đã review.

PDF, extracted text, registry, audit có nội dung lecture và ảnh render giữ local,
gitignored. Git chỉ chứa mã, test tổng hợp và báo cáo không chép nội dung lecture.
Quyền `user_authorized_internal_use` ghi nhận chỉ định của người dùng, không phải
xác nhận quyền tái phân phối công khai hoặc phê duyệt gold.

## Cách chạy lại

Môi trường CPU/pins theo [M1](tv3.md). Tokenizer E5 revision
`614241f622f53c4eeff9890bdc4f31cfecc418b3` phải có trong cache M1; M2 chỉ đọc
local tokenizer, không tải ngầm, không chạy embedding hay chiếm GPU.

```powershell
.\.venv\Scripts\python.exe scripts/prepare_corpus.py `
  --registry data/sources/source_registry.csv `
  --source-dir data/corpus/raw_docs/dl_20261213 `
  --out data/corpus/builds/corpus_v1-new-build `
  --scope official --corpus-id corpus_v1

.\.venv\Scripts\python.exe scripts/validate_corpus.py `
  --corpus-dir data/corpus/builds/corpus_v1-new-build `
  --source-dir data/corpus/raw_docs/dl_20261213

# Khi TV4 phát hành QA chuẩn: chỉ kiểm tra tham chiếu, không tự duyệt nội dung gold.
.\.venv\Scripts\python.exe scripts/validate_corpus.py `
  --corpus-dir data/corpus/builds/corpus_v1-new-build `
  --source-dir data/corpus/raw_docs/dl_20261213 `
  --questions data/qa/questions.jsonl
```

Chọn `--out` chưa tồn tại. Build xuất bundle hoàn chỉnh qua rename; không ghi đè
run hoặc corpus cũ. Nếu ghi file lỗi, thư mục `.building` có thể được giữ để chẩn
đoán; không dùng nó như bundle hoàn chỉnh. Corpus fingerprint không chứa timestamp
hay output path; cùng nguồn/config/phiên bản thư viện cho cùng dữ liệu và mapping.

Registry UTF-8 CSV cần:
`source_id,relative_path,title,document_version,permission,status`.
`source_hash` tùy chọn để kiểm tra SHA-256 nguồn đã chốt. `status=approved` mới
được ingest; đường dẫn phải nằm trong `--source-dir`, chỉ nhận PDF hoặc UTF-8 TXT.
TXT dùng form-feed làm ranh giới trang khai báo; không gọi đó là trang PDF.

## Quy tắc xử lý và định danh

- `source_hash` là SHA-256 **bytes file gốc**, khớp validator TV4. `text_hash` là
  hash riêng của text chuẩn hóa. Không tái sử dụng hash page-JSON của fixture M1.
- `doc_id` phụ thuộc source ID, document version và hash file. Chunk ID gồm doc,
  trang, policy/tokenizer revision, thứ tự và hash text. Đổi nguồn hoặc chunk
  policy làm thay ID liên quan; sau khi gold đã khóa phải version/gán nhãn lại.
- Giữ raw text từng trang, NFC và khoảng trắng ngang; không tự xóa công thức,
  code, thuật ngữ hoặc footer mặc định. Corpus lecture hiện không strip margins.
- `--strip-repeated-margins` là tùy chọn: PDF chỉ dùng vị trí lề trên/dưới 5%,
  text một dòng, transform đơn giản, trang không xoay/crop khác. Cần lặp ít nhất
  3 trang và 70% tài liệu; không xóa nếu cùng dòng còn xuất hiện trong body.
  Raw text và log dòng bị bỏ luôn giữ lại. TXT dùng convention dòng đầu/cuối.
- Chunk ở đúng một trang; ưu tiên ranh giới đoạn/câu/dòng gần cuối cửa sổ.
  Ngân sách đo lại bằng tokenizer thật với `passage: `, special tokens, không
  truncation. Overlap mục tiêu 60 content tokens; điều chỉnh ở biên Unicode để
  bảo toàn ký tự và luôn tiến lên. Validator kiểm tra không bỏ sót text khác
  whitespace giữa các chunk và phần cuối trang.
- Heading bỏ qua dòng lặp phổ biến và số trang; vẫn gắn `heuristic_unverified`.
  Heading không thay cho nguồn/trang và cần review nếu dùng trong QA.
- Cờ ít text thân bài dựa trên dòng lặp >=65% tài liệu và <25 ký tự chữ còn lại.
  Đây là gợi ý review, có thể gồm cả slide chỉ có tiêu đề. Không tự xóa trang.

## Audit nội dung thật và giới hạn

Đã đối chiếu trực quan 20 chunk với 20 trang PDF gốc, phủ đủ 11 nguồn; thêm 7
trang có body text yếu. Review do Codex AI thực hiện, không phải cross-review độc
lập của thành viên nhóm. Cả 20/20 mapping nguồn/trang đúng. Trong mẫu: 6 trang có
text layer khớp nội dung text thấy được, 2 trang cần kiểm tra layout công thức,
12 trang có nội dung trong ảnh chưa được biểu diễn đầy đủ bằng text layer.

Các cờ toàn corpus (có thể chồng lấn):

| Cờ | Số trang |
|---|---:|
| pdf_layout_unverified | 658 |
| low_body_text_candidate | 112 |
| margin_geometry_unverified | 53 |
| formula_requires_review | 100 |
| private_use_glyphs_require_review | 27 |
| possible_table_or_columns | 26 |
| sparse_text | 2 |

Không diễn giải 112 trang là 112 trang scan bị lỗi. Mẫu thực có cả trang tiêu đề
hợp lệ và trang chứa bảng/code/sơ đồ dưới dạng ảnh. Đã xác nhận bằng ảnh 7 trang
có body không nằm trong text layer: L1 p19, L4 p4, L5 p50/p62, L7 p58/p60/p61.
OCR hoặc annotation/visual evidence cần xử lý riêng trước khi dùng phần nội dung
đó làm gold. Chưa chạy OCR, không dùng AI tự bổ sung nội dung vào corpus.

Lưu ý mapping: `L2_ConvNet_en.pdf` trang đầu ghi Lesson 3; giữ nguyên tên/hash và
source ID `dl_l02`. PDF page 34 của L1 in số 35; L8 page 48 in 49; L10 page 44 in
45; L12 page 58 in 61. `page_start/page_end` luôn là trang PDF vật lý 1-based.

## Test và bằng chứng

**28 tests passed** trên branch TV3 với `.venv` M1 + ReportLab 5.0.0 để tạo
pilot PDF. Test M2 cần `requirements-rag.txt`; môi trường chỉ có pytest sẽ skip
module test M2 thay vì tải model. Test tokenizer thật chỉ dùng cache local.

Test bao gồm PDF/text, hash raw, NFC, margin/footer vẽ trước body, scan/blank,
độ phủ chunk, tokenizer thật, build lại, không overwrite, checksum hỏng, source
thay đổi, gold lạ/sai corpus, registry mâu thuẫn và synthetic/official separation.
Test tích hợp gọi **aligner TV4 thật từ snapshot đã nhận**, chứng minh match theo
raw hash + trang và vẫn trả `candidate_only`, `gold_approved=0`.

Raw evidence local:

```text
artifacts/runs/tv3-m2/tests-final.log
artifacts/runs/tv3-m2/lecture-evidence.json
artifacts/runs/tv3-m2/lecture-visual-review.json
artifacts/runs/tv3-m2/reproducibility.json
artifacts/runs/tv3-m2/lecture-candidate-validate.log
runtime/tv3-m2/lecture-review/                  # ảnh và text mẫu riêng tư
```

Nguồn pilot tổng hợp, các build trước sửa margin/quality flags và các lần thử
được giữ riêng trong runtime/artifacts; không dùng làm nghiệm thu lecture corpus.
Pilot có thể tái tạo bằng `requirements-rag-dev.txt` và
`scripts/create_rag_m2_pilot.py --out <new-dir> --font <Vietnamese-TTF>`; build với
`--scope pilot --corpus-id pilot_*`. Không trộn pilot vào `corpus_v1`.

## Gate còn mở

M2 code/technical validation và corpus ứng viên đã có. Chưa nhận QA/gold chính
thức từ TV4 nên không thể khẳng định 100% gold ID hợp lệ hoặc hoàn thành semantic
cross-review. `--questions` kiểm tra tham chiếu, không biến page-overlap thành
gold. TV6 yêu cầu QA `source_version == corpus_id`; document version có trường
riêng. Cần TV4 duyệt evidence trên text hoặc xử lý nội dung ảnh/OCR tương ứng,
chốt corpus hash và gold/split trước khi freeze. Không tuyên bố M2 đã nghiệm thu
đầy đủ hoặc bắt đầu đánh giá B0-B2 từ corpus ứng viên này.
