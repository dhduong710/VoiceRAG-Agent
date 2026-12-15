# Kế hoạch thực hiện TTS và trải nghiệm giọng nói

Mục tiêu của TV5 là nhận câu trả lời dạng văn bản từ TV4, tạo WAV tiếng Việt
phát được và cung cấp kết quả có số đo để TV6 kết nối vào ứng dụng chung.
Code hiện có phục vụ chạy độc lập và bàn giao giao diện tích hợp.
Phần nối vào hệ thống của nhóm và đánh giá bằng người nghe cần thực hiện cùng nhóm.

Kế hoạch bám vai trò TV5 trong tài liệu Project Description mục 11 và phần dữ liệu
TTS trong Data Plan mục 1, 12. Các tuần là mốc tham khảo của dự án.
Số câu thử và cách chia buổi dưới đây là đề xuất triển khai, không phải yêu cầu cứng.

## Phạm vi và code đã chuẩn bị

| Việc | Nơi triển khai | Kết quả có thể kiểm tra |
| --- | --- | --- |
| Chọn và tải voice có phiên bản cố định | `src/voicerag/tts/voices.py` | Model, config, model card và manifest SHA-256 |
| Gọi neural TTS trên local | `src/voicerag/tts/engine.py` | Nạp voice khi cần và tạo WAV theo format native |
| Chuẩn hóa lời đọc | `src/voicerag/tts/normalize.py` | Chuỗi đã xử lý và các đoạn đọc không mất từ |
| Text thành WAV và xử lý lỗi | `src/voicerag/tts/service.py` | Kết quả có audio ID, thời lượng, phiên bản và latency |
| Chạy từ terminal | `src/voicerag/tts/cli.py` | Normalize, synthesize, benchmark và serve |
| HTTP adapter và trang demo local | `src/voicerag/tts/api.py`, `src/voicerag/tts/web/index.html` | Endpoint tổng hợp, lấy audio và giao diện thử |
| Đo lường và chuẩn bị chấm nghe | `src/voicerag/tts/evaluation.py` | CSV từng lần chạy, summary và listening sheet |
| Bộ câu thử | `data/tts/reference_scripts.csv` | 30 câu có ID và hướng dẫn cách đọc |

Cấu hình triển khai hiện tại dùng Piper `1.8.0`, voice `vi_VN-vais1000-medium`
revision `v1.0.0`, WAV native 22.050 Hz. Phiên bản thực tế vẫn cần ghi theo
metadata của mỗi lần chạy; khoảng dependency trong `pyproject.toml` không phải lockfile.
Chưa có điểm MOS do người nghe chấm và chưa có xác nhận tích hợp với ứng dụng nhóm.

## Lộ trình tám tuần

| Tuần | Công việc TV5 | Bằng chứng bàn giao |
| --- | --- | --- |
| W1 | Kiểm tra cài đặt, giọng tiếng Việt, format audio và máy local | Voice/config manifest; vài WAV mẫu; quyết định engine |
| W2 | Chạy module độc lập, chốt input/output và lỗi | Lệnh text → WAV; test pass; ví dụ JSON thành công và lỗi |
| W3 | Hoàn thiện normalizer, từ điển và bộ câu thử dev | Quy tắc có test; danh sách từ đọc sai; WAV trước/sau |
| W4 | Nối TV4 → TTS → TV6 và kiểm tra phát/stop/replay | Một lượt hoàn chỉnh trên app nhóm; log stage; review interface |
| W5 | Đóng băng cấu hình đầu, đo dev và thiết lập protocol nghe | CSV latency; môi trường chạy; rubric và danh sách người chấm |
| W6 | So cấu hình tốc độ hoặc cleanup trên dev nếu có thể | Bảng so cùng câu và thiết bị; lý do chọn cấu hình |
| W7 | Chạy test sau khi chốt cấu hình, nghe và phân tích lỗi | Test summary; listening sheets thật; lỗi phát âm và ngắt nghỉ |
| W8 | Chạy lại từ đầu, viết báo cáo và tập demo | Hướng dẫn tái lập; kết quả; hạn chế; WAV demo dự phòng |

W1–W4 ưu tiên chức năng ổn định; W5–W8 ưu tiên đánh giá và hoàn thiện trải nghiệm.
So sánh ít nhất hai cấu hình là việc làm nếu có thể theo tài liệu dự án.
Streaming và ngắt quá trình sinh là phần nâng cao; MVP có thể đợi đủ câu rồi tạo WAV.

## Ba buổi đầu có thể thực hiện ngay

### Buổi một Cài và chạy một câu

1. Tạo môi trường Python, cài project và tải voice theo hướng dẫn chạy của repo.
2. Chạy `python -m voicerag.tts normalize --text "Độ chính xác đạt 90%."` để xem lời đọc.
3. Chạy `python -m voicerag.tts synthesize --text "Xin chào, tôi là trợ lý của bạn."`.
4. Mở WAV, ghi voice/version/sample rate và một nhận xét nghe thực tế.

Đầu ra buổi một: một WAV phát được và hiểu text đi qua những bước nào.
Không cần học cách huấn luyện mô hình để hoàn thành buổi này.

### Buổi hai Kiểm tra lỗi và cách đọc

1. Chạy bộ test của repo và đọc các test của normalizer, service, evaluation.
2. Thử câu rỗng, một câu có phần trăm, một câu có thuật ngữ và một câu dài.
3. Đối chiếu raw text, normalized text và WAV; ghi từ đọc sai thay vì đoán đã đúng.
4. Chọn các câu dev cần nghe kỹ; chưa dùng test để điều chỉnh quy tắc.

Đầu ra buổi hai: bảng lỗi nhỏ có câu gốc, kết quả nghe và hướng sửa dự kiến.
Cách đọc số tiền, ngày tháng hoặc công thức mơ hồ cần thống nhất thêm với nhóm.

### Buổi ba Đo và chuẩn bị bàn giao

1. Chạy `python -m voicerag.tts benchmark --split dev --output-dir artifacts/runs/tts-dev-v1`.
2. Xem `tts_eval.csv`, `summary.json`, `listening_sheet.csv` và mở vài WAV.
3. Chạy API bằng `python -m voicerag.tts serve`; thử trang local và một request mẫu.
4. Gửi TV4/TV6 ví dụ request, response, mã lỗi và những quyết định còn cần thống nhất.

Đầu ra buổi ba: một gói bàn giao module có thể chạy độc lập, không gọi đó là đã tích hợp.
Mỗi cấu hình benchmark dùng thư mục mới để giữ kết quả đối chiếu.

## Những việc cần làm cùng các thành viên

| Người | Đầu vào hoặc quyết định cần nhận | TV5 cung cấp lại |
| --- | --- | --- |
| TV4 LLM | Answer text mẫu; giới hạn độ dài; cách tách citations khỏi lời đọc | Những dạng text đọc khó; quy tắc normalizer; yêu cầu bản lời nói |
| TV6 Integration | Nối API, playback, stop/replay, request ID, timeout và log stage | Request/response; audio URL; mã lỗi; latency; demo local |
| TV1 Audio | Quy ước WAV, channel, sample rate và môi trường phát | Format native của voice; thời lượng và audio mẫu |
| TV3 RAG | Danh sách thuật ngữ và cách gọi tên tài liệu | Các thuật ngữ phát âm sai để cùng kiểm tra |
| Người nghe | Thời gian nghe, thiết bị và mã người chấm | WAV, listening sheet, hướng dẫn chấm thống nhất |

TV5 không tự đổi answer hoặc xóa bằng chứng để che lỗi của module khác.
TV4 nên trả citations riêng cho UI và một answer text phù hợp để đọc.
Với timeout, TV6 cần quyết định thông báo và fallback; API hiện tạo WAV đồng bộ.
Việc đóng kết nối hoặc dừng playback không bảo đảm model ngừng tổng hợp.

## Đánh giá không lẫn với tinh chỉnh

Bộ khởi đầu có 24 câu dev và sáu câu test, mỗi nhóm có câu đại diện.
Dùng dev để sửa normalizer, thử `length_scale` và chọn quy tắc đọc.
Chỉ chạy `--split test` sau khi đã chốt cấu hình và lưu phiên bản code.
Nếu sửa tiếp sau khi thấy lỗi test, ghi rõ đây là vòng phát triển tiếp theo;
không dùng chính kết quả đó để tuyên bố một đánh giá độc lập chưa từng xem.

Benchmark ghi mọi lần lỗi vào mẫu số; điểm người nghe vẫn để trống đến khi chấm thật.
Đọc số lần thành công, thất bại, môi trường, cold/warm, p50/p95 và RTF cùng nhau.
Lặp nhiều lần một câu giúp đo hiệu năng; không làm tăng số câu độc lập.
Sáu câu test chỉ cho bằng chứng ban đầu, cần nêu hạn chế trong báo cáo.
Quy trình nghe chi tiết nằm trong `docs/LISTENING_RUBRIC.md`.

## Checklist nghiệm thu

- [ ] Câu trả lời tiếng Việt thành WAV mở và phát được trên máy demo.
- [ ] Input rỗng, sai kiểu, quá dài hoặc lỗi model trả lỗi rõ; ứng dụng không crash.
- [ ] Có test cho chuẩn hóa, tách đoạn, service và benchmark; chạy lại được.
- [ ] Có sample WAVs, pronunciation test set và quy tắc chuẩn hóa có tài liệu.
- [ ] Có bảng latency, phiên bản engine/voice, thiết bị và danh sách lỗi phát âm.
- [ ] Có listening rubric; số người/câu/lượt chấm được ghi khi có đánh giá thật.
- [ ] TV6 đã thử request, lấy audio, playback, stop/replay và log trong app nhóm.
- [ ] TV4 đã review text/citations; TV1 xác nhận format audio dùng được.
- [ ] Một thành viên khác review module và hướng dẫn chạy từ môi trường mới.
- [ ] Có đoạn báo cáo kỹ thuật, hạn chế và WAV demo dự phòng.

Hai tiêu chí gốc của vai trò TV5 là WAV phát được và xử lý tiếng Việt/ký hiệu/input
lỗi không crash. Các mục còn lại cụ thể hóa bàn giao và Definition of Done của nhóm.
Tài liệu dự án chưa đặt ngưỡng MOS hoặc latency bắt buộc; nhóm cần thống nhất trước khi chấm.

## Cách báo cáo trong buổi họp

“Em phụ trách chuyển câu trả lời của LLM thành giọng nói tiếng Việt.
Em đã chuẩn bị code chạy độc lập, chuẩn hóa lời đọc, API và bộ câu benchmark.
Em sẽ gửi request/response mẫu cho bạn tích hợp và danh sách text cần thống nhất.
Phần tiếp theo là nối vào app nhóm, kiểm tra playback và nhờ người nghe chấm;
hiện em chưa báo MOS hoặc xem module là đã tích hợp hoàn chỉnh.”

Khi có kết quả chạy thực tế, bổ sung số đo và ví dụ lỗi vào báo cáo này.
Không điền các số đẹp dự kiến vào chỗ dành cho kết quả thí nghiệm.
