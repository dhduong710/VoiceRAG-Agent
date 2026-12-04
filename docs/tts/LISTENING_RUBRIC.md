# Đánh giá nghe cho TTS tiếng Việt

Bộ thử gồm 30 câu có nội dung thực, chia thành sáu nhóm: số, ký hiệu, chữ viết tắt, thuật ngữ, trích dẫn và câu dài. Có 24 câu `dev` để phát triển và sáu câu `test` dành cho đánh giá sau khi chốt cấu hình. Đây là quy mô khởi đầu do nhóm triển khai đề xuất, không phải số lượng bắt buộc trong tài liệu dự án. Sáu câu test chỉ cho bằng chứng thăm dò, chưa đủ để kết luận tổng quát.

`expected_reading` là hướng dẫn kiểm tra ý nghĩa và cách đọc, không phải bản phiên âm chuẩn dùng để tính độ chính xác tự động. Với thuật ngữ và chữ viết tắt, thống nhất từ điển phát âm trước buổi chấm. Cách đọc khác vẫn chấp nhận được nếu người nghe hiểu đúng và quy ước được áp dụng nhất quán.

## Chuẩn bị

1. Chốt engine, giọng, phiên bản, tốc độ, quy tắc chuẩn hóa và thiết bị chạy trước khi đánh giá test. Dùng `split="dev"` khi tinh chỉnh; chỉ dùng `split="test"` để đánh giá sau khi đã chốt cấu hình. Hàm benchmark hỗ trợ `split=None` để đánh giá mọi dòng có text hợp lệ; CLI mặc định chọn dev. Không điều chỉnh chuẩn hóa hoặc tốc độ dựa trên điểm test rồi báo cùng bộ test như một đánh giá độc lập.
2. Chạy mỗi cấu hình vào một thư mục kết quả riêng. Benchmark tạo `tts_eval.csv`, `summary.json` và `listening_sheet.csv`; các trường điểm người nghe để trống.
3. Ghi mã người chấm giả danh, ngày chấm, thiết bị nghe và mức âm lượng. Nếu so sánh cấu hình, dùng cùng câu thử, cùng điều kiện nghe và đổi thứ tự phát để giảm ảnh hưởng của thứ tự. Không hiển thị tên cấu hình nếu tổ chức được chấm mù.
4. Mở WAV thật trước khi chấm. Mỗi người điền bản sao riêng của listening sheet. Không chấm các dòng tổng hợp thất bại hoặc không có âm thanh phát được; chúng vẫn được giữ là lỗi trong `tts_eval.csv`.
5. Nếu benchmark lặp lại một câu nhiều lần, các lần lặp chỉ giúp quan sát hiệu năng. Không coi chúng là các câu độc lập hoặc nhiều người nghe khác nhau. Đánh giá chất lượng có thể chọn một WAV cho mỗi câu và cấu hình, ghi rõ lần lặp được chọn.

## Độ dễ hiểu

Chấm `intelligibility_score` theo khả năng nghe đúng nội dung. Chú ý số, phủ định, điều kiện, thuật ngữ và từ bị mất ở chỗ nối đoạn.

| Điểm | Mô tả |
| --- | --- |
| 1 | Không hiểu được phần lớn nội dung hoặc hiểu sai ý chính. |
| 2 | Chỉ hiểu được một phần; nhiều lỗi buộc phải đoán. |
| 3 | Hiểu được ý chính nhưng có từ hoặc cụm từ khó nghe, cần nghe lại. |
| 4 | Hiểu gần như toàn bộ; có lỗi nhỏ không làm đổi ý chính. |
| 5 | Nội dung rõ ràng, hiểu ngay, không cần đoán từ hoặc nghe lại. |

## Độ tự nhiên

Chấm `naturalness_score` riêng về nhịp, ngắt nghỉ, ngữ điệu và cảm giác giọng nói. Giọng đọc dễ hiểu vẫn có thể thiếu tự nhiên.

| Điểm | Mô tả |
| --- | --- |
| 1 | Rất thiếu tự nhiên; nhịp hoặc ngắt nghỉ gây khó chịu rõ rệt. |
| 2 | Máy móc rõ; thường xuyên ngắt sai hoặc kéo dài bất thường. |
| 3 | Chấp nhận được nhưng vẫn dễ nhận ra nhịp hoặc ngữ điệu chưa tự nhiên. |
| 4 | Khá tự nhiên; chỉ còn một vài điểm ngắt hoặc ngữ điệu chưa phù hợp. |
| 5 | Rất tự nhiên và phù hợp với nội dung câu. |

## Ghi lỗi và tổng hợp

Trong `pronunciation_errors`, ghi từ gốc, phần nghe được và vị trí hoặc mốc thời gian nếu có. Ví dụ: `125.000 → nghe như 125; khoảng 1,2 giây`. Dùng `comments` để ghi cắt mất từ, khoảng lặng dài, nối đoạn, citation đọc thừa hoặc âm lượng bất thường. Không sửa WAV hoặc đổi cấu hình trong lúc chấm test.

Báo số câu phát thành công/thất bại, số câu độc lập, số người chấm và số lượt chấm thực tế. Chỉ tổng hợp điểm từ ô đã được người nghe điền; ô trống là chưa chấm, không phải điểm 0. Báo riêng từng tiêu chí và từng nhóm câu khi có đủ dữ liệu. Nếu chỉ một người chấm, gọi đây là đánh giá nghe của một người và nêu hạn chế đó. Không biến điểm trung bình của bộ nhỏ thành cam kết chất lượng.

Benchmark tự động báo p50/p95 `processing_ms`, `synthesis_ms` và RTF trên các lần thành công; lỗi vẫn tính vào tổng số lần chạy và tỉ lệ thành công. `attempt_elapsed_ms` là thời gian bao ngoài lời gọi service, kể cả lần lỗi. Trong service này, `rtf = processing_ms / audio_duration_ms`, gồm chuẩn hóa, chờ khóa/nạp model nếu có và xử lý tệp; `synthesis_ms` được ghi riêng cho lời gọi engine. RTF không dùng thời gian playback và không phải độ trễ toàn hệ thống. Các percentile dùng nội suy tuyến tính; số liệu chung giữ lần cold đầu tiên. Khi so hiệu năng, xem trạng thái model và số liệu warm riêng, ghi rõ cách warm-up và dùng cùng cách cho các cấu hình. Chưa có ngưỡng điểm hoặc latency bắt buộc do tài liệu dự án quy định.
