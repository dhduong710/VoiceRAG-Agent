# Kiến thức nền để hiểu module TTS

TTS là Text-to-Speech: nhận văn bản và tạo âm thanh lời nói.
Trong VoiceRAG-Agent, TV4 tạo câu trả lời; TV5 đọc câu đó thành tiếng;
TV6 kết nối các bước và cho người dùng nghe. TTS không tìm tài liệu hay viết đáp án.

## Mô hình pretrained và inference

Pretrained nghĩa là mô hình đã được huấn luyện trước trên một tập dữ liệu.
Nhóm tải bộ trọng số để sử dụng, không bắt đầu học giọng từ số không.
Inference là chạy mô hình đã có để tạo kết quả cho đầu vào mới.
Ví dụ: đưa “Xin chào” vào model và nhận các mẫu âm thanh tạo thành câu nói.

Trong code, `src/voicerag/tts/voices.py` quản lý việc tải voice và kiểm tra checksum;
`src/voicerag/tts/engine.py` nạp model rồi gọi tổng hợp. Model được nạp khi cần lần đầu
và có thể tái sử dụng cho các câu sau trong cùng service.
Cấu hình triển khai hiện tại là Piper `1.8.0`, voice `vi_VN-vais1000-medium`
revision `v1.0.0`. Thông tin phiên bản và manifest giúp chạy lại đúng cấu hình.

Model có sẵn vẫn có thể đọc sai tên riêng, thuật ngữ hoặc ngắt câu thiếu tự nhiên.
Vì vậy, phần việc của TV5 vẫn gồm chuẩn bị text, xử lý lỗi và nghe thử.
Đồ án này không yêu cầu TV5 huấn luyện lại TTS.

## Phoneme là gì

Chữ viết và âm đọc liên quan với nhau nhưng không phải một thứ.
Phoneme, thường gọi là âm vị, là đơn vị âm thanh giúp phân biệt các từ trong ngôn ngữ.
Một bước phonemizer chuyển chữ thành cách biểu diễn âm đọc để mô hình sử dụng.
Piper xử lý phần phonemization bên trong engine; TV5 không cần tự viết bộ này.

Điều cần hiểu là thay chữ đầu vào có thể làm đổi âm đọc.
Chữ viết tắt tiếng Anh, tên mô hình và dấu tiếng Việt cần được nghe trong ngữ cảnh,
không chỉ kiểm tra rằng chuỗi văn bản trông có vẻ đúng.

## Normalizer chuẩn bị lời đọc

Normalizer là bộ quy tắc chuyển cách viết thành dạng dễ đọc bằng tiếng nói.
Ví dụ, `90%` có thể thành “chín mươi phần trăm”.
Một marker nguồn hiển thị tốt trên UI có thể gây dài dòng khi đọc thành tiếng.
Đó là lý do text dùng để hiển thị và text dùng để nói có thể khác nhau.

`src/voicerag/tts/normalize.py` xử lý Unicode, khoảng trắng, một số dạng số,
chữ viết tắt được định nghĩa và citation theo ngữ cảnh có giới hạn.
Nó không hiểu chắc chắn mọi công thức, ngày tháng, mã hoặc ký hiệu.
Các quy tắc và trường hợp được giữ nguyên nằm trong `docs/NORMALIZATION.md`.

Ví dụ, `0012` có thể là mã và `1.000` có thể có nhiều cách hiểu.
Thay tự động mọi con số bằng một cách đọc có thể làm sai thông tin.
Normalizer hiện ưu tiên quy tắc hẹp có test và bảo vệ các vùng dễ nhầm.
Các câu trong bộ thử có thể bộc lộ những cách đọc chưa được hỗ trợ đầy đủ.

Giữ raw text ở nơi gọi hoặc log đánh giá, cùng với normalized text.
Trong `tts_eval.csv`, cột `text` giữ câu đầu vào và `normalized_text` giữ lời đọc.
Đối chiếu hai cột giúp tìm nguyên nhân: sai ở quy tắc hay sai ở voice.
Không dùng normalizer để tự sửa câu trả lời chuyên môn hoặc bỏ từ phủ định.
TV4 nên cung cấp citations riêng và answer text đã chọn lọc để đọc.

## WAV và sample rate

WAV là định dạng tệp có thông tin mô tả âm thanh và dữ liệu các mẫu âm.
Sample rate là số mẫu trong một giây, không phải điểm chất lượng của giọng đọc.
Voice đang dùng có native sample rate 22.050 Hz, tức 22.050 mẫu mỗi giây.
Engine giữ format của voice; service đọc WAV để kiểm tra và lấy thời lượng.

Audio đầu vào ASR của nhóm có thể chuẩn hóa về mono 16.000 Hz.
Điều đó không làm mọi audio đầu ra TTS phải dùng 16.000 Hz.
TV1 và TV6 cần thống nhất bộ phát có nhận WAV native hay cần resample.
Nếu resample, phải chuyển dữ liệu mẫu thật, không chỉ đổi con số trong header;
đổi header đơn thuần có thể làm sai tốc độ và cao độ khi phát.

Thời lượng audio bằng số frame chia sample rate.
Ví dụ, 220.500 frame ở 22.050 Hz tương ứng mười giây audio với một kênh.
`audio_duration_ms` mô tả độ dài lời nói, không phải thời gian máy tính tạo nó.

## Chia đoạn trước khi tổng hợp

Câu trả lời dài được tách thành các đoạn nhỏ để engine xử lý thuận tiện.
`split_text` ưu tiên điểm kết thúc câu, dấu ngắt rồi mới đến khoảng trắng.
Giới hạn khởi đầu trong code là 350 ký tự mỗi đoạn, có kiểm tra đầu vào.
Đây là lựa chọn của ứng dụng, chưa phải giá trị tối ưu được chứng minh cho mọi voice.

Mục tiêu quan trọng là giữ đủ từ và thứ tự, tránh cắt giữa số hoặc token.
Engine tổng hợp các đoạn theo thứ tự và ghi vào một WAV cùng format.
Nối đúng dữ liệu chưa bảo đảm chỗ chuyển đoạn nghe tự nhiên; vẫn cần nghe thử.
`segments_count` cho biết số đoạn văn bản đã được tổng hợp.

## Đồng bộ và streaming

Luồng hiện tại là nhận đủ text, tạo xong WAV rồi trả kết quả cho người gọi.
Đây là tổng hợp đồng bộ ở mức request, phù hợp MVP.
Chia text thành nhiều đoạn bên trong không tự biến nó thành streaming đến trình duyệt.

Streaming sẽ đưa audio ra từng phần trong khi việc tổng hợp vẫn đang diễn ra.
Nó cần thêm cách truyền, đệm và xử lý lỗi giữa chừng.
Đồ án cho phép để streaming làm phần nâng cao nếu còn thời gian.

Stop playback là dừng tệp đang phát ở trình duyệt.
Cancel synthesis là làm công việc tổng hợp phía backend ngừng chạy.
Hai thao tác cần cơ chế khác nhau; API hiện tại chưa cung cấp hủy inference đang chạy.
Replay thường chỉ phát lại WAV đã có và không cần gọi model thêm lần nữa.

## Latency và cold hoặc warm

Latency là thời gian chờ một thao tác hoàn thành.
`normalization_ms` đo xử lý đầu vào và chuẩn hóa trước khi gọi engine.
`synthesis_ms` đo lời gọi engine, gồm cả chờ khóa và nạp model nếu xảy ra lúc đó.
`processing_ms` đo toàn bộ lượt service: kiểm tra, chuẩn hóa, engine và xử lý WAV.
Các số này không gồm thời gian phát hết lời nói hay toàn bộ vòng ASR → LLM → TTS.

Cold là model chưa có trong bộ nhớ và lượt đầu phải nạp nó.
Warm là model đã được nạp; các lượt tiếp theo tránh được phần chi phí này.
Không nên trộn hai tình huống rồi kết luận máy luôn nhanh hoặc luôn chậm như một lượt.
Benchmark ghi cấu hình, trạng thái model và thông tin môi trường để đối chiếu.
Khi báo cáo, xem số liệu chung và số liệu warm riêng, kèm số mẫu thực tế.

p50 là mốc giữa các lần đo; p95 mô tả phía chậm hơn của phân bố thời gian.
Với ít câu, p95 còn phụ thuộc mạnh vào từng lần chạy và cách nội suy.
Lỗi tổng hợp vẫn tính trong tổng lần chạy; percentile latency chỉ lấy lần thành công.

## RTF đọc như thế nào

RTF là tỉ số thời gian xử lý so với thời lượng audio tạo ra.
Trong service này, `rtf = processing_ms / audio_duration_ms`.
Ví dụ, tạo mười giây audio mất hai giây xử lý thì RTF là 0,2.
RTF nhỏ hơn một nghĩa là lần xử lý đó nhanh hơn độ dài audio tạo được.
Điều đó không bảo đảm người dùng nghe âm thanh ngay sau khi gửi câu hỏi.

RTF của code bao gồm chuẩn hóa, chờ khóa/nạp model nếu có và xử lý tệp;
`synthesis_ms` được ghi riêng để xem phần engine. Playback không nằm trong RTF này.
Khi so với nghiên cứu khác, kiểm tra họ dùng thời gian tổng hợp hay toàn xử lý
và có loại cold start hay không trước khi so trực tiếp hai con số.

## Đánh giá nghe và MOS nhỏ

Độ dễ hiểu trả lời câu hỏi “nghe có hiểu đúng nội dung không?”.
Độ tự nhiên đánh giá nhịp, ngắt nghỉ và ngữ điệu.
Một voice có thể đọc rõ từng từ nhưng vẫn nghe máy móc.

MOS là điểm ý kiến trung bình từ những lượt người nghe chấm theo thang xác định.
Đây là đánh giá chủ quan; cần ghi số người, số câu, thiết bị và quy trình.
Một người chấm vài câu chỉ cho nhận xét ban đầu, không đại diện mọi người dùng.
Không suy ra MOS từ latency, test phần mềm hoặc việc WAV tạo thành công.

Benchmark tạo listening sheet có điểm trống; chỉ điền sau khi nghe WAV thật.
Rubric 1–5 nằm trong `docs/LISTENING_RUBRIC.md`; ô trống là chưa chấm, không phải 0.
Dùng dev để phát triển, giữ test cho lượt đánh giá sau khi chốt cấu hình.
Hiện code và tài liệu chuẩn bị quy trình chấm; chưa có kết quả MOS của người nghe.
