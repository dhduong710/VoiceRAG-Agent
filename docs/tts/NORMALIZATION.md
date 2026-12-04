# Chuẩn hóa văn bản cho TTS

Module `src/voicerag/tts/normalize.py` chỉ dùng thư viện chuẩn Python. Mục tiêu là chuẩn bị
lời nói dễ nghe mà vẫn giữ dấu tiếng Việt, thứ tự từ và ý nghĩa của câu trả lời.
Đây là bộ quy tắc nhỏ có kiểm thử, không phải bộ phân tích mọi biểu thức tiếng Việt.

## Hợp đồng hàm

```python
normalize_text(text, *, expand_numbers=True,
               expand_abbreviations=True, strip_citations=True) -> str
split_text(text, max_chars=350) -> list[str]
```

`text` phải là chuỗi; kiểu khác gây `TypeError`, không tự chuyển `None` thành lời
nói. Chuỗi rỗng hoặc chỉ chứa khoảng trắng cho kết quả rỗng. Lớp service quyết định
có trả lỗi ứng dụng khi không có gì để đọc hay không.

`split_text` yêu cầu `max_chars` là số nguyên dương, không chấp nhận `bool`;
giá trị khác gây `ValueError`. Một từ/URL/mã không có khoảng trắng dài hơn giới hạn
cũng gây `ValueError`. Cách này giữ nguyên token thay vì cắt mất hoặc biến dạng nó.

## Các biến đổi được thực hiện

- Chuẩn Unicode NFC và gộp khoảng trắng trong phần văn xuôi.
- Bỏ dấu heading Markdown `#` ở đầu dòng và cặp `**in đậm**` có ranh giới rõ.
  Không xóa mọi dấu `-`, `*`, `/`, dấu ngoặc hoặc nội dung URL/code.
- Đọc phần trăm nguyên/thập phân như `20%` thành `hai mươi phần trăm`, `0,05%`
  thành `không phẩy không năm phần trăm`. Phần sau dấu thập phân đọc từng chữ số;
  dấu âm/dương được giữ thành từ.
- Đọc số đứng trước một đơn vị trong danh sách hẹp: câu hỏi, người nghe, ký tự,
  câu, đoạn, lượt, mẫu, giây, phút, từ, người, tệp, trang. Ví dụ `2,5 giây` thành
  `hai phẩy năm giây`. Số đứng riêng, ngày tháng, phiên bản và mã được giữ nguyên.
- Giữ số có nhiều chữ số bắt đầu bằng `0`, số nguyên trên 9 chữ số và dạng một
  dấu phân cách theo sau bởi đúng ba chữ số với phần nguyên khác `0`.
  Ví dụ `0012 mẫu`, `1.000%`, `1,000 người` chưa được suy đoán là hàng nghìn
  hay thập phân. Khoảng `10-15%`, `10–15%` và dấu trừ Unicode trong `−5%`
  cũng được giữ nguyên thay vì đoán phép toán hay dấu âm.

URL `http(s)`, URL bắt đầu `www.`, code nằm trong backtick hoặc code fence, và
toán nằm trong `$...$`, `$$...$$`, `\(...\)`, `\[...\]` được bảo vệ. Chúng vẫn
có trong đầu ra; nếu không muốn đọc URL/code, TV4 phải cung cấp bản lời nói được
chọn lọc rõ ràng. Hàm không tự quyết định bỏ kiến thức trong các vùng này.

## Từ điển viết tắt

Chỉ thay token viết HOA trọn vẹn; từ `ai` tiếng Việt, `CPU2`, `RAG-01`, `TTS.2`
hay `x_TTS` không đổi.
Các cách đọc dưới đây là quy ước của module, có thể tắt bằng
`expand_abbreviations=False` nếu nhóm muốn giữ cách phát âm chữ cái của voice.

| Token | Cách đọc đã chọn |
|---|---|
| AI | trí tuệ nhân tạo |
| GPU | bộ xử lý đồ họa |
| CPU | bộ xử lý trung tâm |
| LLM | mô hình ngôn ngữ lớn |
| RAG | sinh câu trả lời có bổ sung truy xuất tài liệu |
| ASR | nhận dạng tiếng nói tự động |
| TTS | tổng hợp tiếng nói |

Đổi một thuật ngữ cần cập nhật test và nghe lại; không mở rộng bằng suy đoán
mọi từ viết hoa. Việc diễn giải thuật ngữ có thể làm câu dài hơn.

## Quy ước citation với TV4

Ưu tiên TV4 trả `citations` riêng để UI hiển thị và đưa text không có marker vào
TTS. Nếu có marker trong text, dùng nhãn rõ như `[Nguồn 1]`, `[Source: doc-A]`
hoặc `[citation: doc-A]`; normalizer có thể bỏ các nhãn này.

Marker trần `[1]` có thể là citation, một vector hoặc một chỉ số. Module chỉ bỏ
nó khi ngay sau cụm chỉ nguồn (`Theo tài liệu [1], ...`) hoặc ở cuối văn xuôi
trước dấu kết thúc câu (`Kết quả đạt 20% [1].`). Vùng công thức và các ngữ cảnh
vector/mảng/chỉ số phổ biến được giữ. `[0,1]`, `x[1]`, `x = [1]` không bị xóa.
Đây vẫn là quy ước có giới hạn, không thể suy ra chắc chắn ngữ nghĩa mọi `[1]`.
Dùng `strip_citations=False` khi đầu vào có nhiều ký hiệu toán mơ hồ.

## Tách câu dài

Hàm ưu tiên cắt sau dấu kết thúc câu khi cần chia để không vượt `max_chars`.
Nếu không có điểm phù hợp, chọn dấu ngắt như phẩy/chấm phẩy rồi đến khoảng trắng.
Một số viết tắt xưng danh như `TS.` không được coi là kết thúc câu. Số `3.14`
và ngày `21/11/2026` không bị cắt giữa các ký tự.

Ghép các phần bằng một dấu cách sẽ tái tạo đúng đầu vào đã gộp khoảng trắng.
Vì thế hàm không làm mất từ hay đổi thứ tự. Nó không phân tích ngữ nghĩa để tìm
mọi điểm ngắt tự nhiên; chất lượng ngắt nghỉ cuối cùng cần nghe thử với engine.
Giá trị `350` là điểm khởi đầu ở lớp ứng dụng, không phải giới hạn tối ưu đã được
chứng minh cho mọi voice. Đây không phải chức năng streaming.

## Kiểm tra

Từ thư mục project, chạy:

```text
python -m pytest tests/test_normalize.py -v
```

Test bao gồm Unicode, câu rỗng/sai kiểu, cách đọc phần trăm, số có ngữ cảnh,
ngày/phiên bản/mã, công thức, citation, URL/code và việc tách câu không mất từ.
Kiểm thử chuỗi không thay thế bước nghe WAV; voice có thể vẫn phát âm sai.
