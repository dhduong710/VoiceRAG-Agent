from voicerag.tts.quality_pronunciation import prepare_speech

def test_terms_and_dimensions():
    assert prepare_speech("CNN dùng kernel 3, stride 1 và padding 1.") == (
        "xê en en dùng kích thước bộ lọc ba, bước trượt một và độ rộng đệm một.")
    assert prepare_speech("Output 7x7.") == "Output bảy nhân bảy."
    assert prepare_speech("Zero Padding trong Convolution.") == "đệm số không trong phép tích chập."

def test_protected_and_ambiguous():
    for text in ["Kênh truyền hình CNN là gì?", "`CNN 7x7`", "$7x7$", "https://example.org/CNN",
                 "CNN-17", "Q7x7", "kernel 0.25", "kernel 1234", "CNN.py", "LOTUS-83"]:
        assert prepare_speech(text) == text

def test_no_change_to_source_and_idempotence():
    text = "LSTM dùng forget gate. Deep Learning."
    spoken = prepare_speech(text)
    assert spoken != text
    assert prepare_speech(spoken) == spoken
    assert text == "LSTM dùng forget gate. Deep Learning."
