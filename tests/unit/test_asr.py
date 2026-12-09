import struct
from types import SimpleNamespace

import numpy as np
import pytest

from voicerag.asr import service
from voicerag.asr.normalize import normalize_for_scoring
from voicerag.asr.transcribe import pcm16_to_waveform
from voicerag.common.errors import ErrorCode, VoiceRAGError
from voicerag.common.schemas import SpeechSegment


def test_pcm16_scales_to_float32():
    waveform = pcm16_to_waveform(SpeechSegment(struct.pack("<hhh", -32768, 0, 16384), 16000, 0, 1))

    assert waveform.dtype == np.float32
    np.testing.assert_array_equal(waveform, [-1.0, 0.0, 0.5])


@pytest.mark.parametrize(("segment", "code"), [
    (SpeechSegment(b"\x01", 16000, 0, 1), ErrorCode.BAD_AUDIO),
    (SpeechSegment(b"\x01\x00", 8000, 0, 1), ErrorCode.BAD_AUDIO),
    (SpeechSegment(b"\x01\x00", 16000, 10, 10), ErrorCode.BAD_AUDIO),
    (SpeechSegment(b"", 16000, 0, 0), ErrorCode.NO_SPEECH),
    (SpeechSegment(b"\x00\x00", 16000, 0, 1), ErrorCode.NO_SPEECH),
])
def test_invalid_audio_does_not_call_backend(monkeypatch, segment, code):
    def unexpected_backend(*args):
        pytest.fail("ASR called the backend for invalid audio")

    monkeypatch.setattr(service.WhisperBackend, "transcribe", unexpected_backend)
    with pytest.raises(VoiceRAGError) as error:
        service.transcribe(segment)
    assert error.value.code == code


@pytest.fixture
def fake_whisper(monkeypatch):
    import faster_whisper

    constructed = []
    decode_calls = []
    chunks = [
        SimpleNamespace(start=0, end=0.3, text=" Xin chào.", avg_logprob=-0.25, no_speech_prob=0.07, temperature=0.0),
        SimpleNamespace(start=0.3, end=1, text=" Skip connection?", avg_logprob=-0.75, no_speech_prob=0.12, temperature=None),
    ]

    class Model:
        def __init__(self, model, **settings):
            constructed.append((model, settings))

        def transcribe(self, waveform, **options):
            decode_calls.append(options)
            assert waveform.shape == (16000,)
            return iter(chunks), SimpleNamespace(language=options["language"])

    monkeypatch.setattr(faster_whisper, "WhisperModel", Model)
    monkeypatch.setattr(service, "_default_service", service.ASRService())
    return constructed, decode_calls, chunks


def test_service_returns_final_transcript_and_reuses_model(fake_whisper):
    constructed, decode_calls, _ = fake_whisper
    audio = SpeechSegment(b"\x01\x00" * 16000, 16000, 5000, 6000)

    result = service.transcribe(audio)
    service.transcribe(audio, language_hint="en")

    assert len(constructed) == 1
    assert [options["language"] for options in decode_calls] == ["vi", "en"]
    assert decode_calls[0]["vad_filter"] is False
    assert result.transcript == "Xin chào. Skip connection?"
    assert result.language == "vi"
    assert result.duration_ms == 1000
    assert result.segments == [
        {
            "start_ms": 0, "end_ms": 300, "text": "Xin chào.",
            "avg_logprob": -0.25, "no_speech_prob": 0.07, "temperature": 0.0,
        },
        {
            "start_ms": 300, "end_ms": 1000, "text": "Skip connection?",
            "avg_logprob": -0.75, "no_speech_prob": 0.12, "temperature": None,
        },
    ]
    assert result.confidence_proxy is None


def test_service_reports_missing_speech_for_empty_model_output(fake_whisper):
    _, _, chunks = fake_whisper
    chunks.clear()
    with pytest.raises(VoiceRAGError) as error:
        service.transcribe(SpeechSegment(b"\x01\x00" * 16000, 16000, 0, 1000))
    assert error.value.code == ErrorCode.NO_SPEECH


@pytest.mark.parametrize(("value", "expected"), [
    ("  XIN chào,  bạn!  ", "xin chào bạn"),
    ("ho\u0300a", "hòa"),
    ("Skip-connection?", "skip connection"),
    ("chao", "chao"),
])
def test_scoring_normalization(value, expected):
    assert normalize_for_scoring(value) == expected


def test_benchmark_does_not_drop_failed_transcripts_or_mix_silence_metrics():
    from pathlib import Path

    from scripts.benchmark_asr import Sample, score

    samples = [
        Sample("1", Path("1.wav"), "Xin chào!", "clean", "validation", None),
        Sample("2", Path("2.wav"), "Xin chào", "noisy", "validation", None),
        Sample("3", Path("3.wav"), "", "silence", "validation", None),
    ]
    predictions = [
        {"status": "ok", "transcript": "xin chào", "elapsed_ms": 10},
        {"status": "NO_SPEECH", "transcript": "", "elapsed_ms": 1},
        {"status": "ok", "transcript": "Xin chào", "elapsed_ms": 20},
    ]

    report, errors = score(samples, predictions)

    overall = report[0]
    assert overall["wer"] == 0.5
    assert overall["cer"] == 0.5
    assert overall["p50_ms"] == 15
    assert overall["false_transcripts_on_silence"] == 1
    assert overall["no_speech"] == 1
    assert [error["audio_id"] for error in errors] == ["2", "3"]
    assert errors[0]["deletions"] == 2
    assert errors[1]["insertions"] == 2



@pytest.mark.parametrize("include_valid", [True, False])
def test_benchmark_excludes_bad_wav_from_accuracy_metrics(tmp_path, include_valid):
    import wave

    from scripts.benchmark_asr import Sample, evaluate_sample, score
    from voicerag.asr.whisper_backend import ASRConfig
    from voicerag.common.schemas import ASRResult

    wav = tmp_path / "valid.wav"
    with wave.open(str(wav), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\x01\x00" * 160)

    bad_sample = Sample(
        "bad", tmp_path / "missing.wav", "Gradient descent", "noisy", "validation", "q1", ("gradient descent",),
    )
    valid_sample = Sample(
        "ok", wav, "Skip connection", "clean", "validation", "q2", ("skip connection",),
    )
    samples = [bad_sample, valid_sample] if include_valid else [bad_sample]
    asr = SimpleNamespace(transcribe=lambda segment: ASRResult("Skip connection", "vi"))
    predictions = [evaluate_sample(sample, asr, ASRConfig()) for sample in samples]
    report, errors = score(samples, predictions)

    overall = report[0]
    assert overall["samples"] == len(samples)
    assert overall["bad_audio"] == 1
    assert overall["speech_references"] == int(include_valid)
    assert overall["term_hits"] == overall["term_total"] == int(include_valid)
    assert overall["wer"] == overall["cer"] == (0.0 if include_valid else None)
    assert overall["term_recall"] == (1.0 if include_valid else None)
    noisy = next(row for row in report if row["condition"] == "noisy")
    assert noisy["wer"] is noisy["cer"] is noisy["term_recall"] is None
    assert errors[0]["status"] == "BAD_AUDIO"
    assert errors[0]["substitutions"] is errors[0]["deletions"] is errors[0]["insertions"] is None


def test_paired_benchmark_uses_same_filtered_samples_and_publishes_reports(tmp_path, monkeypatch):
    import csv
    import json
    import wave

    from scripts import benchmark_asr
    from voicerag.asr.whisper_backend import ASRConfig
    from voicerag.common.schemas import ASRResult

    with wave.open(str(tmp_path / "clip.wav"), "wb") as source:
        source.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        source.writeframes(b"\x01\x00" * 160)

    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "audio_id,relative_path,reference_transcript,condition,split,question_id,source_audio_id\n"
        "a,clip.wav,Xin chào,clean,validation,q1,a\n"
        "b,clip.wav,Xin chào,noisy,validation,q1,a\n"
        "c,missing.wav,Xin chào,clean,test,q2,c\n",
        encoding="utf-8",
    )

    class FakeASR:
        def __init__(self, config):
            self.config = config

        def transcribe(self, segment):
            transcript = "Xin chào" if self.config.model == "small" else "chào"
            segments = [{
                "start_ms": 0, "end_ms": 10, "text": transcript,
                "avg_logprob": -0.25, "no_speech_prob": 0.07, "temperature": 0.0,
            }]
            return ASRResult(transcript, "vi", segments)

    monkeypatch.setattr(benchmark_asr, "ASRService", FakeASR)
    out_dir = tmp_path / "out"
    count = benchmark_asr.run_benchmark(manifest, "validation", out_dir, ASRConfig(), ASRConfig(model="small"))

    assert count == 2
    for role in ("baseline", "candidate"):
        predictions = (out_dir / role / "asr_outputs.jsonl").read_text(encoding="utf-8").splitlines()
        jsonl_rows = [json.loads(row) for row in predictions]
        assert [row["audio_id"] for row in jsonl_rows] == ["a", "b"]
        with (out_dir / role / "asr_predictions.csv").open(encoding="utf-8", newline="") as handle:
            csv_rows = list(csv.DictReader(handle))
        with (out_dir / role / "reference_transcripts.csv").open(encoding="utf-8", newline="") as handle:
            refs = list(csv.DictReader(handle))
        assert [row["audio_id"] for row in refs] == ["a", "b"]
        assert [row["reference_transcript"] for row in refs] == ["Xin chào"] * 2
        for csv_row, jsonl_row, ref in zip(csv_rows, jsonl_rows, refs, strict=True):
            assert csv_row["audio_id"] == jsonl_row["audio_id"] == ref["audio_id"]
            assert csv_row["question_id"] == ref["question_id"] == "q1"
            assert csv_row["source_audio_id"] == ref["source_audio_id"] == "a"
            assert csv_row["transcript"] == jsonl_row["transcript"]
            assert json.loads(csv_row["decoding_parameters"]) == jsonl_row["decoding_parameters"]
            assert json.loads(csv_row["segments"]) == jsonl_row["segments"]
            assert jsonl_row["segments"][0]["avg_logprob"] == -0.25
            assert "reference_transcript" not in csv_row and "expected_terms" not in csv_row
    with (out_dir / "comparison.csv").open(encoding="utf-8", newline="") as report:
        overall = {row["model"]: float(row["wer"]) for row in csv.DictReader(report) if row["scope"] == "all"}
    assert overall == {"base": 0.5, "small": 0.0}
    with (out_dir / "baseline" / "asr_report.csv").open(encoding="utf-8", newline="") as report:
        row = next(csv.DictReader(report))
    assert (row["term_hits"], row["term_total"], row["term_recall"]) == ("0", "0", "")


def test_paired_benchmark_rejects_unmatched_decoding_and_keeps_output_unpublished(tmp_path):
    from scripts.benchmark_asr import run_benchmark
    from voicerag.asr.whisper_backend import ASRConfig

    out_dir = tmp_path / "out"
    with pytest.raises(ValueError, match="may differ only in model and revision"):
        run_benchmark(
            tmp_path / "manifest.csv",
            "validation",
            out_dir,
            ASRConfig(),
            ASRConfig(model="small", beam_size=1),
        )
    assert not out_dir.exists()



def test_benchmark_matches_normalized_whole_terms_and_rolls_up_by_condition(tmp_path):
    import csv

    from scripts.benchmark_asr import read_manifest, score

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("audio_id", "relative_path", "reference_transcript", "condition", "expected_terms"))
        writer.writerow(("a", "a.wav", "Skip connection và gradient descent", "clean",
                         '["Skip connection", "gradient descent", "skip-connection"]'))
        writer.writerow(("b", "b.wav", "Attention", "noisy", '["attention"]'))
        writer.writerow(("c", "c.wav", "Xin chào", "untagged", ""))

    samples = read_manifest(manifest, None)
    predictions = [
        {"status": "ok", "transcript": "SKIP-connection, gradient", "elapsed_ms": 10},
        {"status": "ok", "transcript": "attentional", "elapsed_ms": 20},
        {"status": "ok", "transcript": "Xin chào", "elapsed_ms": 30},
    ]

    report, errors = score(samples, predictions)

    assert errors[1]["audio_id"] == "b" and errors[1]["substitutions"] == 1
    assert [(row["condition"], row["term_hits"], row["term_total"], row["term_recall"]) for row in report] == [
        ("", 1, 3, pytest.approx(1 / 3)),
        ("clean", 1, 2, 0.5),
        ("noisy", 0, 1, 0.0),
        ("untagged", 0, 0, None),
    ]


@pytest.mark.parametrize("value", ['"attention"', "[", "[42]", '["---"]'])
def test_manifest_rejects_invalid_expected_terms(tmp_path, value):
    import csv

    from scripts.benchmark_asr import read_manifest

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("audio_id", "relative_path", "reference_transcript", "expected_terms"))
        writer.writerow(("a", "a.wav", "Attention", value))

    with pytest.raises(ValueError, match="Manifest line 2 requires expected_terms"):
        read_manifest(manifest, None)


def test_single_wav_cli_outputs_utf8_json(tmp_path, monkeypatch, capsys, fake_whisper):
    import json
    import sys
    import wave

    from scripts import transcribe_asr

    wav_path = tmp_path / "clip.wav"
    with wave.open(str(wav_path), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\x01\x00" * 16000)
    monkeypatch.setattr(sys, "argv", [
        "transcribe_asr.py", str(wav_path), "--config", "configs/asr_small_beam3.yaml", "--language", "en",
    ])

    transcribe_asr.main()

    payload = json.loads(capsys.readouterr().out)
    constructed, decode_calls, _ = fake_whisper
    assert constructed[0][0] == "small"
    assert decode_calls[0]["beam_size"] == 3
    assert payload["transcript"] == "Xin chào. Skip connection?"
    assert payload["language"] == "en"
    assert payload["duration_ms"] == 1000
    assert payload["segments"][1]["end_ms"] == 1000
    assert payload["segments"][0]["avg_logprob"] == -0.25
    assert payload["segments"][0]["no_speech_prob"] == 0.07
    assert payload["segments"][0]["temperature"] == 0.0


def test_single_wav_cli_reports_bad_audio_before_starting_the_service(tmp_path, monkeypatch, capsys):
    import sys

    from scripts import transcribe_asr

    audio = tmp_path / "broken.wav"
    audio.write_bytes(b"invalid WAV")
    monkeypatch.setattr(sys, "argv", ["transcribe_asr.py", str(audio)])
    monkeypatch.setattr(transcribe_asr, "ASRService", lambda config: pytest.fail("Started ASR for invalid audio"))

    with pytest.raises(SystemExit) as error:
        transcribe_asr.main()

    captured = capsys.readouterr()
    assert error.value.code == 1
    assert captured.err.startswith("BAD_AUDIO:")
    assert captured.out == ""
