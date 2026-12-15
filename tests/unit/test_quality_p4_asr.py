from pathlib import Path
from voicerag.asr.whisper_backend import ASRConfig


def test_hotwords_opt_in():
    default=ASRConfig().decoding_parameters('vi')
    assert 'hotwords' not in default
    assert ASRConfig(hotwords='CNN, RNN').decoding_parameters('vi') == dict(default,hotwords='CNN, RNN')


def test_pinned_profiles():
    root=Path(__file__).resolve().parents[2]
    a=ASRConfig.from_yaml(root/'configs/quality_upgrade/asr_turbo_hotwords.yaml')
    b=ASRConfig.from_yaml(root/'configs/quality_upgrade/asr_turbo.yaml')
    assert a.model==b.model=='pyannoteAI/faster-whisper-large-v3-turbo'
    assert a.revision==b.revision=='c1c5edf3241dd6ed64c5957d08fb0652452c10a7'
    assert a.device==b.device=='cuda' and a.compute_type==b.compute_type=='int8_float16'
    assert a.hotwords and b.hotwords is None
