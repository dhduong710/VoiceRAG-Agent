import numpy as np
import torch

from silero_vad import load_silero_vad
from voicerag.common.errors import ErrorCode, VoiceRAGError

SAMPLE_RATE = 16000
WINDOW_SAMPLES = 512
WINDOW_BYTES = WINDOW_SAMPLES * 2


class SileroVAD:
    def __init__(self):
        try:
            self._model = load_silero_vad(onnx=False)
            self._model.eval()
        except Exception as exc:
            raise VoiceRAGError(
                ErrorCode.MODEL_UNAVAILABLE,
                "Failed to load Silero VAD"
            ) from exc

    @torch.inference_mode()
    def probability(self, pcm: bytes) -> float:
        if len(pcm) != WINDOW_BYTES:
            raise VoiceRAGError(
                ErrorCode.BAD_AUDIO,
                "Silero VAD requires 512 PCM16 samples"
            )

        samples = np.frombuffer(pcm, dtype="<i2")
        samples = samples.astype(np.float32) / 32768.0
        audio = torch.from_numpy(samples)

        return float(self._model(audio, SAMPLE_RATE).item())

    def reset(self) -> None:
        self._model.reset_states()
