import wave
from pathlib import Path

from voicerag.audio.capture import iter_pcm_frames
from voicerag.audio.service import feed, reset_session, set_playback
from voicerag.audio.preprocess import clipping_ratio

ROOT = Path("runtime/tv1-smoke")
SAMPLE_RATE = 16000

with wave.open(str(ROOT / "input.wav"), "rb") as file:
    assert file.getframerate() == SAMPLE_RATE
    assert file.getnchannels() == 1
    assert file.getsampwidth() == 2
    pcm = file.readframes(file.getnframes())

print(f"Input duration: {len(pcm) / 32000:.2f} s")
print(f"Clipping ratio: {clipping_ratio(pcm):.2%}")


def run_test(name, audio, playback=False):
    events = []
    reset_session(name)

    try:
        if playback:
            set_playback(name, True)

        for frame in iter_pcm_frames(audio):
            for event in feed(frame, SAMPLE_RATE, name):
                events.append(event)
                print(f"{name}: {event.type}")

                if event.type == "barge_in":
                    set_playback(name, False)

        return events
    finally:
        reset_session(name)


events = run_test("silence", bytes(32000 * 3))
assert not events, "False speech trigger on silence"
print("PASS: silence")

events = run_test("speech", pcm + bytes(32000))
assert [event.type for event in events] == [
    "speech_start", "speech_end"
]

segment = events[-1].segment
assert segment.sr_hz == SAMPLE_RATE
assert segment.pcm16
assert segment.end_ms > segment.start_ms

with wave.open(str(ROOT / "output.wav"), "wb") as file:
    file.setnchannels(1)
    file.setsampwidth(2)
    file.setframerate(segment.sr_hz)
    file.writeframes(segment.pcm16)

print(f"Segment start: {segment.start_ms} ms")
print(f"Segment end: {segment.end_ms} ms")
print("PASS: Vietnamese speech")

events = run_test("barge-in", pcm + bytes(32000), playback=True)
assert [event.type for event in events] == [
    "barge_in", "speech_start", "speech_end"
]
print("PASS: simulated barge-in")

print("ALL AUDIO SMOKE TESTS PASSED")
