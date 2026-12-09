import struct

from voicerag.agent.speech_gate import EnergySpeechGate

FRAME = 640  # 20 ms at 16 kHz


def frames(pcm):
    pcm += bytes(-len(pcm) % FRAME) + bytes(FRAME * 50)
    return [pcm[i:i + FRAME] for i in range(0, len(pcm), FRAME)]


def run(gate, pcm, session="s"):
    events = []
    for frame in frames(pcm):
        events += gate.feed(frame, 16_000, session)
    return events


def loud(ms, amplitude=2000):
    return struct.pack("<h", amplitude) * (16 * ms)


def test_keeps_quiet_audio_between_words():
    gate = EnergySpeechGate()
    pcm = loud(300) + bytes(16 * 2 * 400) + loud(300)
    events = run(gate, pcm)
    assert len(events) == 1
    segment = events[0].segment
    # Both words, the 400 ms pause and the trailing margin are kept.
    assert len(segment.pcm16) >= len(pcm)
    assert segment.end_ms > segment.start_ms


def test_silence_and_short_clicks_produce_no_segment():
    gate = EnergySpeechGate()
    assert run(gate, bytes(16 * 2 * 1000)) == []
    assert run(gate, bytes(6400) + loud(40, 8000) + bytes(6400)) == []


def test_leading_margin_and_new_session_reset():
    gate = EnergySpeechGate(margin_ms=100)
    first = run(gate, bytes(16 * 2 * 500) + loud(200), session="a")[0].segment
    assert first.start_ms == 400  # 100 ms of audio before the first voiced frame
    gate.feed(loud(20), 16_000, "a")  # unfinished speech in session a
    second = run(gate, loud(200), session="b")[0].segment
    assert second.start_ms == 0
