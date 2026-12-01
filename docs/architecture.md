# Architecture — planned, not implemented

Mic -> VAD -> ASR -> Harness/router -> LLM -> TTS -> Speaker -> LISTENING

RAG is conditional: general, document, clarify. Use source-grounded citations only. Shared Text/Voice history uses SQLite; persist final valid transcript and only confirmed played assistant segments for Voice. Text saves completed answers. Stop Voice does not delete chat. Do not save personal WAV by default.

W4 MVP: auto listen/speak loop, shared history, manual cancel; push-to-talk fallback. Auto barge-in is conditional after MVP, not full-duplex. Use response_id cancellation, ignore stale chunks, acknowledge real playback, avoid duplicate messages. Headphones first; validate automatic interruption before enabling it. No simultaneous GPU inference exceeding VRAM.
