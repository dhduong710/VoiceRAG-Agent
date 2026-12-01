# Module contracts — provisional W1

Shared types in `voicerag.common.schemas`; service entry points in each package. Changes require owner/TV6 review before API freeze.

| Service | Contract |
|---|---|
| audio.feed | PCM frame, sample_rate, session_id -> VAD events + SpeechSegment |
| asr.transcribe | SpeechSegment, language_hint -> ASRResult |
| rag.retrieve | query, top_k -> list[Passage] |
| llm.prepare_query | transcript, history, confidence_proxy -> PreparedQuery |
| llm.respond | query, history, passages, cancel_token -> Answer |
| tts.synthesize | text, voice_id, response_id, cancel_token -> Iterator[AudioChunk] |

TV6 to implement session-scoped service lifecycle, WebSocket event envelope and storage. Initial signatures are synchronous; blocking inference must run outside the event loop. Optional streaming LLM interface requires coordinated revision.

Planned endpoints: POST /api/conversations; GET /api/conversations; GET /api/conversations/{id}/messages; POST /api/chat; DELETE /api/conversations/{id}; WS /ws/voice/{session_id}.

Events: start, audio_frame, stop, playback_ack/done, interrupt; state, transcript, answer_delta, audio_chunk, audio_end, message_committed, response_cancelled, error. Correlate conversation_id, session_id, turn_id, response_id/segment_id and timestamp/sequence as applicable.

NO_EVIDENCE is clarify/abstain, not a crash. Confidence proxy is not calibrated. CancelToken is cooperative only. Use actual playback acknowledgment to persist completed segments; never commit unplayed assistant text.
