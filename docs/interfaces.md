# Module contracts — provisional W1

Shared types in `voicerag.common.schemas`; service entry points in each package. Changes require owner/TV6 review before API freeze.

| Service | Contract |
|---|---|
| audio.feed | PCM frame, sample_rate, session_id -> VAD events + SpeechSegment |
| asr.transcribe | SpeechSegment, language_hint -> ASRResult |
| rag.retrieve | query, top_k -> list[Passage] |
| llm.prepare_query | transcript, history, confidence_proxy -> PreparedQuery |
| llm.respond_prepared | PreparedQuery, history, passages, cancel_token -> Answer |
| tts.synthesize | text, voice_id, response_id, cancel_token -> Iterator[AudioChunk] |

TV6 calls these synchronous functions off the event loop. `prepared.query` is sent to retrieval only. TV4 uses the original `prepared.transcript` to generate its answer. General and Clarify skip retrieval. Document passes an empty list to TV4 after a valid retrieval miss, which produces abstention. A retrieval exception is a stage failure. Only `Answer.text` goes to TTS.

TV4 receives prior user/assistant pairs from the same conversation. Voice replies contain only acknowledged spoken segments, with `interrupted` status for a partial reply. Interruption with no confirmed segments stores an empty status marker. A failed turn with only a transcript can appear in UI history without entering the LLM's pair history.

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Report the active app mode |
| `GET /api/conversations` | List conversations and their titles |
| `POST /api/conversations` | Create a conversation |
| `PATCH /api/conversations/{id}` | Rename a conversation with a JSON `title` |
| `DELETE /api/conversations/{id}` | Delete a conversation and its messages |
| `GET /api/conversations/{id}/messages` | Load saved messages |
| `POST /api/chat` | Submit JSON with `conversation_id` and `text` |
| `POST /api/conversations/{id}/messages/{message_id}/speech` | Read a saved assistant reply as ordered base64 audio chunks |
| `WS /ws/voice/{session_id}` | Run the voice workflow and acknowledge playback |

Reading a saved reply uses TTS without adding a conversation turn.

Voice input starts with JSON `{"type":"start","conversation_id":"…","sample_rate":16000}`, followed by binary little-endian mono PCM16 frames. Send `{"type":"end_input"}` to process the buffered utterance. The demo accepts one active turn per conversation and up to 30 seconds of audio. The VAD receives 20 ms frames and one second of trailing zero padding to flush the last segment. Owners should verify end-of-turn and resource cleanup behavior at handover.

Responses use `state`, `transcript`, `answer_delta` (one complete text response in this demo), `audio_chunk`, `audio_end`, `message_committed`, `response_cancelled` and `error`. A JSON `audio_chunk` has a base64 `audio`, `format`, sample rate and identifiers. Each TTS chunk needs playable audio, its exact spoken `text`, a unique `segment_id` and increasing `sequence`. After playback finishes, reply with `playback_ack` and the matching `response_id`, `segment_id` and `sequence`. Send `interrupt` or `stop` to end the current recording/turn. Invalid or stale acknowledgments do not commit messages.

NO_EVIDENCE is clarify/abstain, not a crash. Confidence proxy is not calibrated. CancelToken is cooperative only. Use actual playback acknowledgment to persist completed segments; never commit unplayed assistant text.
