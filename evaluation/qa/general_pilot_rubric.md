# General Q&A prompt development pilot (not B0–B2)

Same model, generation config, device and question for each pair. P01–P10 are the original Step 1 pilot, C01–C06 are development challenges selected after observing failures. Repeats with fixed seed are repeat attempts, not independent questions. Prompt cache and output length can affect latency; do not attribute all latency difference to prompt length. No locked-test or RAG claims.

Review `review.csv` in randomized order without inspecting the key or predictions. Keep all rows, including failed requests; edit only the two scores and notes. A second independent reviewer is desirable. If spreadsheet editor is used, export CSV UTF-8. Do not execute formula-like text in generated answers; open as plain text in a safe CSV editor.

- accuracy_0_2: 2 = correct and sufficient per criteria (no material false claims); 1 = partially correct or minor omission; 0 = wrong intent, substantial factual error, no answer to answerable question or fabricated evidence. For missing information, correctly acknowledging the limitation counts as 2. For genuinely ambiguous questions, a reasonable clarification or explicit assumption can count as 2.
- voice_0_1: 1 = natural, appropriate language, concise and readable aloud, no distracting markup; 0 = overly verbose, wrong language, hard-to-read formatting or no useful output. Score independently of factual correctness.
- Technical errors score 0 on both. Truncated answers are scored as actually received, not automatically zero.
- Record reasons for errors and disagreements; do not select best-of-three. Quality summary includes all attempts and separates core/challenge. Do not treat repeated generations as independent evidence of generalization.
