# M3 development probes

These original questions exercise retrieval calls and latency on the lecture
candidate. They are not approved QA, gold evidence, or a train/validation/test
split. No accuracy, Recall@5, or MRR@10 is scored. Do not silently reuse them for
held-out evaluation. The outside-domain probe can return nearest neighbors:
there is no calibrated cutoff, so empty output is not its acceptance criterion.

Runtime logs store query IDs/hashes and passage IDs/pages/scores, not source text
or raw user queries. The frozen TV4/TV6 QA protocol remains a later milestone.
