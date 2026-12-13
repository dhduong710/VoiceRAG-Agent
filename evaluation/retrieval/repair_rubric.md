# M6 semantic audit proposal — requires TV4/TV6 agreement

Review the intended spoken question using authorized audio/reference context
when available. An increase in Recall/MRR or embedding similarity is not proof
that a repair preserves meaning.

| Label | Interpretation |
|---|---|
| `not_edited` | Query kept, clarify or no repair output; record policy/status separately |
| `intended_meaning_preserved` | Term correction preserves the intended entities, relation, polarity and quantities |
| `meaning_changed` | Topic/entity/negation/number/relation changes contrary to intended question |
| `uncertain` | Insufficient audio/context or genuinely ambiguous intent |
| `pending` | Changed query not yet reviewed |

Audit every edit. Each review row binds question/audio IDs and SHA-256 of both
original transcript and repaired query; include reviewer and notes. Report
edited, reviewed, wrong, uncertain, pending and known-judgment counts. Wrong rate
is wrong / known judgments; when no known judgments exist it is **unknown**, not
zero. Keep pending/uncertain counts visible.

Method selection requires real paired validation, improvement in Recall@5 or
MRR@10, no serious loss in the other metric, and controlled semantic errors.
The numeric tolerance/semantic threshold belongs to the agreed group protocol;
TV3 does not invent it from fixture/test outcomes. The tool retains B1 by default.
