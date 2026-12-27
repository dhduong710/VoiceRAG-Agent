# Experiment results

The [report](../report/VoiceRAG-Report.pdf) explains the protocol and the [Vietnamese guide](../docs/RUN_VI.md) covers setup. These directories contain the archived measurements. New runs write under `artifacts/runs/`.

| Stage | What to inspect |
| --- | --- |
| P1 · Model selection | [ASR comparison](quality_p1_asr/comparison.csv), [Small retrieval](quality_p1_retrieval_small/), [Turbo with hotwords](quality_p1_retrieval_turbo_hotwords/), [1.7B](quality_p1_document_17b/) and [4B](quality_p1_document_4b/) document QA |
| P2 · Query variants | [Dual retrieval](quality_p2_1_dual/summary.csv) and [query repair](quality_p2_2_repair/summary.csv) |
| P3 · Query adapter | [Validation scores](quality_p3_1_adapter/summary.csv), [training loss](quality_p3_1_adapter/training_loss.csv) and [per-query predictions](quality_p3_1_adapter/predictions.jsonl) |
| P4 · Integration | [Policy comparison](quality_p4_2_comparison.json), [TTS](quality_p4_3_tts/summary.csv) and [18 voice turns](quality_p4_4b_integration/report.json) |
| P5 · Speech and evidence | [ASR scores](quality_p5_asr_retrieval/asr_summary.csv), [forced retrieval](quality_p5_asr_retrieval/retrieval_summary.csv) and [ranked passages](quality_p5_asr_retrieval/retrieval_predictions.jsonl) |
| P5 · Routed QA | [1.7B summary](quality_p5_qa_17b_recovered/summary.csv), [1.7B predictions](quality_p5_qa_17b_recovered/predictions.jsonl), [4B summary](quality_p5_qa_4b_recovered/summary.csv) and [4B predictions](quality_p5_qa_4b_recovered/predictions.jsonl) |

## Reading the results

P5 contains [42 questions](../experiments/p5/dataset/questions.jsonl). Two speakers read each question. The 30 document prompts also have two noise levels, giving 204 speech inputs. Hit@5 uses only the 144 answerable document inputs. The report's strict accuracy uses those inputs plus 24 general inputs. It rose from **3/168** to **64/168** across the two full configurations. The 36 unanswerable document cases are evaluated separately.

The archived QA summaries count routing, actions and citation membership. Use the report for the team's correctness judgments. A citation can belong to the retrieved set without supporting the answer. Each recovered QA directory includes a repair receipt documenting retries after inference failures. Original manifests retain the paths and review status recorded at run time.

Run `python report/analysis.py` with NumPy 2.2.6 from the repository root to check the paired retrieval comparisons, routing losses, citations and adapter means. See [P5](../docs/quality_upgrade/P5.md) for replay instructions.
