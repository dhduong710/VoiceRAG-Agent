# feat(rag): implement TV3 retrieval, evaluation and guarded handover

TV3 ban đầu chỉ có scaffold RAG, nên pipeline chưa lấy được passage thật hoặc
kiểm chứng retrieval độc lập. Branch này bổ sung ingest/chunking có provenance,
E5/FAISS CPU theo revision cố định và API `retrieve(query, top_k)` đồng bộ; trả
miss hợp lệ riêng với lỗi model/index, có readiness và công cụ rebuild/checksum.

Thêm evaluator B0/B1 có strict joins/locked identity, paired B2 recorded replay
và semantic audit, ablation k/cutoff một yếu tố, pretest-freeze checker và export
handover reports/citation locations. Fixture luôn có nhãn riêng và không được
promote thành official metrics. Giữ runtime k=5, chưa cutoff; B3/B4 NO-GO.

Validation cuối: **256 tests passed, 0 skipped** (98,07 giây); setup requirements
gốc riêng có 198 pass/11 optional skips sau khi sửa hai lỗi thiếu YAML. Log và
ma trận yêu cầu ghi trong `docs/handover/tv3-final-audit.md` và evidence local
`artifacts/runs/tv3-final-audit/validation-final.json`; pip/scaffold pass.
Đã rebuild 660 lecture chunks sang index mới: mapping/vector bytes và index ID
giống M3. E5/FAISS fixture thật; ASR/repair/LLM trong fixture được scripted rõ.

**Draft — chưa phải release real hoặc nghiệm thu M8 đầy đủ.** Official QA/gold/
splits/ASR chưa được cung cấp; TV4 repair/TV6 adapter, live B0–B2 test, grounding,
>=10 real demo và reviewer sạch còn pending. Runner/chức năng của owner và
public Document QA giữ nguyên. Người phụ trách tích hợp review và merge TV6.

Reviewer bắt đầu từ [TV3 handover](tv3.md), [M8](tv3-m8.md) và
[checklist](tv3-reviewer-checklist.md). Corpus/model/index/logs/private labels
không đi cùng PR; scripts tái tạo và manifest/hash được bàn giao qua kênh riêng.
