"""M5 missing-data and no-overwrite guards must not run inference or emit fake scores."""
import json

import pytest


def test_missing_official_inputs_block_before_index_or_model_loading(tmp_path, monkeypatch):
    from voicerag.rag import eval_cli
    def forbidden(*args, **kwargs): pytest.fail("Missing data should block before runtime construction")
    monkeypatch.setattr(eval_cli, "RAGService", forbidden)
    monkeypatch.setattr(eval_cli, "environment", lambda _: {"scope": "synthetic unit"})
    out = tmp_path / "report"
    prior = tmp_path / "prior-validation.json"; prior.write_text("{}", encoding="utf-8")
    code = eval_cli.main(["--data-dir", str(tmp_path / "absent"), "--out", str(out), "--validation-report", str(prior)])
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert code == 2 and report["m5_complete"] is False and report["coverage_complete"] is False
    assert len(report["blockers"]) == 6
    assert not (out / "predictions.jsonl").exists() and not (out / "summary.csv").exists()
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["inputs"]["validation_report"]["sha256"] == eval_cli.file_hash(prior)


def test_existing_output_is_never_overwritten(tmp_path):
    from voicerag.rag.eval_cli import main
    sentinel = tmp_path / "report.json"; sentinel.write_text("preserve me", encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        main(["--out", str(tmp_path)])
    assert error.value.code == 2 and sentinel.read_text(encoding="utf-8") == "preserve me"
