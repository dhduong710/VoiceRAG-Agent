#!/usr/bin/env bash
# Local full acceptance; does not install, delete, commit or upload anything.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
py=.venv/bin/python
out=artifacts/runs/quality_p6_team_verify
mkdir -p "$out"
"$py" -m pip check 2>&1 | tee "$out/pip.log"
"$py" scripts/check_scaffold.py 2>&1 | tee "$out/scaffold.log"
"$py" -m pytest -q -rs tests/unit tests/integration 2>&1 | tee "$out/pytest.log"
"$py" -c 'import playwright.sync_api'
"$py" -m pytest -q -rs tests/browser 2>&1 | tee "$out/browser.log"
"$py" scripts/team_release/assets.py doctor quality-gpu 2>&1 | tee "$out/doctor.log"
"$py" scripts/audit_release.py | tee "$out/audit.json"
git status --short > "$out/git_status.txt"
git rev-parse HEAD > "$out/git_head.txt"
echo 'Regression and preflight complete. Run real application and verify voice manually.'
