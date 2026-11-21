import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONCLUDE = ROOT / "scripts" / "conclude.ps1"
REHEARSE = ROOT / "scripts" / "rehearse-spike.ps1"


def read(path):
    return path.read_text(encoding="utf-8")


def test_conclude_defaults_to_the_real_spike_summary():
    text = read(CONCLUDE)
    assert "artifacts\\spike\\summary.json" in text
    assert "Join-Path $root 'report'" in text


def test_conclude_accepts_an_alternative_summary_and_report_dir():
    text = read(CONCLUDE)
    assert "[string]$Summary = ''" in text
    assert "[string]$ReportDir = ''" in text
    assert "if ($Summary -eq '')" in text
    assert "if ($ReportDir -eq '')" in text


def test_conclude_refuses_to_run_without_a_summary():
    text = read(CONCLUDE)
    assert "no spike summary at" in text
    assert "exit 1" in text


def test_the_rehearsal_ends_with_the_same_conclusion_step():
    text = read(REHEARSE)
    assert "conclude.ps1" in text
    assert "rehearsal" in text
    assert "report" in text


def test_the_rehearsal_never_writes_into_the_real_report_dir():
    text = read(REHEARSE)
    assert re.search(r"-ReportDir\s+\(Join-Path \$rehearsal", text)