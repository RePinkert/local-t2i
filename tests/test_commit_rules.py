import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMIT = ROOT / "scripts" / "commit-result.ps1"
AUTORUN = ROOT / "scripts" / "autorun.ps1"


def read(path):
    return path.read_text(encoding="utf-8")


def test_the_commit_step_only_records_a_run_with_a_measurement():
    text = read(COMMIT)
    assert "$null -eq $viable" in text
    assert "nothing to record" in text


def test_the_commit_step_writes_the_conclusion_before_committing():
    text = read(COMMIT)
    assert text.index("conclude.ps1") < text.index("git add report")


def test_the_commit_step_only_stages_the_report_directory():
    text = read(COMMIT)
    assert "git add report" in text
    assert "git add -A" not in text
    assert "git add ." not in text


def test_the_watcher_records_the_result_after_the_spike():
    text = read(AUTORUN)
    assert text.index("spike.ps1") < text.index("commit-result.ps1")
    assert "commit-result.log" in text


def test_the_commit_message_is_a_plain_english_sentence():
    text = read(COMMIT)
    assert 'git commit -m "Record the spike result measured on the tablet"' in text