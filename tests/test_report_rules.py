import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "host"))

from at2i import report
from at2i import spike


def test_the_generated_report_never_shows_a_python_none():
    empty = {"serial": "x", "device": {}, "steps": []}
    table = report.build(empty, {})
    assert "None" not in table
    assert "| 采样耗时 (s) | 未测 |" in table


def test_the_stored_deliverable_never_shows_a_python_none():
    stored = (ROOT / "report" / "spike.md").read_text(encoding="utf-8")
    assert "None" not in stored


def test_each_thermal_run_lands_in_the_table_exactly_once():
    summary = {
        "serial": "x",
        "device": {},
        "steps": [],
        "thermal": {
            "iterations": [{"iteration": 1, "ms": 27160}, {"iteration": 2, "ms": 30610}],
            "temperature_series": [{"at": "19:05:53", "temperature_c": 38.3}],
        },
    }
    table = report.build(summary, {})
    rows = [line for line in table.splitlines() if line.startswith("| 1 |") or line.startswith("| 2 |")]
    assert len(rows) == 2
    assert "None" not in table


def test_the_thermal_log_gives_one_row_per_run_not_two():
    parsed = spike.parse_thermal_log("iteration 1 ms 45000\niteration 2 ms 46000\n")
    assert parsed == [{"iteration": 1, "ms": 45000}, {"iteration": 2, "ms": 46000}]


def test_the_readme_test_count_matches_the_suite():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    stated = re.search(r"（(\d+) 例", readme)
    assert stated
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "tests"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    collected = re.search(r"(\d+) tests? collected", proc.stdout + proc.stderr)
    assert collected
    assert int(stated.group(1)) == int(collected.group(1))


def test_the_pre_commit_hook_runs_the_check_and_the_test():
    hook = (ROOT / "hooks" / "pre-commit").read_text(encoding="utf-8")
    assert "check.py" in hook
    assert "pytest" in hook


def test_the_hygiene_check_exempts_generated_reports():
    check = (ROOT / "scripts" / "check.py").read_text(encoding="utf-8")
    assert "def run_hygiene_check(root, patterns, doc_patterns=None)" in check
    assert "if doc_patterns and matches_any(rel, doc_patterns):" in check


def test_the_gitignore_covers_the_product_directories():
    rules = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for entry in ("tools/", "artifacts/", "models/*", "models.manifest.json", "__pycache__/", "*.log", "*.part"):
        assert entry in rules, entry
