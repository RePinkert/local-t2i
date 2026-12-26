import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "host"))

import pytest

pytestmark = pytest.mark.skipif(
    os.name == "nt",
    reason="the spike orchestration waits on posix shell steps and real adb timeouts, so it needs a posix host",
)

from at2i import adb
from at2i import report
from at2i import spike
from at2i import verdict

from test_spike_flow import FAKE_ADB, build_project, fake_env, make_reference


def test_conclude_writes_a_committable_report_and_verdict(tmp_path, monkeypatch):
    root = build_project(tmp_path)
    reference = make_reference(root)
    sandbox = tmp_path / "sandbox"
    (sandbox / "home").mkdir(parents=True)
    fake_env(monkeypatch, tmp_path, sandbox, str(reference))
    monkeypatch.setattr(adb, "COMMAND", [sys.executable, str(FAKE_ADB)])
    monkeypatch.setattr(spike, "ROOT", root)
    monkeypatch.setattr(spike, "ARTIFACTS", root / "artifacts" / "spike")
    monkeypatch.setattr(spike, "BACKGROUND_SETTLE_SECONDS", 1)
    monkeypatch.setattr(spike, "TERMUX_LAUNCH_SETTLE_SECONDS", 0)
    assert spike.main(["--skip-vulkan", "--termux-timeout", "20"]) == 0
    summary_path = root / "artifacts" / "spike" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    decided = verdict.judge(summary)
    table = report.build(summary, {}, decided)
    assert "判定" in table
    assert "后端" in table
    report_path = root / "report" / "spike.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(table, encoding="utf-8")
    (root / "report" / "verdict.json").write_text(json.dumps(decided, indent=2), encoding="utf-8")
    assert report_path.is_file()
    assert (root / "report" / "verdict.json").is_file()
    assert "像素容差内" in table


def test_report_includes_the_verdict_only_when_one_is_given():
    summary = {"device": {"total_seconds": 12.0}, "steps": []}
    without = report.build(summary, {})
    with_verdict = report.build(summary, {}, {"backend": "cpu", "carrier": "termux", "viable": True, "reasons": ["ok"]})
    assert "判定" not in without
    assert "判定" in with_verdict
    assert "| 后端 | cpu |" in with_verdict