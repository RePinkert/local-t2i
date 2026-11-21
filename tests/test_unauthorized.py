import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "host"))

from at2i import adb
from at2i import spike

from test_spike_flow import FAKE_ADB, build_project, fake_env


def run_with_state(tmp_path, monkeypatch, state):
    root = build_project(tmp_path)
    sandbox = tmp_path / "sandbox"
    (sandbox / "home").mkdir(parents=True)
    fake_env(monkeypatch, tmp_path, sandbox)
    monkeypatch.setenv("FAKE_DEVICE_STATE", state)
    monkeypatch.setattr(adb, "COMMAND", [sys.executable, str(FAKE_ADB)])
    monkeypatch.setattr(spike, "ROOT", root)
    monkeypatch.setattr(spike, "ARTIFACTS", root / "artifacts" / "spike")
    code = spike.main(["--termux-timeout", "20"])
    summary = json.loads((root / "artifacts" / "spike" / "summary.json").read_text(encoding="utf-8"))
    home = sandbox / "home" / "files" / "home"
    leftovers = sorted(path.name for path in home.rglob("*")) if home.exists() else []
    return code, summary, leftovers


def test_an_unauthorized_tablet_makes_the_spike_refuse_to_start(tmp_path, monkeypatch):
    code, summary, _ = run_with_state(tmp_path, monkeypatch, "unauthorized")
    assert code == 1
    states = {entry["name"]: entry["state"] for entry in summary["steps"]}
    assert states["authorize"] == "fail"
    assert "unauthorized" in summary["steps"][0]["detail"]


def test_an_unauthorized_tablet_is_not_touched_at_all(tmp_path, monkeypatch):
    _, _, leftovers = run_with_state(tmp_path, monkeypatch, "unauthorized")
    assert leftovers == []


def test_a_tablet_in_offline_state_also_stops_the_spike(tmp_path, monkeypatch):
    code, summary, _ = run_with_state(tmp_path, monkeypatch, "offline")
    assert code == 1
    assert summary["steps"][0]["state"] == "fail"
