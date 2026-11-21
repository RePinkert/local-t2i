import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FAKE_ADB = """param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest)
if ($Rest -and $Rest[0] -eq 'devices') {
  Write-Output "List of devices attached"
  Write-Output "FAKE123`tdevice"
}
exit 0
"""


def copy_project(tmp_path):
    target = tmp_path / "android-t2i"
    shutil.copytree(
        ROOT,
        target,
        ignore=shutil.ignore_patterns(".git", "artifacts", "tools", "models", "__pycache__", ".pytest_cache"),
    )
    (target / "models" / "checkpoints").mkdir(parents=True, exist_ok=True)
    (target / "models" / "vae").mkdir(parents=True, exist_ok=True)
    (target / "models" / "loras").mkdir(parents=True, exist_ok=True)
    return target


def test_autorun_starts_the_spike_once_the_tablet_is_authorized(tmp_path):
    real_adb = ROOT / "tools" / "platform-tools" / "adb.exe"
    if not real_adb.is_file():
        import pytest

        pytest.skip("platform-tools not fetched")
    project = copy_project(tmp_path)
    fake = tmp_path / "fake-adb.ps1"
    fake.write_text(FAKE_ADB, encoding="utf-8")
    env = dict(os.environ)
    env["AT2I_ADB"] = str(real_adb)
    env["AT2I_ADB_PS"] = str(fake)
    env["PYTHONPATH"] = str(project / "src" / "host")
    proc = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(project / "scripts" / "autorun.ps1"),
            "-Minutes",
            "1",
            "-RunSpike",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        cwd=str(project),
        timeout=300,
    )
    log = (project / "artifacts" / "autorun.log").read_text(encoding="utf-8")
    assert "authorized" in log, log
    assert "spike finished" in proc.stdout, proc.stdout + proc.stderr
    summary_path = project / "artifacts" / "spike" / "summary.json"
    spike_log = project / "artifacts" / "spike-run.log"
    detail = spike_log.read_text(encoding="utf-8", errors="replace") if spike_log.is_file() else "(no spike log)"
    assert summary_path.is_file(), detail
    import json

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["steps"][0]["name"] == "authorize"
