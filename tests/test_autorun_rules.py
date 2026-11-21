import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTORUN = ROOT / "scripts" / "autorun.ps1"


def script_text():
    return AUTORUN.read_text(encoding="utf-8")


def test_the_watcher_never_restarts_adb_often():
    match = re.search(r"RestartMinutes\s*=\s*(\d+)", script_text())
    assert match, "autorun.ps1 must expose the restart interval"
    assert int(match.group(1)) >= 20


def test_the_watcher_does_not_hardcode_a_four_minute_restart():
    assert "TotalMinutes -ge 4" not in script_text()


def test_every_adb_call_in_the_watcher_goes_through_the_wrapper():
    text = script_text()
    assert "platform-tools\\adb.exe" not in text
    assert "$wrapper" in text


def test_the_watcher_gives_every_adb_call_a_timeout():
    text = script_text()
    assert "Wait-Job $job -Timeout" in text
    assert "Stop-Job $job" in text