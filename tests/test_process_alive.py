import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "host"))

from at2i import spike

PS_OUTPUT = """USER           PID  PPID     VSZ    RSS WCHAN            ADDR S
u0_a114       10950 10949 14628412 1748680                  0 S sd-cli
u0_a114       11013 11012 14548536 1864600                  0 R sd-cli
u0_a114       11903  1715 16080032  168056                  0 S com.termux
"""


class FakeProc:
    def __init__(self, stdout=b""):
        self.returncode = 0
        self.stdout = stdout
        self.stderr = b""


def test_a_running_generation_is_seen_by_its_process_name(monkeypatch):
    monkeypatch.setattr(spike.push, "run_as", lambda command: FakeProc(PS_OUTPUT.encode("utf-8")))
    assert spike.device_process_alive() is True


def test_an_idle_device_has_no_generation_running(monkeypatch):
    idle = "u0_a114 11903 1715 16080032 168056 0 S com.termux\n"
    monkeypatch.setattr(spike.push, "run_as", lambda command: FakeProc(idle.encode("utf-8")))
    assert spike.device_process_alive() is False


def test_a_broken_process_list_is_not_a_verdict(monkeypatch):
    monkeypatch.setattr(spike.push, "run_as", lambda command: FakeProc(b""))
    assert spike.device_process_alive() is False