import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "host"))

from at2i import adb
from at2i import push

FAKE_ADB = Path(__file__).resolve().parents[1] / "src" / "host" / "at2i" / "fake_adb.py"


class FakeProc:
    def __init__(self, returncode=0, stdout=b"", stderr=b""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def test_the_parent_directory_is_created_before_a_push(monkeypatch, tmp_path):
    calls = []

    def fake_run_as(command, stdin=None):
        calls.append(command)
        if command.startswith("mkdir -p"):
            return FakeProc(0)
        if command.startswith("cat >"):
            return FakeProc(0)
        if command.startswith("wc -c"):
            return FakeProc(0, stdout=b"12" + bytes([10]))
        return FakeProc(0)

    monkeypatch.setattr(push, "run_as", fake_run_as)
    source = tmp_path / "bootstrap.sh"
    source.write_text("echo hello" + bytes([10]).decode())
    push.push_file(str(source), "files/home/.local/at2i/bootstrap.sh", text=True)
    assert calls[0] == "mkdir -p files/home/.local/at2i"
    assert any(call.startswith("cat > files/home/.local/at2i/bootstrap.sh") for call in calls)


def test_the_parent_directory_is_created_before_a_resumable_push(monkeypatch, tmp_path):
    calls = []

    def fake_run_as(command, stdin=None):
        calls.append(command)
        if command.startswith("mkdir -p"):
            return FakeProc(0)
        if command.startswith("wc -c"):
            return FakeProc(0, stdout=b"0" + bytes([10]))
        return FakeProc(0)

    monkeypatch.setattr(push, "run_as", fake_run_as)
    monkeypatch.setattr(adb, "COMMAND", [sys.executable, str(FAKE_ADB)])
    monkeypatch.setenv("FAKE_SANDBOX", str(tmp_path / "sandbox"))
    monkeypatch.setenv("FAKE_DEVICE_PNG", "")
    source = tmp_path / "weight.gguf"
    source.write_bytes(b"x" * 100)
    push.push_file_resumable(str(source), "files/home/.local/at2i/models/weight.gguf")
    assert calls[0] == "mkdir -p files/home/.local/at2i/models"


def test_a_file_in_the_home_directory_needs_no_parent(monkeypatch):
    calls = []

    def fake_run_as(command, stdin=None):
        calls.append(command)
        return FakeProc(0)

    monkeypatch.setattr(push, "run_as", fake_run_as)
    push.ensure_parent("weights.env")
    assert calls == []
