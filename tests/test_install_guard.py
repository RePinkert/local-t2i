import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "host"))

from at2i import spike


class FakeProc:
    def __init__(self, returncode, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def test_a_conflicting_termux_is_not_replaced_without_asking(monkeypatch, tmp_path):
    apk = tmp_path / "termux.apk"
    apk.write_bytes(b"apk")
    calls = []

    def fake_run(args, timeout=None):
        calls.append(args)
        if args[0] == "install":
            return FakeProc(1, stderr="Failure [INSTALL_FAILED_UPDATE_INCOMPATIBLE]")
        return FakeProc(0)

    monkeypatch.setattr(spike.adb, "run", fake_run)
    try:
        spike.install_termux(apk, replace=False)
    except RuntimeError as error:
        message = str(error)
    else:
        raise AssertionError("expected a refusal")
    assert "--replace-termux" in message
    assert "scripts\\spike.ps1" in message
    assert not any(args[0] == "uninstall" for args in calls)


def test_replacing_a_conflicting_termux_uninstalls_it_first(monkeypatch, tmp_path):
    apk = tmp_path / "termux.apk"
    apk.write_bytes(b"apk")
    calls = []

    def fake_run(args, timeout=None):
        calls.append(args)
        if args[0] == "install" and "-r" in args:
            return FakeProc(1, stderr="Failure [INSTALL_FAILED_UPDATE_INCOMPATIBLE]")
        return FakeProc(0, stdout="Success")

    monkeypatch.setattr(spike.adb, "run", fake_run)
    assert spike.install_termux(apk, replace=True)
    assert any(args[0] == "uninstall" for args in calls)