import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "host"))

import pytest

from at2i import push

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted((ROOT / "src" / "device").glob("*.sh"))
BASH = shutil.which("bash") or r"C:\Program Files\Git\bin\bash.exe"

_WSL = None


def bash_path(path):
    global _WSL
    text = Path(path).resolve().as_posix()
    if os.name != "nt":
        return text
    if _WSL is None:
        probe = subprocess.run([BASH, "-c", "uname -r"], capture_output=True, text=True)
        _WSL = "microsoft" in probe.stdout.lower()
    if not _WSL:
        return text
    return "/mnt/" + text[0].lower() + text[2:]


def test_there_are_device_scripts_to_check():
    assert SCRIPTS


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda item: item.name)
def test_device_script_parses_as_shell(script, tmp_path):
    if not Path(BASH).is_file():
        pytest.skip("no bash available")
    target = tmp_path / script.name
    target.write_bytes(push.normalize_text(script.read_bytes()))
    proc = subprocess.run([BASH, "-n", bash_path(target)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda item: item.name)
def test_device_script_survives_a_crlf_checkout(script):
    payload = script.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    assert b"\r" in payload
    assert b"\r" not in push.normalize_text(payload)


def test_normalize_text_keeps_lf_only():
    assert push.normalize_text(b"a\r\nb\n") == b"a\nb\n"
