import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JDK = ROOT / "tools" / "apk" / "jdk17"
WORK = ROOT / "artifacts" / "java-check"


def host_javac():
    if JDK.is_dir():
        candidate = next(JDK.glob("*/bin/javac.exe"), None)
        if candidate:
            return candidate
    found = shutil.which("javac")
    if found:
        return Path(found)
    return None


def test_the_node_reads_a_body_that_carries_a_byte_order_mark():
    javac = host_javac()
    if javac is None:
        pytest.skip("no javac on this machine")
    WORK.mkdir(parents=True, exist_ok=True)
    classes = WORK / "classes"
    if classes.exists():
        shutil.rmtree(classes)
    classes.mkdir(parents=True, exist_ok=True)
    sources = [
        ROOT / "src" / "apk" / "node" / "com" / "at2i" / "node" / "TinyHttp.java",
        ROOT / "tests" / "java" / "TinyHttpCheck.java",
    ]
    compiled = subprocess.run(
        [str(javac), "-encoding", "UTF-8", "-d", str(classes)] + [str(source) for source in sources],
        capture_output=True,
        text=True,
    )
    assert compiled.returncode == 0, compiled.stderr
    java = javac.parent / "java.exe"
    ran = subprocess.run(
        [str(java), "-cp", str(classes), "TinyHttpCheck"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert "OK" in ran.stdout


import pytest
