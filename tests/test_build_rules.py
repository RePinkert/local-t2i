import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "scripts" / "build-apk.ps1"
OPENCL = ROOT / "scripts" / "build-android-opencl.ps1"
RUNTIME = ROOT / "scripts" / "build-android-runtime.ps1"


def read(path):
    return path.read_text(encoding="utf-8")


def test_the_apk_drops_the_previous_runtime_entry():
    text = read(BUILD)
    assert "$old.Delete()" in text
    assert "-like 'lib/*'" in text
    assert "-like '*.dex'" in text


def test_the_apk_ships_one_runtime_and_only_the_npu_modules_beside_it():
    text = read(BUILD)
    assert "the apk must carry the runtime as lib/arm64-v8a/libat2isd.so" in text
    assert "$hexNames -contains $name" in text
    assert "$shippedSize -ne $wanted" in text
    assert "artifacts\\at2i.apk" in text


def test_an_empty_apk_fails_the_build():
    assert "$size -lt 10000" in read(BUILD)


def test_the_debug_keystore_is_reused_not_reborn():
    text = read(BUILD)
    assert "Test-Path $keystore" in text
    assert text.index("Test-Path $keystore") < text.index("keytool -genkeypair")


def test_javac_is_always_asked_for_utf_8():
    assert "-encoding UTF-8" in read(BUILD)


def test_the_manifest_is_read_as_utf_8():
    text = read(BUILD)
    assert "-Raw -Encoding UTF8" in text
    assert 'android:label="([^"\\r\\n]+)"' in text


def test_the_cross_build_pins_the_cmake_the_ndk_accepts():
    text = read(RUNTIME)
    assert "cmake-3.22.1-windows-x86_64" in text
    assert "android.toolchain.cmake" in text


def test_the_opencl_codegen_runs_with_pythonutf8():
    assert "$env:PYTHONUTF8 = '1'" in read(OPENCL)


def test_no_build_script_reaches_for_gradle():
    for path in (BUILD, OPENCL, RUNTIME):
        assert "gradle" not in read(path).lower(), path
