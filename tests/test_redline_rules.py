import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "host"))

from at2i import adb

TEXT_SUFFIXES = {".py", ".ps1", ".sh", ".java", ".html", ".js", ".cmd", ".bat", ".vbs", ".css", ".xml"}
RED_LINE_PATTERNS = {
    "adb root": re.compile(r"adb\s+root"),
    "magisk": re.compile(r"magisk", re.IGNORECASE),
    "fastboot flash": re.compile(r"fastboot\s+flash"),
    "BOOT_COMPLETED": re.compile(r"BOOT_COMPLETED"),
    "pm enable": re.compile(r"pm\s+enable"),
    "termux-boot": re.compile(r"termux-boot"),
    "su": re.compile(r"(?<![A-Za-z0-9_])su(?![A-Za-z0-9_])"),
}


def product_files():
    for folder in ("scripts", "src"):
        for path in sorted((ROOT / folder).rglob("*")):
            if path.is_file() and path.suffix.lower() in TEXT_SUFFIXES:
                yield path


def read(path):
    return path.read_text(encoding="utf-8", errors="replace")


def test_the_red_line_tokens_never_appear_in_the_code():
    for path in product_files():
        body = read(path)
        for label, pattern in RED_LINE_PATTERNS.items():
            assert not pattern.search(body), "%s carries the red line token %s" % (path, label)


def test_the_wake_lock_always_comes_with_a_wake_unlock():
    for path in product_files():
        body = read(path)
        if "termux-wake-lock" in body:
            assert "termux-wake-unlock" in body, path


def test_facts_never_come_from_dumpsys_meminfo_or_sys_class_thermal():
    for path in product_files():
        body = read(path)
        assert "dumpsys meminfo" not in body, path
        assert "/sys/class/thermal" not in body, path


def test_a_usb_serial_passes_the_gate():
    original = adb.devices
    adb.devices = lambda: [{"serial": "b0b9a45b", "state": "device"}]
    try:
        assert adb.authorized_serial() == "b0b9a45b"
    finally:
        adb.devices = original


def test_the_host_refuses_wireless_serials_unless_the_valve_is_open():
    original = adb.devices
    adb.devices = lambda: [{"serial": "192.168.0.9:5555", "state": "device"}]
    try:
        try:
            adb.authorized_serial()
        except adb.AdbError:
            pass
        else:
            raise AssertionError("a wireless serial must be refused")
        import os

        os.environ["AT2I_ALLOW_WIRELESS"] = "1"
        try:
            assert adb.authorized_serial() == "192.168.0.9:5555"
        finally:
            del os.environ["AT2I_ALLOW_WIRELESS"]
    finally:
        adb.devices = original
