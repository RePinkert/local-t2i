import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".ps1", ".sh", ".java", ".html", ".js", ".cmd", ".bat", ".vbs", ".css", ".xml", ".txt"}
BANNED_TEMP_TOKENS = (
    "GetTempPath",
    "GetTempFileName",
    "gettempdir",
    "mkdtemp",
    "mkstemp",
    "NamedTemporaryFile",
    "TemporaryDirectory",
    "%TEMP%",
    "%TMP%",
)


def product_files():
    for folder in ("scripts", "src"):
        for path in sorted((ROOT / folder).rglob("*")):
            if path.is_file() and path.suffix.lower() in TEXT_SUFFIXES:
                yield path


def read(path):
    return path.read_text(encoding="utf-8", errors="replace")


def test_no_code_takes_the_system_temp_for_its_outputs():
    for path in product_files():
        body = read(path)
        for token in BANNED_TEMP_TOKENS:
            assert token not in body, "%s reaches for the shared temp through %s" % (path, token)


def test_every_temp_override_points_into_the_project():
    for path in (ROOT / "scripts").glob("*.ps1"):
        body = read(path)
        if "$env:TEMP" not in body:
            continue
        assert "artifacts\\tmp" in body, path


def test_the_phantom_vendor_keys_name_is_gone():
    for path in product_files():
        assert "ANDROID_VENDOR_KEYS" not in read(path), path


def test_the_adb_wrapper_and_the_python_side_supply_the_vendor_keys():
    wrapper = read(ROOT / "scripts" / "adb.ps1")
    module = read(ROOT / "src" / "host" / "at2i" / "adb.py")
    assert "ADB_VENDOR_KEYS" in wrapper
    assert "ADB_VENDOR_KEYS" in module


def test_device_scripts_detect_the_termux_home_themselves():
    for path in (ROOT / "src" / "device").glob("*.sh"):
        assert "/data/data/com.termux/files/home" in read(path), path


def test_binary_pulls_go_through_base64():
    for name in ("gallery_sync.py", "push.py"):
        body = read(ROOT / "src" / "host" / "at2i" / name)
        assert "base64" in body, name
        assert "b64decode" in body, name


def test_the_host_spool_stays_inside_the_project():
    body = read(ROOT / "src" / "host" / "at2i" / "push.py")
    assert "tempfile.TemporaryFile(dir=str(adb.TMP))" in body


def test_no_host_script_redirects_the_adb_output_into_a_file():
    quoted = re.compile(r"\"[^\"]*\"|'[^']*'")
    pattern = re.compile(r"adb[^\n]*shell[^\n]*>\s*[^&\s|]", re.IGNORECASE)
    for path in (ROOT / "scripts").glob("*.ps1"):
        for line in read(path).splitlines():
            outside = quoted.sub("", line)
            assert not pattern.search(outside), "%s: %s" % (path, line.strip())


def test_the_unattended_pipeline_never_types_into_input_boxes():
    for name in ("autorun.ps1", "wait-and-spike.ps1", "watch-usb.ps1", "spike.ps1"):
        assert "input text" not in read(ROOT / "scripts" / name), name
    for path in (ROOT / "src" / "host").rglob("*.py"):
        assert "input text" not in read(path), path


def test_every_source_file_is_strict_utf8_without_a_byte_order_mark():
    for folder in ("scripts", "src", "tests", "hooks"):
        for path in sorted((ROOT / folder).rglob("*")):
            if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
                continue
            raw = path.read_bytes()
            assert not raw.startswith(b"\xef\xbb\xbf"), path
            try:
                raw.decode("utf-8")
            except UnicodeDecodeError:
                raise AssertionError("%s is not utf-8" % path)
