import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "host"))

from at2i import payload

PAYLOAD = ROOT / "artifacts" / "payload"
MANIFEST = ROOT / "models" / "models.manifest.json"


def find_bash():
    found = shutil.which("bash")
    if found:
        return found
    for candidate in (r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files\Git\usr\bin\bash.exe"):
        if Path(candidate).is_file():
            return candidate
    return None


def bash_path(path):
    text = Path(path).resolve().as_posix()
    if os.name != "nt":
        return text
    bash = find_bash()
    if not bash:
        return text
    probe = subprocess.run([bash, "-c", "uname -r"], capture_output=True, text=True)
    if "microsoft" not in probe.stdout.lower():
        return text
    return "/mnt/" + text[0].lower() + text[2:]


def build(tmp_path):
    assert payload.main(["--out", str(tmp_path)]) == 0
    return tmp_path


def test_the_payload_carries_the_three_device_files(tmp_path):
    build(tmp_path)
    for name in ("standalone.sh", "serve.py", "weights.env", "payload.tar.gz"):
        assert (tmp_path / name).is_file(), name
        assert (tmp_path / name).stat().st_size > 0


def test_the_weights_list_names_the_url_and_the_checksum(tmp_path):
    build(tmp_path)
    text = (tmp_path / "weights.env").read_text(encoding="utf-8")
    for key in ("MODEL_URL", "MODEL_SHA256", "LLM_URL", "LLM_SHA256", "VAE_URL", "VAE_SHA256", "TOKENIZER_URL", "TOKENIZER_SHA256"):
        assert key + "=" in text, key
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for entry in manifest["entries"]:
        if entry["id"] == "moss-image-sft-q4-k-gguf":
            assert entry["url"] in text
            assert entry["sha256"] in text


def test_the_device_script_accepts_a_local_payload(tmp_path):
    build(tmp_path)
    text = (tmp_path / "standalone.sh").read_text(encoding="utf-8")
    assert "http://*|https://*)" in text
    assert "cp \"$PAYLOAD\" \"$PAYLOAD_DEST\"" in text
    assert "cp \"$WEIGHTS\" \"$WEIGHTS_DEST\"" in text


def test_the_device_script_measures_what_the_host_decides_on(tmp_path):
    build(tmp_path)
    text = (tmp_path / "standalone.sh").read_text(encoding="utf-8")
    for key in ("sampling_seconds", "total_seconds", "peak_rss_kb", "battery_temperature_c"):
        assert key in text, key
    assert "Maximum resident set size" in text


def test_the_lan_service_speaks_the_openai_shape(tmp_path):
    build(tmp_path)
    text = (tmp_path / "serve.py").read_text(encoding="utf-8")
    assert "/v1/images/generations" in text
    assert "b64_json" in text
    assert '"0.0.0.0"' in text


def test_the_device_script_passes_the_shell_syntax_check(tmp_path):
    build(tmp_path)
    bash = find_bash()
    if not bash:
        return
    check = subprocess.run([bash, "-n", bash_path(tmp_path / "standalone.sh")], capture_output=True)
    assert check.returncode == 0, check.stderr.decode("utf-8", "replace")


def test_the_adopt_script_copies_the_key_into_the_project():
    script = (ROOT / "scripts" / "adopt-adb-key.ps1").read_text(encoding="utf-8")
    assert "artifacts\\adbhome\\.android" in script
    assert "adbkey.pub" in script
    assert "Copy-Item $sourceKey $targetKey" in script
