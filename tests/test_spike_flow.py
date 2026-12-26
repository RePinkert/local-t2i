import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "host"))

import pytest

pytestmark = pytest.mark.skipif(
    os.name == "nt",
    reason="the spike orchestration waits on posix shell steps and real adb timeouts, so it needs a posix host",
)

from at2i import adb
from at2i import png
from at2i import push
from at2i import spike
from at2i import verdict

FAKE_ADB = Path(__file__).resolve().parents[1] / "src" / "host" / "at2i" / "fake_adb.py"




def build_project(tmp_path):
    root = tmp_path / "project"
    (root / "tools").mkdir(parents=True)
    (root / "artifacts" / "host").mkdir(parents=True)
    (root / "src" / "device").mkdir(parents=True)
    (root / "models" / "models").mkdir(parents=True)
    (root / "models" / "tokenizer").mkdir(parents=True)
    source_root = Path(__file__).resolve().parents[1]
    for script in (source_root / "src" / "device").glob("*.sh"):
        shutil.copy(script, root / "src" / "device" / script.name)
    (root / "tools" / "termux-app_arm64-v8a.apk").write_bytes(b"apk")
    (root / "tools" / "sd-cpp-src.zip").write_bytes(b"zip")
    model = root / "models" / "models" / "MOSS-Image-SFT-Q4_K.gguf"
    model.write_bytes(b"gguf-bytes")
    llm = root / "models" / "models" / "Qwen3.5-9B-UD-IQ2_XXS.gguf"
    llm.write_bytes(b"llm-bytes")
    vae = root / "models" / "models" / "flux2-vae_small.safetensors"
    vae.write_bytes(b"vae-bytes")
    tok = root / "models" / "tokenizer" / "tokenizer.json"
    tok.write_bytes(b"{}")
    import hashlib

    manifest = {
        "schema": "at2i-models/1",
        "entries": [
            {
                "id": "moss-image-sft-q4-k-gguf",
                "role": "diffusion-model-gguf",
                "file": model.name,
                "url": "https://example.invalid/model.gguf",
                "size_bytes": model.stat().st_size,
                "sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
                "license": "test",
                "note": "test",
            },
            {
                "id": "qwen3-5-9b-iq2-xxs-gguf",
                "role": "text-encoder-gguf",
                "file": llm.name,
                "url": "https://example.invalid/llm.gguf",
                "size_bytes": llm.stat().st_size,
                "sha256": hashlib.sha256(llm.read_bytes()).hexdigest(),
                "license": "test",
                "note": "test",
            },
            {
                "id": "flux2-vae-small",
                "role": "vae",
                "file": vae.name,
                "url": "https://example.invalid/vae.safetensors",
                "size_bytes": vae.stat().st_size,
                "sha256": hashlib.sha256(vae.read_bytes()).hexdigest(),
                "license": "test",
                "note": "test",
            },
            {
                "id": "moss-image-tokenizer",
                "role": "tokenizer",
                "file": tok.name,
                "url": "https://example.invalid/tokenizer.json",
                "size_bytes": tok.stat().st_size,
                "sha256": hashlib.sha256(tok.read_bytes()).hexdigest(),
                "license": "test",
                "note": "test",
            },
        ],
    }
    (root / "models" / "models.manifest.json").write_text(__import__("json").dumps(manifest), encoding="utf-8")
    return root


def make_reference(root):
    width = 32
    height = 32
    pixels = bytearray()
    for row in range(height):
        for column in range(width):
            value = max(0, min(255, int((row + column) * 4)))
            pixels += bytes((value, value, value))
    path = Path(root) / "artifacts" / "host" / "host-ref.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    png.write_rgb(path, width, height, bytes(pixels))
    return path


def fake_env(monkeypatch, tmp_path, sandbox, device_png=""):
    monkeypatch.setenv("FAKE_SANDBOX", str(sandbox))
    monkeypatch.setenv("FAKE_SH", shutil.which("sh") or r"C:\Program Files\Git\bin\sh.exe")
    monkeypatch.setenv("FAKE_DEVICE_PNG", device_png)

def test_spike_runs_end_to_end_against_a_fake_tablet(tmp_path, monkeypatch):
    root = build_project(tmp_path)
    reference = make_reference(root)
    sandbox = tmp_path / "sandbox"
    (sandbox / "home").mkdir(parents=True)
    fake_env(monkeypatch, tmp_path, sandbox, str(reference))
    monkeypatch.setattr(adb, "COMMAND", [sys.executable, str(FAKE_ADB)])
    monkeypatch.setattr(spike, "ROOT", root)
    monkeypatch.setattr(spike, "ARTIFACTS", root / "artifacts" / "spike")
    monkeypatch.setattr(spike, "BACKGROUND_SETTLE_SECONDS", 1)
    monkeypatch.setattr(spike, "TERMUX_LAUNCH_SETTLE_SECONDS", 0)
    assert spike.main(["--skip-vulkan", "--termux-timeout", "20"]) == 0
    summary = __import__("json").loads((root / "artifacts" / "spike" / "summary.json").read_text(encoding="utf-8"))
    names = [entry["name"] for entry in summary["steps"]]
    assert "authorize" in names
    assert "push-bootstrap.sh" in names
    assert "weight-moss-image-sft-q4-k-gguf" in names
    assert "cpu-baseline" in names
    assert summary["weights"]["moss-image-sft-q4-k-gguf"]["matched"] is True
    assert summary["weights"]["qwen3-5-9b-iq2-xxs-gguf"]["matched"] is True
    assert summary["weights"]["flux2-vae-small"]["matched"] is True
    assert summary["weights"]["moss-image-tokenizer"]["matched"] is True
    assert (root / "artifacts" / "spike" / "summary.json").is_file()
    assert (root / "artifacts" / "spike" / "device-facts.txt").is_file()
    assert (root / "artifacts" / "spike" / "doctor.json").is_file()
    assert summary["device_facts"]["gpu"] is not None
    order = [entry["name"] for entry in summary["steps"]]
    assert order.index("weight-moss-image-sft-q4-k-gguf") < order.index("bootstrap")
    states = {entry["name"]: entry["state"] for entry in summary["steps"]}
    assert states["space"] == "ok"
    assert summary["space"]["available_bytes"] == 93 * 1024 ** 3


def test_spike_measures_the_vulkan_backend_when_the_device_built_it(tmp_path, monkeypatch):
    root = build_project(tmp_path)
    reference = make_reference(root)
    sandbox = tmp_path / "sandbox"
    (sandbox / "home").mkdir(parents=True)
    fake_env(monkeypatch, tmp_path, sandbox, str(reference))
    monkeypatch.setattr(adb, "COMMAND", [sys.executable, str(FAKE_ADB)])
    monkeypatch.setattr(spike, "ROOT", root)
    monkeypatch.setattr(spike, "ARTIFACTS", root / "artifacts" / "spike")
    monkeypatch.setattr(spike, "BACKGROUND_SETTLE_SECONDS", 1)
    monkeypatch.setattr(spike, "TERMUX_LAUNCH_SETTLE_SECONDS", 0)
    assert spike.main(["--termux-timeout", "20"]) == 0
    summary = __import__("json").loads((root / "artifacts" / "spike" / "summary.json").read_text(encoding="utf-8"))
    states = {entry["name"]: entry["state"] for entry in summary["steps"]}
    assert states["vulkan-probe"] == "ok"
    assert summary["vulkan"]["log"]["total_seconds"] == 7.0
    assert (root / "artifacts" / "spike" / "vulkan-devices.log").is_file()


def test_spike_falls_back_to_the_main_activity_when_the_run_activity_is_blocked(tmp_path, monkeypatch):
    root = build_project(tmp_path)
    reference = make_reference(root)
    sandbox = tmp_path / "sandbox"
    (sandbox / "home").mkdir(parents=True)
    fake_env(monkeypatch, tmp_path, sandbox, str(reference))
    monkeypatch.setenv("FAKE_FAIL_ACTIVITY", "RunActivity")
    monkeypatch.setattr(adb, "COMMAND", [sys.executable, str(FAKE_ADB)])
    monkeypatch.setattr(spike, "ROOT", root)
    monkeypatch.setattr(spike, "ARTIFACTS", root / "artifacts" / "spike")
    monkeypatch.setattr(spike, "LAUNCH_CONFIRM_TIMEOUT", 3)
    monkeypatch.setattr(spike, "BACKGROUND_SETTLE_SECONDS", 1)
    monkeypatch.setattr(spike, "TERMUX_LAUNCH_SETTLE_SECONDS", 0)
    assert spike.main(["--skip-vulkan", "--termux-timeout", "20"]) == 0
    summary = __import__("json").loads((root / "artifacts" / "spike" / "summary.json").read_text(encoding="utf-8"))
    states = {entry["name"]: entry["state"] for entry in summary["steps"]}
    assert states["bootstrap"] == "ok"
    assert states["cpu-baseline"] == "ok"


def test_a_binary_push_replaces_the_target_in_one_go(tmp_path, monkeypatch):
    sandbox = tmp_path / "sandbox"
    (sandbox / "home").mkdir(parents=True)
    fake_env(monkeypatch, tmp_path, sandbox)
    monkeypatch.setattr(adb, "COMMAND", [sys.executable, str(FAKE_ADB)])
    source = tmp_path / "payload.bin"
    source.write_bytes(b"0123456789" * 100)
    target = "files/home/.local/at2i/payload.bin"
    partial = sandbox / "home" / target
    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.write_bytes(b"0123456789" * 40)
    size, complete = push.push_file_resumable(source, target, chunk_size=256)
    assert complete is True
    assert size == 1000
    assert partial.read_bytes() == b"0123456789" * 100
