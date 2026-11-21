import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "host"))

from at2i import imagediff

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "tools" / "sd-win" / "sd-cli.exe"
MODEL = ROOT / "models" / "checkpoints" / "stable-diffusion-v1-5-Q4_0.gguf"
TAE = ROOT / "models" / "vae" / "diffusion_pytorch_model.safetensors"
LORA_DIR = ROOT / "models" / "loras"


def test_the_real_runtime_accepts_the_device_argument_set(tmp_path):
    if not all(path.is_file() for path in (RUNTIME, MODEL, TAE)):
        pytest.skip("host runtime or weights are not fetched")
    if not LORA_DIR.is_dir():
        pytest.skip("lora directory missing")
    out_dir = ROOT / "artifacts" / "contract"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "contract.png"
    proc = subprocess.run(
        [
            str(RUNTIME),
            "-m",
            str(MODEL),
            "--taesd",
            str(TAE),
            "--lora-model-dir",
            str(LORA_DIR),
            "-p",
            "a lovely cat<lora:lcm-lora-sdv1-5:1>",
            "--steps",
            "2",
            "--cfg-scale",
            "1",
            "--backend",
            "cpu",
            "-s",
            "42",
            "-W",
            "512",
            "-H",
            "512",
            "-o",
            str(out),
            "-v",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=900,
    )
    assert proc.returncode == 0, (proc.stdout or "")[-2000:] + (proc.stderr or "")[-2000:]
    assert out.is_file()
    assert out.stat().st_size > 1000
    report = imagediff.compare(str(out), str(out))
    assert report["non_uniform_first"] is True
    out.unlink()


def test_the_real_runtime_rejects_a_backend_it_does_not_know(tmp_path):
    if not RUNTIME.is_file():
        pytest.skip("host runtime is not fetched")
    proc = subprocess.run(
        [str(RUNTIME), "--backend", "not-a-backend", "-p", "x"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert proc.returncode != 0