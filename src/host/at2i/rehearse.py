import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from at2i import adb
    from at2i import spike
else:
    from . import adb
    from . import spike

ROOT = Path(__file__).resolve().parents[3]
STUB_FILES = [
    ("models/checkpoints/stable-diffusion-v1-5-Q4_0.gguf", "sd15-q4-0-gguf", "checkpoint-gguf", b"gguf-stub"),
    ("models/vae/diffusion_pytorch_model.safetensors", "taesd", "vae", b"vae-stub"),
    ("models/loras/lcm-lora-sdv1-5.safetensors", "lcm-lora-sdv1-5", "lora", b"lora-stub"),
]


def build_sandbox(target):
    target = Path(target)
    (target / "tools").mkdir(parents=True, exist_ok=True)
    (target / "artifacts" / "host").mkdir(parents=True, exist_ok=True)
    (target / "src" / "device").mkdir(parents=True, exist_ok=True)
    for script in (ROOT / "src" / "device").glob("*.sh"):
        shutil.copy(script, target / "src" / "device" / script.name)
    (target / "tools" / "termux-app_arm64-v8a.apk").write_bytes(b"apk-stub")
    (target / "tools" / "sd-cpp-src.zip").write_bytes(b"zip-stub")
    entries = []
    for relative, model_id, role, payload in STUB_FILES:
        path = target / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        entries.append(
            {
                "id": model_id,
                "role": role,
                "file": path.name,
                "url": "https://example.invalid/%s" % path.name,
                "size_bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "license": "rehearsal stub",
                "note": "rehearsal stub",
            }
        )
    manifest = {"schema": "at2i-models/1", "entries": entries}
    (target / "models" / "models.manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return target


def make_reference(target):
    from at2i import png

    width = 32
    height = 32
    pixels = bytearray()
    for row in range(height):
        for column in range(width):
            value = max(0, min(255, int((row + column) * 4)))
            pixels += bytes((value, value, value))
    path = Path(target) / "artifacts" / "host" / "host-ref.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    png.write_rgb(path, width, height, bytes(pixels))
    return path


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "artifacts" / "rehearsal"))
    args = parser.parse_args(argv)
    out = Path(args.out)
    sandbox = out / "sandbox"
    project = build_sandbox(out / "project")
    reference = make_reference(project)
    os.environ["FAKE_SANDBOX"] = str(sandbox)
    os.environ["FAKE_SH"] = shutil.which("sh") or r"C:\Program Files\Git\bin\sh.exe"
    os.environ["FAKE_DEVICE_PNG"] = str(reference)
    adb.COMMAND = [sys.executable, str(ROOT / "src" / "host" / "at2i" / "fake_adb.py")]
    spike.ROOT = project
    spike.ARTIFACTS = project / "artifacts" / "spike"
    code = spike.main(["--skip-vulkan", "--termux-timeout", "20"])
    print("rehearsal exit code: %d" % code)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
