import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash") or r"C:\Program Files\Git\bin\bash.exe"
SCRIPT = ROOT / "src" / "device" / "cpu-baseline.sh"

FAKE_TIME = """#!/bin/sh
if [ "$1" = "-v" ]; then
  shift
fi
printf '%s\\n' "$@" > "$AT2I_TIME_ARGS"
exec "$@"
"""

FAKE_SD = """#!/bin/sh
printf '%s\\n' "$@" > "$AT2I_SD_ARGS"
exit 0
"""

FAKE_SD_APPEND = """#!/bin/sh
printf '%s\\n' '---' >> "$AT2I_SD_ARGS"
printf '%s\\n' "$@" >> "$AT2I_SD_ARGS"
exit 0
"""


def make_tree(tmp_path, sd_body=FAKE_SD):
    home = tmp_path / "home"
    base = home / ".local" / "at2i"
    binary_dir = base / "src" / "stable-diffusion.cpp" / "build" / "bin"
    binary_dir.mkdir(parents=True)
    for folder in ("out", "models/checkpoints", "models/vae", "models/loras"):
        (base / folder).mkdir(parents=True, exist_ok=True)
    (base / "models" / "checkpoints" / "stable-diffusion-v1-5-Q4_0.gguf").write_bytes(b"stub")
    (base / "models" / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"stub")
    (base / "models" / "loras" / "lcm-lora-sdv1-5.safetensors").write_bytes(b"stub")
    prefix = tmp_path / "prefix"
    (prefix / "bin").mkdir(parents=True)
    for name, body in (("time", FAKE_TIME), ("sd", sd_body)):
        target = prefix / "bin" / name if name == "time" else binary_dir / name
        target.write_text(body, encoding="utf-8")
        os.chmod(target, 0o755)
    return home, prefix, base


def read_lines(path):
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_cpu_baseline_script_wires_the_runtime_arguments(tmp_path):
    if not Path(BASH).is_file():
        pytest.skip("no bash available")
    home, prefix, base = make_tree(tmp_path)
    args_file = tmp_path / "sd-args.txt"
    time_args_file = tmp_path / "time-args.txt"
    env = dict(os.environ)
    env["HOME"] = str(home)
    env["PREFIX"] = str(prefix)
    env["AT2I_SD_ARGS"] = str(args_file)
    env["AT2I_TIME_ARGS"] = str(time_args_file)
    proc = subprocess.run([BASH, str(SCRIPT)], capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stderr
    args = read_lines(args_file)
    assert "-m" in args
    assert args[args.index("-m") + 1].endswith("stable-diffusion-v1-5-Q4_0.gguf")
    assert "--taesd" in args
    assert args[args.index("--taesd") + 1].endswith("diffusion_pytorch_model.safetensors")
    assert "--lora-model-dir" in args
    assert "--steps" in args
    assert args[args.index("--steps") + 1] == "4"
    assert args[args.index("--cfg-scale") + 1] == "1"
    assert args[args.index("-s") + 1] == "42"
    assert args[args.index("-W") + 1] == "512"
    assert args[args.index("-H") + 1] == "512"
    assert args[args.index("--backend") + 1] == "cpu"
    prompt = args[args.index("-p") + 1]
    assert "<lora:lcm-lora-sdv1-5:1>" in prompt
    assert args[args.index("-o") + 1].endswith("device-ref.png")
    assert time_args_file.is_file()
    assert (base / "out" / "cpu-baseline.done").is_file()


def test_thermal_script_runs_ten_images_with_rising_seeds(tmp_path):
    if not Path(BASH).is_file():
        pytest.skip("no bash available")
    home, prefix, base = make_tree(tmp_path, FAKE_SD_APPEND)
    args_file = tmp_path / "sd-args.txt"
    time_args_file = tmp_path / "time-args.txt"
    env = dict(os.environ)
    env["HOME"] = str(home)
    env["PREFIX"] = str(prefix)
    env["AT2I_SD_ARGS"] = str(args_file)
    env["AT2I_TIME_ARGS"] = str(time_args_file)
    proc = subprocess.run([BASH, str(ROOT / "src" / "device" / "thermal-run.sh")], capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stderr
    blocks = []
    current = []
    for line in read_lines(args_file):
        if line == "---":
            if current:
                blocks.append(current)
            current = []
        else:
            current.append(line)
    if current:
        blocks.append(current)
    assert len(blocks) == 10
    for index, block in enumerate(blocks, start=1):
        assert block[block.index("-s") + 1] == str(index)
    log = (base / "out" / "thermal.log").read_text(encoding="utf-8")
    assert log.count("iteration ") == 10
    assert (base / "out" / "thermal.done").is_file()
