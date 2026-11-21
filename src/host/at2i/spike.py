import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from at2i import adb
    from at2i import imagediff
    from at2i import push
else:
    from . import adb
    from . import imagediff
    from . import push

ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS = ROOT / "artifacts" / "spike"
APP_HOME = push.HOME
RUN_ACTIVITY = "com.termux/.app.RunActivity"


def step(name, state, detail=""):
    print("[%s] %s %s" % (state, name, detail), flush=True)
    return {"name": name, "state": state, "detail": detail}


def launch_termux_script(script_rel):
    absolute = "/data/data/com.termux/" + script_rel
    quoted = (
        "am start -n %s "
        "-e com.termux.RUN_COMMAND_PATH /data/data/com.termux/files/usr/bin/sh "
        "-e com.termux.RUN_COMMAND_ARGUMENTS %s "
        "-e com.termux.RUN_COMMAND_WORKDIR /data/data/com.termux/files/home/.local/at2i "
        "-e com.termux.RUN_COMMAND_BACKGROUND true"
    ) % (RUN_ACTIVITY, absolute)
    return adb.run(["shell", quoted])


def wait_for(rel, timeout_s, interval=20):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if push.exists(rel):
            return True
        time.sleep(interval)
    return False


def install_termux(apk_path):
    proc = adb.run(["install", "-r", "-g", str(apk_path)], timeout=600)
    text = (proc.stdout + proc.stderr).strip()
    if proc.returncode != 0:
        raise RuntimeError("termux install failed: %s" % text)
    return text


def push_device_script(name):
    source = ROOT / "src" / "device" / name
    dest = "%s/%s" % (APP_HOME, name)
    size = push.push_file(source, dest)
    return dest, size


def parse_log(text):
    out = {"sampling_seconds": None, "decode_seconds": None, "total_seconds": None, "peak_rss_kb": None}
    for line in text.splitlines():
        line = line.strip()
        if "sampling completed, taking" in line:
            out["sampling_seconds"] = float(line.split("taking")[1].split("s")[0])
        elif "latent 1 decoded, taking" in line:
            out["decode_seconds"] = float(line.split("taking")[1].split("s")[0])
        elif "generate_image completed in" in line:
            out["total_seconds"] = float(line.split("completed in")[1].split("s")[0])
        elif "Maximum resident set size (kbytes)" in line:
            out["peak_rss_kb"] = int(line.split(":")[1].strip())
    return out


def pull_log(rel):
    proc = push.run_as("cat %s" % rel)
    return proc.stdout.decode("utf-8", "replace")


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--skip-weights", action="store_true")
    parser.add_argument("--bootstrap-timeout", type=int, default=3600)
    args = parser.parse_args(argv)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    summary = {"schema": "at2i-spike/1", "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "steps": []}

    serial = adb.authorized_serial()
    summary["serial"] = serial
    summary["steps"].append(step("authorize", "ok", serial))

    if not args.skip_install:
        apk = ROOT / "tools" / "termux-app_arm64-v8a.apk"
        if not apk.is_file():
            summary["steps"].append(step("install-termux", "fail", "apk missing, run fetch step"))
            return finish(summary)
        summary["steps"].append(step("install-termux", "ok", install_termux(apk)))
        adb.run(["shell", "am start -n com.termux/.app.TermuxActivity"])
        time.sleep(15)
        summary["steps"].append(step("launch-termux", "ok", "activity started once"))

    for name in ("bootstrap.sh", "cpu-baseline.sh", "vulkan-probe.sh"):
        dest, size = push_device_script(name)
        summary["steps"].append(step("push-%s" % name, "ok", "%s %s bytes" % (dest, size)))

    push.mkdirs("%s/out" % APP_HOME)
    launch_termux_script("%s/bootstrap.sh" % APP_HOME)
    summary["steps"].append(step("bootstrap", "run", "waiting"))
    if not wait_for("%s/out/bootstrap.done" % APP_HOME, args.bootstrap_timeout):
        summary["steps"].append(step("bootstrap", "fail", "timeout"))
        return finish(summary)
    summary["steps"].append(step("bootstrap", "ok"))

    if not args.skip_weights:
        weights = [
            ("models/checkpoints/stable-diffusion-v1-5-Q4_0.gguf", "sd15-q4-0-gguf"),
            ("models/vae/diffusion_pytorch_model.safetensors", "taesd"),
            ("models/loras/lcm-lora-sdv1-5.safetensors", "lcm-lora-sdv1-5"),
        ]
        for dest_rel, model_id in weights:
            source = ROOT / "models" / dest_rel
            if not source.is_file():
                summary["steps"].append(step("weight-%s" % model_id, "fail", "missing on host"))
                continue
            size = push.push_file(source, "%s/%s" % (APP_HOME, dest_rel))
            summary["steps"].append(step("weight-%s" % model_id, "ok", "%s bytes" % size))

    launch_termux_script("%s/cpu-baseline.sh" % APP_HOME)
    summary["steps"].append(step("cpu-baseline", "run", "waiting"))
    if not wait_for("%s/out/cpu-baseline.done" % APP_HOME, 3600):
        summary["steps"].append(step("cpu-baseline", "fail", "timeout"))
        return finish(summary)
    summary["steps"].append(step("cpu-baseline", "ok"))

    log_text = pull_log("%s/out/device-ref.log" % APP_HOME)
    (ARTIFACTS / "device-ref.log").write_text(log_text, encoding="utf-8")
    summary["device"] = parse_log(log_text)

    local_png = ARTIFACTS / "device-ref.png"
    size = push.pull_file("%s/out/device-ref.png" % APP_HOME, local_png)
    summary["steps"].append(step("pull-image", "ok", "%s bytes" % size))

    reference = ROOT / "artifacts" / "host" / "host-ref.png"
    if reference.is_file() and local_png.is_file():
        diff = imagediff.compare(str(reference), str(local_png))
        summary["host_vs_device"] = diff
        summary["steps"].append(step("compare", "ok" if diff["within_tolerance"] else "warn", "mae %s" % diff.get("mae")))

    (ARTIFACTS / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def finish(summary):
    (ARTIFACTS / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
