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
    from at2i import doctor
    from at2i import imagediff
    from at2i import parsing
    from at2i import push
else:
    from . import adb
    from . import doctor
    from . import imagediff
    from . import parsing
    from . import push

ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS = ROOT / "artifacts" / "spike"
APP_HOME = push.HOME
RUN_ACTIVITY = "com.termux/.app.RunActivity"
MAIN_ACTIVITY = "com.termux/.app.TermuxActivity"
LAUNCH_CONFIRM_TIMEOUT = 45
BACKGROUND_SETTLE_SECONDS = 25
TERMUX_LAUNCH_SETTLE_SECONDS = 15


def step(name, state, detail=""):
    print("[%s] %s %s" % (state, name, detail), flush=True)
    return {"name": name, "state": state, "detail": detail}


def launch_command(script_rel, activity=RUN_ACTIVITY):
    absolute = "/data/data/com.termux/" + script_rel
    if activity == MAIN_ACTIVITY:
        return "am start -n %s" % activity
    return (
        "am broadcast -n com.termux/.app.RunCommandService -a com.termux.RUN_COMMAND "
        "--es com.termux.RUN_COMMAND_PATH /data/data/com.termux/files/usr/bin/sh "
        "--es com.termux.RUN_COMMAND_ARGUMENTS %s "
        "--es com.termux.RUN_COMMAND_WORKDIR /data/data/com.termux/files/home/.local/at2i "
        "--ez com.termux.RUN_COMMAND_BACKGROUND true"
    ) % absolute


def run_as_script(script_rel, log_name):
    return (
        "nohup sh %s > %s/out/%s.log 2>&1 &" % (script_rel, APP_HOME, log_name)
    )


def launch_termux_script(script_rel, activity=RUN_ACTIVITY):
    if activity == MAIN_ACTIVITY:
        return adb.run(["shell", launch_command(script_rel, activity)])
    proc = push.run_as(run_as_script(script_rel, Path(script_rel).name))
    return proc


def launch_and_confirm(script_name, timeout_s=120):
    marker = "%s/out/%s.started" % (APP_HOME, script_name)
    push.run_as("rm -f %s" % marker)
    outputs = []
    proc = launch_termux_script("%s/%s" % (APP_HOME, script_name), RUN_ACTIVITY)
    outputs.append(as_text(proc))
    if wait_for(marker, LAUNCH_CONFIRM_TIMEOUT, interval=5):
        return True, " | ".join(part for part in outputs if part)
    fallback = launch_termux_script("%s/%s" % (APP_HOME, script_name), MAIN_ACTIVITY)
    outputs.append(as_text(fallback))
    if wait_for(marker, timeout_s, interval=5):
        return True, " | ".join(part for part in outputs if part)
    return False, " | ".join(part for part in outputs if part)


def as_text(proc):
    raw = proc.stdout + proc.stderr
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "replace")
    return raw.strip()


def wait_for(rel, timeout_s, interval=20):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if push.exists(rel):
            return True
        time.sleep(interval)
    return False


def install_termux(apk_path, replace=False):
    proc = adb.run(["install", "-r", "-g", str(apk_path)], timeout=600)
    text = (proc.stdout + proc.stderr).strip()
    if proc.returncode == 0:
        return text
    if "INSTALL_FAILED_UPDATE_INCOMPATIBLE" in text:
        if not replace:
            raise RuntimeError(
                "a termux signed with another key is already installed, "
                "rerun with scripts\\spike.ps1 --replace-termux to uninstall it"
            )
        adb.run(["uninstall", "com.termux"], timeout=300)
        proc = adb.run(["install", "-g", str(apk_path)], timeout=600)
        text = (proc.stdout + proc.stderr).strip()
    if proc.returncode != 0:
        raise RuntimeError("termux install failed: %s" % text)
    return text


def wait_for_termux_home(timeout_s=180):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        proc = push.run_as("ls files/home")
        if proc.returncode == 0:
            return True
        adb.run(["shell", "am start -n com.termux/.app.TermuxActivity"])
        time.sleep(15)
    return False


def push_device_script(name):
    source = ROOT / "src" / "device" / name
    dest = "%s/%s" % (APP_HOME, name)
    size = push.push_file(source, dest, text=True)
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


def battery_temperature():
    proc = adb.run(["shell", "dumpsys battery"])
    for line in proc.stdout.splitlines():
        if "temperature:" in line:
            try:
                return int(line.split(":")[1].strip()) / 10.0
            except ValueError:
                return None
    return None


def sample_battery_temperature(max_seconds, interval=15, stop_marker=None):
    series = []
    deadline = time.time() + max_seconds
    while time.time() < deadline:
        value = battery_temperature()
        if value is not None:
            series.append({"at": time.strftime("%H:%M:%S"), "temperature_c": value})
        if stop_marker and push.exists(stop_marker):
            break
        time.sleep(interval)
    return series


def parse_thermal_log(text):
    iterations = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[0] == "iteration" and parts[2] == "ms":
            try:
                iterations.append({"iteration": int(parts[1]), "ms": int(parts[3])})
            except ValueError:
                continue
    return iterations


def run_thermal_loop(timeout_s=3600):
    launch_and_confirm("thermal-run.sh")
    series = sample_battery_temperature(timeout_s, 15, "%s/out/thermal.done" % APP_HOME)
    done = wait_for("%s/out/thermal.done" % APP_HOME, 120)
    log_text = pull_log("%s/out/thermal.log" % APP_HOME)
    (ARTIFACTS / "thermal.log").write_text(log_text, encoding="utf-8")
    (ARTIFACTS / "thermal-temp.json").write_text(json.dumps(series, indent=2), encoding="utf-8")
    iterations = parse_thermal_log(log_text)
    return done, iterations, series


def device_process_alive():
    proc = push.run_as("ps -A")
    if proc.returncode != 0:
        return None
    for line in proc.stdout.decode("utf-8", "replace").splitlines():
        parts = line.split()
        if not parts:
            continue
        name = parts[-1]
        if name in ("sd", "sd-cli"):
            return True
    return False


def run_background_kill_test(timeout_s=1800):
    push.run_as("rm -f %s/out/cpu-baseline.done" % APP_HOME)
    launch_and_confirm("cpu-baseline.sh")
    time.sleep(BACKGROUND_SETTLE_SECONDS)
    adb.run(["shell", "input keyevent KEYCODE_HOME"])
    deadline = time.time() + timeout_s
    survived = False
    while time.time() < deadline:
        if push.exists("%s/out/cpu-baseline.done" % APP_HOME):
            survived = True
            break
        if device_process_alive() is False:
            break
        time.sleep(10)
    exit_text = adb.run(["shell", "dumpsys activity exit-info"]).stdout
    (ARTIFACTS / "exit-info.txt").write_text(exit_text, encoding="utf-8", errors="replace")
    kills = []
    for entry in parsing.parse_exit_info(exit_text, "com.termux"):
        kills.append({"reason": entry.get("reason"), "timestamp": entry.get("timestamp"), "description": entry.get("description")})
    return survived, kills


def pull_device_logs():
    for name in ("build.log", "apt.log", "smoke.log", "smoke2.log", "device-ref.log", "thermal.log"):
        text = pull_log("%s/out/%s" % (APP_HOME, name))
        if not text.strip():
            continue
        (ARTIFACTS / name).write_text(text, encoding="utf-8", errors="replace")


BUILD_ALLOWANCE_BYTES = 2 * 1024 ** 3


def weights_bytes(manifest, model_ids):
    total = 0
    for entry in manifest["entries"]:
        if entry["id"] in model_ids:
            total += int(entry.get("size_bytes", 0))
    return total


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--skip-weights", action="store_true")
    parser.add_argument("--skip-vulkan", action="store_true")
    parser.add_argument("--replace-termux", action="store_true")
    parser.add_argument("--bootstrap-timeout", type=int, default=3600)
    parser.add_argument("--termux-timeout", type=int, default=180)
    args = parser.parse_args(argv)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    summary = {"schema": "at2i-spike/1", "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "steps": []}

    try:
        serial = adb.authorized_serial()
    except adb.AdbError as error:
        summary["steps"].append(step("authorize", "fail", str(error)))
        return finish(summary)
    summary["serial"] = serial
    summary["steps"].append(step("authorize", "ok", serial))

    if not args.skip_install:
        apk = ROOT / "tools" / "termux-app_arm64-v8a.apk"
        if not apk.is_file():
            summary["steps"].append(step("install-termux", "fail", "apk missing, run fetch step"))
            return finish(summary)
        try:
            installed = install_termux(apk, args.replace_termux)
        except RuntimeError as error:
            summary["steps"].append(step("install-termux", "fail", str(error)))
            return finish(summary)
        summary["steps"].append(step("install-termux", "ok", installed))
        adb.run(["shell", "am start -n com.termux/.app.TermuxActivity"])
        time.sleep(TERMUX_LAUNCH_SETTLE_SECONDS)
        if wait_for_termux_home(args.termux_timeout):
            summary["steps"].append(step("launch-termux", "ok", "home directory ready"))
        else:
            summary["steps"].append(step("launch-termux", "fail", "home directory never appeared"))

    for name in ("bootstrap.sh", "cpu-baseline.sh", "vulkan-probe.sh", "thermal-run.sh"):
        dest, size = push_device_script(name)
        summary["steps"].append(step("push-%s" % name, "ok", "%s %s bytes" % (dest, size)))

    source_zip = ROOT / "tools" / "sd-cpp-src.zip"
    if source_zip.is_file():
        size, complete = push.push_file_resumable(source_zip, "%s/sd-cpp-src.zip" % APP_HOME)
        summary["steps"].append(step("push-sd-cpp-src", "ok" if complete else "fail", "%s bytes" % size))
    else:
        summary["steps"].append(step("push-sd-cpp-src", "fail", "archive missing under tools"))

    facts = push.run_as("df -h /data; nproc; free -m")
    facts_text = facts.stdout.decode("utf-8", "replace")
    (ARTIFACTS / "device-facts.txt").write_text(facts_text, encoding="utf-8")
    summary["steps"].append(step("preflight", "ok", "facts written"))

    manifest = json.loads((ROOT / "models" / "models.manifest.json").read_text(encoding="utf-8"))
    wanted = ("moss-image-sft-q4-k-gguf", "qwen3-5-9b-iq2-xxs-gguf", "flux2-vae-small", "moss-image-tokenizer")
    required = weights_bytes(manifest, wanted) + BUILD_ALLOWANCE_BYTES
    avail = parsing.parse_df_avail_bytes(facts_text)
    summary["space"] = {
        "required_bytes": required,
        "available_bytes": avail,
        "weights_bytes": weights_bytes(manifest, wanted),
    }
    if avail is not None and avail < required:
        summary["steps"].append(
            step(
                "space",
                "fail",
                "device has %s bytes free, needs %s" % (avail, required),
            )
        )
        return finish(summary)
    summary["steps"].append(step("space", "ok", "need %s bytes, free %s" % (required, avail)))

    device_record = doctor.collect(adb.shell)
    doctor.validate(device_record)
    (ARTIFACTS / "doctor.json").write_text(json.dumps(device_record, indent=2, ensure_ascii=False), encoding="utf-8")
    summary["device_facts"] = {
        "model": device_record["device"]["model"],
        "soc": device_record["device"]["soc"],
        "android_release": device_record["device"]["android_release"],
        "abi": device_record["device"]["abi"],
        "gpu": device_record["gpu"].get("renderer"),
        "memory_available_mb": device_record["memory"].get("available_mb"),
        "storage_avail": device_record["storage"].get("avail"),
        "battery_temperature_c": device_record["battery"].get("temperature_c"),
    }
    summary["steps"].append(step("device-facts", "ok", str(summary["device_facts"]["gpu"])))

    if not args.skip_weights:
        expected = {entry["id"]: entry for entry in manifest["entries"]}
        weights = [
            ("models/models/MOSS-Image-SFT-Q4_K.gguf", "moss-image-sft-q4-k-gguf"),
            ("models/models/Qwen3.5-9B-UD-IQ2_XXS.gguf", "qwen3-5-9b-iq2-xxs-gguf"),
            ("models/models/flux2-vae_small.safetensors", "flux2-vae-small"),
            ("models/tokenizer/tokenizer.json", "moss-image-tokenizer"),
        ]
        for dest_rel, model_id in weights:
            source = ROOT / dest_rel
            if not source.is_file():
                summary["steps"].append(step("weight-%s" % model_id, "fail", "missing on host"))
                continue
            size, complete = push.push_file_resumable(source, "%s/%s" % (APP_HOME, dest_rel))
            digest = push.device_sha256("%s/%s" % (APP_HOME, dest_rel))
            want = expected.get(model_id, {}).get("sha256", "")
            matched = bool(want) and digest == want
            summary["steps"].append(
                step(
                    "weight-%s" % model_id,
                    "ok" if complete and matched else "fail",
                    "%s bytes sha256 %s" % (size, "match" if matched else digest or "missing"),
                )
            )
            summary.setdefault("weights", {})[model_id] = {
                "bytes": size,
                "sha256_on_device": digest,
                "sha256_expected": want,
                "matched": matched,
            }

    push.mkdirs("%s/out" % APP_HOME)
    started, launch_output = launch_and_confirm("bootstrap.sh")
    summary["steps"].append(step("bootstrap", "run" if started else "fail", launch_output[:200]))
    if not started:
        return finish(summary)
    if not wait_for("%s/out/bootstrap.done" % APP_HOME, args.bootstrap_timeout):
        summary["steps"].append(step("bootstrap", "fail", "timeout"))
        pull_device_logs()
        return finish(summary)
    summary["steps"].append(step("bootstrap", "ok"))
    pull_device_logs()

    started, launch_output = launch_and_confirm("cpu-baseline.sh")
    summary["steps"].append(step("cpu-baseline", "run" if started else "fail", launch_output[:200]))
    if not started:
        return finish(summary)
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

    thermal_done, iterations, temperatures = run_thermal_loop()
    summary["thermal"] = {"completed": thermal_done, "iterations": iterations, "temperature_series": temperatures}
    summary["steps"].append(step("thermal-loop", "ok" if thermal_done else "fail", "%d iterations" % len(iterations)))

    if not args.skip_vulkan:
        if not push.exists("%s/out/vulkan-enabled" % APP_HOME):
            summary["steps"].append(step("vulkan-probe", "skip", "device build has no vulkan backend"))
        else:
            probe_started, probe_output = launch_and_confirm("vulkan-probe.sh")
            if probe_started and wait_for("%s/out/vulkan-probe.done" % APP_HOME, 3600):
                devices_log = pull_log("%s/out/vulkan-devices.log" % APP_HOME)
                (ARTIFACTS / "vulkan-devices.log").write_text(devices_log, encoding="utf-8")
                vulkan_log = pull_log("%s/out/vulkan-ref.log" % APP_HOME)
                (ARTIFACTS / "vulkan-ref.log").write_text(vulkan_log, encoding="utf-8")
                summary["vulkan"] = {"devices": devices_log.strip().splitlines()[:12], "log": parse_log(vulkan_log)}
                summary["steps"].append(step("vulkan-probe", "ok"))
            else:
                summary["steps"].append(step("vulkan-probe", "fail", probe_output[:200]))

    survived, kills = run_background_kill_test()
    summary["background_kill"] = {"survived": survived, "kills": kills}
    summary["steps"].append(step("background-kill", "ok" if survived else "fail", "%d kill records" % len(kills)))

    (ARTIFACTS / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def finish(summary):
    (ARTIFACTS / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
