import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "executorch"))


def detect_icd_env(mode):
    env = os.environ.copy()
    if mode == "lavapipe":
        for cand in (
            "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
            "/usr/share/vulkan/icd.d/lvp_icd.json",
        ):
            if Path(cand).is_file():
                env["VK_ICD_FILENAMES"] = cand
                env["VK_DRIVER_FILES"] = cand
                break
    elif mode == "nvidia":
        for cand in (
            "/etc/vulkan/icd.d/nvidia_icd.json",
            "/usr/share/vulkan/icd.d/nvidia_icd.json",
        ):
            if Path(cand).is_file():
                env["VK_ICD_FILENAMES"] = cand
                env["VK_DRIVER_FILES"] = cand
                break
    return env


def read_vulkan_summary(env):
    try:
        proc = subprocess.run(
            ["vulkaninfo", "--summary"],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            check=False,
        )
    except OSError as exc:
        return {"ok": False, "error": str(exc)}
    lines = []
    for line in proc.stdout.splitlines():
        s = line.strip()
        if any(s.startswith(k) for k in ("apiVersion", "driverVersion", "deviceType", "deviceName", "driverName", "driverInfo")):
            lines.append(s)
    return {"ok": proc.returncode == 0, "summary": lines}


def resolve_runner(arg_runner, runtime_ref):
    if arg_runner:
        return Path(arg_runner)
    env_runner = os.environ.get("AT2I_VK_RUNNER", "")
    if env_runner:
        return Path(env_runner)
    return ROOT / "artifacts" / f"et-vk-runtime-{runtime_ref}" / "bin" / "vk_probe_runner"


def print_table(data):
    results = data.get("results", [])
    print(f"{'case':30s} {'pte_kb':>8s} {'load_ms':>8s} {'first_ms':>9s} {'warm_ms':>8s} {'mae':>11s}  status")
    for r in results:
        name = str(r.get("name") or r.get("pte") or "unknown")[:30]
        pte_kb = f"{r.get('pte_bytes', 0) / 1024.0:.1f}" if "pte_bytes" in r else "-"
        load_ms = f"{r.get('load_ms', 0.0):.1f}" if "load_ms" in r else "-"
        first_ms = f"{r.get('first_ms', 0.0):.1f}" if "first_ms" in r else "-"
        warm_ms = f"{r.get('warm_avg_ms', 0.0):.1f}" if "warm_avg_ms" in r else "-"
        mae = f"{r.get('mae', -1.0):.3e}" if "mae" in r else "-"
        status = r.get("status", "err")
        extra = "" if status == "ok" else f" ({r.get('stage', '')} {r.get('error', '')})"
        print(f"{name:30s} {pte_kb:>8s} {load_ms:>8s} {first_ms:>9s} {warm_ms:>8s} {mae:>11s}  {status}{extra}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets-dir", default="")
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--runner", default="")
    parser.add_argument("--runtime-ref", default=os.environ.get("AT2I_ET_RUNTIME_REF", "v1.7.0"))
    parser.add_argument("--icd", choices=("auto", "nvidia", "lavapipe"), default="auto")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--only", default="")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    assets_dir = Path(args.assets_dir) if args.assets_dir else (ROOT / "artifacts" / "probe_assets")
    if not args.skip_export:
        import build_probe_apk
        build_probe_apk.export_probe_assets(assets_dir)

    manifest = assets_dir / "manifest.json"
    if not manifest.is_file():
        print(f"manifest not found: {manifest}", file=sys.stderr)
        return 2

    runner = resolve_runner(args.runner, args.runtime_ref)
    if not runner.is_file():
        print(f"runner not found: {runner}", file=sys.stderr)
        return 2

    env = detect_icd_env(args.icd)
    vk_info = read_vulkan_summary(env)
    json_out = Path(args.json_out) if args.json_out else (ROOT / "artifacts" / "et_vk_probe_linux_report.json")
    json_out.parent.mkdir(parents=True, exist_ok=True)
    raw_out = json_out.with_suffix(".raw.json")

    cmd = [
        str(runner),
        "--manifest",
        str(manifest),
        "--runs",
        str(args.runs),
        "--out",
        str(raw_out),
    ]
    if args.only:
        cmd.extend(["--only", args.only])

    proc = subprocess.run(cmd, env=env, check=False)
    if not raw_out.is_file():
        return proc.returncode or 1

    data = json.loads(raw_out.read_text(encoding="utf-8"))
    raw_out.unlink()
    data["runtime_ref"] = args.runtime_ref
    data["icd_mode"] = args.icd
    data["vulkan_device"] = vk_info
    json_out.write_text(json.dumps(data, indent=2), encoding="utf-8")

    print_table(data)
    ok_count = sum(1 for r in data.get("results", []) if r.get("status") == "ok")
    total_count = len(data.get("results", []))
    print(f"SUMMARY: {ok_count}/{total_count} ok | vulkan_registered={data.get('vulkan_backend_registered')} | vm_hwm_kb={data.get('vm_hwm_kb')}")
    print(f"REPORT: {json_out}")
    return 0 if (proc.returncode == 0 and ok_count == total_count) else 1


if __name__ == "__main__":
    sys.exit(main())
