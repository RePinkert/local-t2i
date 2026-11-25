import argparse
import json
import sys
from pathlib import Path

CPU_LIMIT_SECONDS = 30.0
MEMORY_LIMIT_MB = 3000.0


def device_seconds(summary):
    device = summary.get("device", {})
    for key in ("total_seconds", "sampling_seconds"):
        value = device.get(key)
        if value:
            return float(value)
    return None


def vulkan_seconds(summary):
    vulkan = summary.get("vulkan", {})
    log = vulkan.get("log", {}) if isinstance(vulkan, dict) else {}
    for key in ("total_seconds", "sampling_seconds"):
        value = log.get(key)
        if value:
            return float(value)
    return None


def vulkan_ran(summary):
    vulkan = summary.get("vulkan")
    if not isinstance(vulkan, dict):
        return False
    return bool(vulkan.get("log", {}).get("total_seconds"))


def peak_rss_mb(summary):
    device = summary.get("device", {})
    value = device.get("peak_rss_kb")
    if not value:
        return None
    return float(value) / 1024.0


def judge(summary, bench=None):
    verdict = {"backend": "cpu", "carrier": "termux", "viable": None, "reasons": []}
    cpu = device_seconds(summary)
    if cpu is None:
        verdict["reasons"].append("device run produced no timing, nothing to judge")
        return verdict

    vk = vulkan_seconds(summary)
    if vulkan_ran(summary) and vk is not None and vk < cpu:
        verdict["backend"] = "vulkan"
        verdict["reasons"].append("vulkan run %.1fs beats cpu run %.1fs" % (vk, cpu))
    else:
        verdict["reasons"].append("cpu run %.1fs, no faster vulkan run measured" % cpu)

    if verdict["backend"] == "cpu" and cpu > CPU_LIMIT_SECONDS:
        verdict["viable"] = False
        verdict["reasons"].append("cpu path slower than %.0fs per image and no working vulkan" % CPU_LIMIT_SECONDS)
    else:
        verdict["viable"] = True

    rss = peak_rss_mb(summary)
    if rss is not None and rss > MEMORY_LIMIT_MB:
        verdict["reasons"].append("peak rss %.0fMB is above the %.0fMB comfort line" % (rss, MEMORY_LIMIT_MB))

    if bench:
        verdict["gpu_compute"] = bool(bench.get("gpu_compute"))
        verdict["wall_clock_ratio"] = bench.get("wall_clock_ratio")
        verdict["meets_goal"] = bool(bench.get("meets_goal"))
        if bench.get("meets_goal"):
            verdict["reasons"].append("the diffusion runs on the gpu and the wall clock is not slower than cpu")
        elif bench.get("gpu_compute"):
            verdict["reasons"].append("the diffusion runs on the gpu but the wall clock ratio is %s" % bench.get("wall_clock_ratio"))
        else:
            verdict["reasons"].append("no gpu benchmark was measured for the goal metric")

    background = summary.get("background_kill", {})
    if background and not background.get("survived", True):
        verdict["carrier"] = "apk"
        reasons = [entry.get("reason") for entry in background.get("kills", []) if entry.get("reason")]
        verdict["reasons"].append("killed while backgrounded (%s), carrier must be an apk foreground service" % ",".join(reasons))
    else:
        verdict["reasons"].append("backgrounded run survived")

    return verdict


def recommend(decision):
    if decision.get("meets_goal"):
        return "gpu-first for the modern model, cpu stays only as the safety fallback"
    if decision.get("gpu_compute"):
        return "the gpu computes the modern model but needs more kernel work before it matches cpu wall clock"
    if decision.get("viable") is None:
        return "no device measurement yet, run the spike before choosing a route"
    if decision.get("viable") is False:
        return "device side generation does not hold, rewrite the goal before writing the contract"
    backend = decision.get("backend")
    carrier = decision.get("carrier")
    if carrier == "apk":
        return "minimal apk shell with a foreground service, %s backend" % backend
    return "termux carrier with %s backend, write the contract next" % backend


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True)
    parser.add_argument("--bench", default="")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    bench = json.loads(Path(args.bench).read_text(encoding="utf-8")) if args.bench else None
    verdict = judge(summary, bench)
    verdict["recommendation"] = recommend(verdict)
    payload = json.dumps(verdict, indent=2, ensure_ascii=False)
    print(payload)
    if args.out:
        Path(args.out).write_text(payload, encoding="utf-8")
    return 0 if verdict.get("viable") else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
