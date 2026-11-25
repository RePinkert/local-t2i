import json
import re
import sys
from pathlib import Path

STEP_MARK = "unet out:"
DONE_MARK = "sampling completed"
TOTAL_MARK = "generate_image completed"


def analyze(path):
    stamps = []
    done = None
    total = None
    first_line = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = re.match(r"^(\d+\.\d+) (.*)$", line)
        if not match:
            continue
        stamp = float(match.group(1))
        body = match.group(2)
        if first_line is None:
            first_line = stamp
        if STEP_MARK in body:
            stamps.append(stamp)
        if DONE_MARK in body and done is None:
            done = stamp
        if TOTAL_MARK in body and total is None:
            total = stamp
    steps = [round(stamps[i] - stamps[i - 1], 2) for i in range(1, len(stamps))]
    steady = steps[1:] or steps
    return {
        "name": path.stem,
        "backend": "cpu" if "cpu" in path.stem else "vulkan",
        "steps": steps,
        "steady_seconds": round(sum(steady) / len(steady), 2) if steady else None,
        "wall_seconds": round(total - first_line, 2) if total else None,
    }


def aggregate(runs):
    def avg(names, key):
        values = [r[key] for r in runs if r["backend"] in names and r[key] is not None]
        return round(sum(values) / len(values), 2) if values else None

    out = {
        "schema": "at2i-bench/1",
        "runs": runs,
        "cpu_steady_seconds": avg({"cpu"}, "steady_seconds"),
        "gpu_steady_seconds": avg({"vulkan"}, "steady_seconds"),
        "cpu_wall_seconds": avg({"cpu"}, "wall_seconds"),
        "gpu_wall_seconds": avg({"vulkan"}, "wall_seconds"),
    }
    cpu = out["cpu_wall_seconds"]
    gpu = out["gpu_wall_seconds"]
    out["wall_clock_ratio"] = round(gpu / cpu, 3) if cpu and gpu else None
    out["gpu_compute"] = bool([r for r in runs if r["backend"] == "vulkan"])
    out["meets_goal"] = bool(out["gpu_compute"] and gpu and cpu and gpu <= cpu * 1.05)
    return out


def main(argv):
    out = Path(argv[0]) if argv else Path("report/bench.json")
    logs = sorted(Path("artifacts/tmp").glob("ts8b-*.log"))
    if not logs:
        print("no timestamped bench logs in artifacts/tmp")
        return 1
    report = aggregate([analyze(p) for p in logs])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "runs"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
