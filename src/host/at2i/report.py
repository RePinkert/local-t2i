import argparse
import json
import sys
from pathlib import Path


def cell(value):
    if value is None:
        return "未测"
    return str(value)


def row(label, *values):
    cells = [str(label)] + [cell(value) for value in values]
    return "| %s |" % " | ".join(cells)


def build(summary, host_log, verdict=None):
    lines = []
    lines.append("| 项 | 值 |")
    lines.append("| --- | --- |")
    facts = summary.get("device_facts", {})
    if facts:
        lines.append(row("机型", facts.get("model")))
        lines.append(row("SoC", facts.get("soc")))
        lines.append(row("Android", facts.get("android_release")))
        lines.append(row("ABI", facts.get("abi")))
        lines.append(row("GPU", facts.get("gpu")))
        lines.append(row("可用内存 (MB)", facts.get("memory_available_mb")))
        lines.append(row("可用存储", facts.get("storage_avail")))
        lines.append(row("电池温度 (C)", facts.get("battery_temperature_c")))
    lines.append(row("设备", summary.get("serial", "?")))
    device = summary.get("device", {})
    lines.append(row("采样耗时 (s)", device.get("sampling_seconds")))
    lines.append(row("解码耗时 (s)", device.get("decode_seconds")))
    lines.append(row("端上总耗时 (s)", device.get("total_seconds")))
    lines.append(row("峰值 RSS (MB)", round(device["peak_rss_kb"] / 1024.0, 1) if device.get("peak_rss_kb") else None))
    lines.append(row("主机 CPU 采样耗时 (s)", host_log.get("sampling_seconds")))
    lines.append(row("主机峰值 RSS (MB)", round(host_log["peak_rss_kb"] / 1024.0, 1) if host_log.get("peak_rss_kb") else None))
    diff = summary.get("host_vs_device", {})
    lines.append(row("主机 vs 设备 MAE", diff.get("mae")))
    lines.append(row("主机 vs 设备 PSNR (dB)", diff.get("psnr_db")))
    lines.append(row("像素容差内", diff.get("within_tolerance")))
    lines.append(row("设备图非单色", diff.get("non_uniform_second")))
    lines.append("")
    lines.append("| 步骤 | 结果 | 说明 |")
    lines.append("| --- | --- | --- |")
    for entry in summary.get("steps", []):
        lines.append(row(entry.get("name"), entry.get("state"), entry.get("detail", "")))
    thermal = summary.get("thermal", {})
    iterations = thermal.get("iterations", [])
    if iterations:
        lines.append("")
        lines.append("| 连图序号 | 耗时 (s) |")
        lines.append("| --- | --- |")
        for item in iterations:
            lines.append(row(item.get("iteration"), round(item.get("ms", 0) / 1000.0, 2)))
        series = thermal.get("temperature_series", [])
        if series:
            lines.append("")
            lines.append("| 采样时刻 | 电池温度 (C) |")
            lines.append("| --- | --- |")
            for item in series:
                lines.append(row(item.get("at"), item.get("temperature_c")))
    if verdict:
        lines.append("")
        lines.append("| 判定 | 值 |")
        lines.append("| --- | --- |")
        lines.append(row("后端", verdict.get("backend")))
        lines.append(row("载体", verdict.get("carrier")))
        lines.append(row("设备端可行", verdict.get("viable")))
        lines.append(row("下一步", verdict.get("recommendation")))
        for reason in verdict.get("reasons", []):
            lines.append(row("依据", reason))
    return "\n".join(lines) + "\n"


def parse_host_log(text):
    out = {"sampling_seconds": None, "peak_rss_kb": None}
    for line in text.splitlines():
        line = line.strip()
        if "sampling completed, taking" in line:
            out["sampling_seconds"] = float(line.split("taking")[1].split("s")[0])
        elif "Maximum resident set size (kbytes)" in line:
            out["peak_rss_kb"] = int(line.split(":")[1].strip())
    return out


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", default="")
    parser.add_argument("--host-log", default="")
    parser.add_argument("--verdict", default="")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    host_log = {}
    if args.host_log and Path(args.host_log).is_file():
        host_log = parse_host_log(Path(args.host_log).read_text(encoding="utf-8", errors="replace"))
    verdict = None
    if args.verdict and Path(args.verdict).is_file():
        verdict = json.loads(Path(args.verdict).read_text(encoding="utf-8"))
    table = build(summary, host_log, verdict)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(table, encoding="utf-8")
    print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
