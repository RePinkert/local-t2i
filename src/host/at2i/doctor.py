import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from at2i import adb
    from at2i import parsing
else:
    from . import adb
    from . import parsing

SCHEMA = "at2i-doctor/3"
ROOT = Path(__file__).resolve().parents[3]
SECTIONS = ("device", "memory", "storage", "battery", "gpu", "thermal", "termux", "exit_info", "reboot")


class SchemaError(RuntimeError):
    pass


def probe(shell, command):
    try:
        return {"text": shell(command), "error": None}
    except Exception as error:
        return {"text": "", "error": "%s: %s" % (type(error).__name__, error)}


def section(data, error):
    out = {"ctx": "shell", "error": error}
    out.update(data)
    return out


def collect(shell):
    props_probe = probe(shell, "getprop")
    memory_probe = probe(shell, "free -m")
    storage_probe = probe(shell, "df -h /data")
    battery_probe = probe(shell, "dumpsys battery")
    gpu_probe = probe(shell, "dumpsys SurfaceFlinger")
    thermal_probe = probe(shell, "dumpsys thermalservice")
    termux_probe = probe(shell, "dumpsys package com.termux")
    exit_probe = probe(shell, "dumpsys activity exit-info")
    uptime_probe = probe(shell, "cat /proc/uptime")
    boot_id_probe = probe(shell, "cat /proc/sys/kernel/random/boot_id")
    meminfo_probe = probe(shell, "cat /proc/meminfo")
    dropbox_probe = probe(shell, "dumpsys dropbox")
    kmsg_probe = probe(shell, "dumpsys dropbox --print SYSTEM_LAST_KMSG")
    props = parsing.parse_getprop(props_probe["text"])
    memory = parsing.parse_free_m(memory_probe["text"])
    memory["proc"] = parsing.parse_meminfo(meminfo_probe["text"])
    return {
        "schema": SCHEMA,
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "device": section(
            {
                "model": props.get("ro.product.model"),
                "soc": props.get("ro.soc.model"),
                "platform": props.get("ro.board.platform"),
                "android_release": props.get("ro.build.version.release"),
                "sdk": props.get("ro.build.version.sdk"),
                "abi": props.get("ro.product.cpu.abi"),
            },
            props_probe["error"],
        ),
        "memory": section(memory, memory_probe["error"]),
        "storage": section(parsing.parse_df_h(storage_probe["text"]), storage_probe["error"]),
        "battery": section(parsing.parse_battery(battery_probe["text"]), battery_probe["error"]),
        "gpu": section(parsing.parse_surfaceflinger_gles(gpu_probe["text"]), gpu_probe["error"]),
        "thermal": section({"zones": parsing.parse_thermalservice(thermal_probe["text"])}, thermal_probe["error"]),
        "termux": section(parsing.parse_package(termux_probe["text"], "com.termux"), termux_probe["error"]),
        "exit_info": section(
            {"entries": parsing.parse_exit_info(exit_probe["text"], "com.termux")},
            exit_probe["error"],
        ),
        "reboot": section(
            {
                "uptime_seconds": parsing.parse_uptime(uptime_probe["text"]).get("uptime_seconds"),
                "boot_id": boot_id_probe["text"].strip() or None,
                "boot_reason": props.get("sys.boot.reason"),
                "boot_reason_raw": props.get("ro.boot.bootreason"),
                "dropbox": parsing.parse_dropbox(dropbox_probe["text"]),
                "last_kmsg": parsing.parse_kmsg_summary(kmsg_probe["text"]),
            },
            uptime_probe["error"],
        ),
    }


def validate(record):
    if record.get("schema") != SCHEMA:
        raise SchemaError("schema mismatch: %s" % record.get("schema"))
    for name in SECTIONS:
        if name not in record:
            raise SchemaError("missing section: %s" % name)
        if record[name].get("ctx") != "shell":
            raise SchemaError("section %s lost its collection context" % name)
    device = record["device"]
    for key in ("model", "android_release", "abi"):
        if key not in device:
            raise SchemaError("device section misses %s" % key)
    if "renderer" not in record["gpu"]:
        raise SchemaError("gpu section misses renderer")
    if not isinstance(record["exit_info"]["entries"], list):
        raise SchemaError("exit_info entries must be a list")
    if "boot_id" not in record["reboot"]:
        raise SchemaError("reboot section misses boot_id")
    if not isinstance(record["reboot"]["dropbox"], list):
        raise SchemaError("dropbox entries must be a list")
    if not isinstance(record["reboot"]["last_kmsg"], dict):
        raise SchemaError("reboot section misses last_kmsg")
    return record


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "artifacts" / "doctor.json"))
    args = parser.parse_args(argv)
    try:
        serial = adb.authorized_serial()
    except adb.AdbError as error:
        print("doctor failed: %s" % error)
        return 2
    record = collect(adb.shell)
    record["adb"] = {"ctx": "host", "serial": serial}
    validate(record)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    print("device: %s %s android %s abi %s" % (
        record["device"]["model"],
        record["device"]["soc"],
        record["device"]["android_release"],
        record["device"]["abi"],
    ))
    gpu = record["gpu"].get("renderer")
    print("gpu: %s" % (gpu if gpu else record["gpu"]["error"]))
    print("memory available mb: %s" % record["memory"].get("available_mb"))
    print("storage avail: %s" % record["storage"].get("avail"))
    print("battery temperature c: %s" % record["battery"].get("temperature_c"))
    reboot = record["reboot"]
    print("boot id %s uptime %.0fs dropbox %d" % (
        reboot.get("boot_id"),
        reboot.get("uptime_seconds") or 0.0,
        len(reboot.get("dropbox") or []),
    ))
    print("written: %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
