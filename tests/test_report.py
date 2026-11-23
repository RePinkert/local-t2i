import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "host"))

from at2i import report
from at2i import spike

HOST_LOG = """[I] sampling completed, taking 13.42s --- image.cpp:1038
	Maximum resident set size (kbytes): 1832044
"""

SUMMARY = {
    "serial": "b0b9a45b",
    "device": {
        "sampling_seconds": 31.5,
        "decode_seconds": 4.2,
        "total_seconds": 37.9,
        "peak_rss_kb": 1832044,
    },
    "host_vs_device": {
        "mae": 0.03,
        "psnr_db": 28.4,
        "within_tolerance": False,
        "non_uniform_second": True,
    },
    "steps": [{"name": "cpu-baseline", "state": "ok", "detail": ""}],
}


def test_parse_host_log_reads_sampling_and_peak_rss():
    parsed = report.parse_host_log(HOST_LOG)
    assert parsed["sampling_seconds"] == 13.42
    assert parsed["peak_rss_kb"] == 1832044


def test_report_table_carries_the_measurements():
    table = report.build(SUMMARY, report.parse_host_log(HOST_LOG))
    assert "| 采样耗时 (s) | 31.5 |" in table
    assert "| 主机 CPU 采样耗时 (s) | 13.42 |" in table
    assert "| 峰值 RSS (MB) | 1789.1 |" in table
    assert "| 像素容差内 | False |" in table
    assert "| cpu-baseline | ok |" in table


def test_report_lists_the_thermal_drift_when_it_was_measured():
    summary = {
        "serial": "b0b9a45b",
        "device": {"total_seconds": 45.0},
        "steps": [],
        "thermal": {
            "iterations": [{"iteration": 1, "ms": 41000}, {"iteration": 10, "ms": 52000}],
            "temperature_series": [{"at": "07:40:00", "temperature_c": 31.8}],
        },
    }
    table = report.build(summary, {})
    assert "| 连图序号 | 耗时 (s) |" in table
    assert "| 1 | 41.0 |" in table
    assert "| 10 | 52.0 |" in table
    assert "| 电池温度 (C) |" in table
    assert "| 07:40:00 | 31.8 |" in table


def test_report_survives_a_missing_measurement():
    empty = {"serial": "x", "device": {}, "steps": []}
    table = report.build(empty, {})
    assert "| 采样耗时 (s) | 未测 |" in table
    assert "None" not in table


def test_report_lists_the_device_facts_when_they_are_known():
    summary = {
        "serial": "b0b9a45b",
        "device": {"total_seconds": 12.0},
        "device_facts": {"model": "Xiaomi Pad 8 Pro", "gpu": "Adreno (TM) 840", "android_release": "15"},
        "steps": [],
    }
    table = report.build(summary, {})
    assert "| 机型 | Xiaomi Pad 8 Pro |" in table
    assert "| GPU | Adreno (TM) 840 |" in table
    assert "| Android | 15 |" in table


def test_a_script_starts_through_run_as_because_termux_blocks_outsiders():
    command = spike.run_as_script("files/home/.local/at2i/bootstrap.sh", "bootstrap.sh")
    assert command.startswith("nohup sh files/home/.local/at2i/bootstrap.sh")
    assert "out/bootstrap.sh.log" in command
    assert command.endswith("&")


def test_the_termux_activity_is_only_the_manual_fallback():
    command = spike.launch_command("files/home/.local/at2i/bootstrap.sh", spike.MAIN_ACTIVITY)
    assert command == "am start -n com.termux/.app.TermuxActivity"


def test_the_broadcast_form_is_still_built_for_reference():
    command = spike.launch_command("files/home/.local/at2i/bootstrap.sh")
    assert "RUN_COMMAND_PATH /data/data/com.termux/files/usr/bin/sh" in command
    assert "RUN_COMMAND_ARGUMENTS /data/data/com.termux/files/home/.local/at2i/bootstrap.sh" in command
