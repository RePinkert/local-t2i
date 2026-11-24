import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "host"))

import pytest

from at2i import doctor
from at2i import parsing

GETPROP = """[sys.boot.reason]: [reboot]
[ro.boot.bootreason]: [kernel_panic]
[ro.product.model]: [Xiaomi Pad 8 Pro]
[ro.soc.model]: [Qualcomm Snapdragon 8 Elite]
[ro.board.platform]: [sun]
[ro.build.version.release]: [15]
[ro.build.version.sdk]: [35]
[ro.product.cpu.abi]: [arm64-v8a]
"""

FREE = """              total        used        free      shared  buff/cache   available
Mem:        11811        3124        4102          12        4585        8012
Swap:        5998           0        5998
"""

DF = """Filesystem      Size  Used Avail Use% Mounted on
/dev/block/dm-9  111G   18G   93G  17% /data
"""

BATTERY = """Current Battery Service state:
  AC powered: false
  USB powered: true
  status: 2
  health: 2
  present: true
  level: 87
  scale: 100
  voltage: 4358
  temperature: 312
  technology: Li-ion
"""

SURFACEFLINGER = """  GLES: Qualcomm, Adreno (TM) 840, OpenGL ES 3.2 V@0710 (0x00008000) 0x0000
"""

THERMAL = """  Temperature{mValue=31.4, mType=0, mName=SKIN, mStatus=0}
  Temperature{mValue=43.0, mType=1, mName=CPU, mStatus=0}
"""

PACKAGE = """  versionCode=11803 minSdk=24 targetSdk=35
  versionName=0.118.3
  firstInstallTime=2026-11-21 04:00:00
"""

EXIT_INFO = """ACTIVITY MANAGER LRU PROCESSES (dumpsys activity exit-info)
  Historical Process Exit for com.termux
    ApplicationExitInfo #0:
      timestamp=2026-11-21 05:10:11
      reason=4 (LOW_MEMORY)
      subreason=0
      pname=com.termux
      description=Termux was killed
    ApplicationExitInfo #1:
      timestamp=2026-11-21 05:20:12
      reason=3 (CRASH)
      subreason=0
      pname=com.termux
      description=Native crash
"""

UPTIME = "38492.17 45231.08\n"

BOOT_ID = "6f1c2a3e-9d47-4b0a-a3c1-0f2e5b7d9a11\n"

MEMINFO = """MemTotal:       11616384 kB
MemFree:          524288 kB
MemAvailable:     871424 kB
Buffers:           36864 kB
SwapTotal:      12582912 kB
SwapFree:       10158080 kB
"""

DROPBOX = """2026-11-24 03:11:02 SYSTEM_RESTART (boot)
2026-11-24 03:11:05 SYSTEM_BOOT (boot)
2026-11-22 05:00:00 data_app_anr (com.example)
"""

KMSG = """[38704.0] Out of memory: Killed process 21718 (ndroid.systemui) total-vm:155048kB
[38706.3] Out of memory: Killed process 21705 (.android.phone) total-vm:21680988kB
[38708.1] hang_detect: hang_detect thread counts down 440 status 1
Boot info:
Last boot reason: kernel_panic,system_is
"""

CANNED = {
    "getprop": GETPROP,
    "dumpsys dropbox --print SYSTEM_LAST_KMSG": KMSG,
    "cat /proc/uptime": UPTIME,
    "cat /proc/sys/kernel/random/boot_id": BOOT_ID,
    "cat /proc/meminfo": MEMINFO,
    "dumpsys dropbox": DROPBOX,
    "free -m": FREE,
    "df -h /data": DF,
    "dumpsys battery": BATTERY,
    "dumpsys SurfaceFlinger": SURFACEFLINGER,
    "dumpsys thermalservice": THERMAL,
    "dumpsys package com.termux": PACKAGE,
    "dumpsys activity exit-info": EXIT_INFO,
}


class FakeShell:
    def __init__(self, table=None):
        self.table = CANNED if table is None else table
        self.calls = []

    def __call__(self, command):
        self.calls.append(command)
        if command not in self.table:
            raise RuntimeError("no canned output for %s" % command)
        return self.table[command]


def test_devices_keeps_state_and_transport():
    text = "List of devices attached\nb0b9a45b\tunauthorized transport_id:1\n"
    entries = parsing.parse_devices(text)
    assert entries == [{"serial": "b0b9a45b", "state": "unauthorized", "transport_id": "1"}]


def test_getprop_strips_brackets():
    props = parsing.parse_getprop(GETPROP)
    assert props["ro.product.model"] == "Xiaomi Pad 8 Pro"
    assert props["ro.build.version.sdk"] == "35"


def test_free_maps_columns_to_labels():
    values = parsing.parse_free_m(FREE)
    assert values["total_mb"] == 11811
    assert values["available_mb"] == 8012


def test_df_picks_requested_mount():
    values = parsing.parse_df_h(DF)
    assert values["mount"] == "/data"
    assert values["avail"] == "93G"
    assert values["use_percent"] == "17%"


def test_battery_temperature_is_scaled_to_celsius():
    values = parsing.parse_battery(BATTERY)
    assert values["temperature_c"] == pytest.approx(31.2)
    assert values["level"] == "87"


def test_surfaceflinger_splits_gles_fields():
    values = parsing.parse_surfaceflinger_gles(SURFACEFLINGER)
    assert values["vendor"] == "Qualcomm"
    assert values["renderer"] == "Adreno (TM) 840"
    assert "OpenGL ES 3.2" in values["version"]


def test_thermal_zones_are_listed():
    zones = parsing.parse_thermalservice(THERMAL)
    assert [zone["mName"] for zone in zones] == ["SKIN", "CPU"]
    assert zones[1]["mValue"] == "43.0"


def test_exit_info_reads_reason_across_lines():
    entries = parsing.parse_exit_info(EXIT_INFO, "com.termux")
    assert len(entries) == 2
    assert entries[0]["reason"] == "LOW_MEMORY"
    assert entries[0]["reason_code"] == 4
    assert entries[0]["pname"] == "com.termux"
    assert entries[1]["reason"] == "CRASH"
    assert entries[0]["timestamp"].startswith("2026-11-21")


def test_meminfo_reports_available_and_swap():
    values = parsing.parse_meminfo(MEMINFO)
    assert values["total_mb"] == 11344
    assert values["available_mb"] == 851
    assert values["free_mb"] == 512
    assert values["swap_total_mb"] == 12288
    assert values["swap_free_mb"] == 9920


def test_uptime_reads_seconds():
    values = parsing.parse_uptime(UPTIME)
    assert values["uptime_seconds"] == pytest.approx(38492.17)


def test_dropbox_keeps_watch_tags_only():
    entries = parsing.parse_dropbox(DROPBOX)
    assert [entry["tag"] for entry in entries] == ["SYSTEM_RESTART", "SYSTEM_BOOT"]
    assert entries[0]["timestamp"].startswith("2026-11-24")


def test_collect_records_reboot_evidence():
    record = doctor.collect(FakeShell())
    doctor.validate(record)
    assert record["reboot"]["boot_id"] == "6f1c2a3e-9d47-4b0a-a3c1-0f2e5b7d9a11"
    assert record["reboot"]["uptime_seconds"] == pytest.approx(38492.17)
    assert record["reboot"]["boot_reason"] == "reboot"
    assert record["reboot"]["boot_reason_raw"] == "kernel_panic"
    assert record["reboot"]["dropbox"][0]["tag"] == "SYSTEM_RESTART"
    assert record["memory"]["proc"]["available_mb"] == 851


def test_kmsg_summary_counts_the_oom_storm():
    summary = parsing.parse_kmsg_summary(KMSG)
    assert summary["oom_kill_lines"] == 2
    assert summary["hang_detect_lines"] == 1


def test_the_doctor_reads_the_oom_storm_from_the_last_kmsg():
    record = doctor.collect(FakeShell())
    doctor.validate(record)
    assert record["reboot"]["last_kmsg"]["oom_kill_lines"] == 2
    assert record["reboot"]["last_kmsg"]["hang_detect_lines"] == 1


def test_collect_produces_valid_schema():
    record = doctor.collect(FakeShell())
    doctor.validate(record)
    assert record["device"]["model"] == "Xiaomi Pad 8 Pro"
    assert record["device"]["android_release"] == "15"
    assert record["device"]["abi"] == "arm64-v8a"
    assert record["gpu"]["renderer"] == "Adreno (TM) 840"
    assert record["memory"]["available_mb"] == 8012
    assert record["storage"]["avail"] == "93G"
    assert record["exit_info"]["entries"][0]["reason"] == "LOW_MEMORY"


def test_collect_records_probe_errors_instead_of_skipping():
    record = doctor.collect(FakeShell({}))
    doctor.validate(record)
    assert record["device"]["error"] is not None
    assert record["gpu"]["error"] is not None
    assert record["gpu"]["renderer"] is None


def test_validate_rejects_missing_collection_context():
    record = doctor.collect(FakeShell())
    record["memory"].pop("ctx")
    with pytest.raises(doctor.SchemaError):
        doctor.validate(record)


def test_validate_rejects_foreign_schema():
    record = doctor.collect(FakeShell())
    record["schema"] = "something/9"
    with pytest.raises(doctor.SchemaError):
        doctor.validate(record)
