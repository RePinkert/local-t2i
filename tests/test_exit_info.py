import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "host"))

from at2i import parsing

EXIT_INFO = """ACTIVITY MANAGER PROCESS EXIT INFO (dumpsys activity exit-info)
Last Timestamp of Persistence Into Persistent Storage: 2026-11-22 06:19:22.015
  package: com.termux
    Historical Process Exit for uid=10114
        ApplicationExitInfo #0:
          timestamp=2026-11-22 06:17:21.551 pid=16594 realUid=10114 packageUid=10114 definingUid=10114 user=0
          process=com.termux reason=16 (PACKAGE UPDATED) subreason=0 (UNKNOWN) status=0
          importance=100 pss=106MB rss=173MB state=empty trace=null
          description=stop com.termux due to killDueToPackageUpdate
          anrInfo=null
        ApplicationExitInfo #1:
          timestamp=2026-11-22 05:39:32.821 pid=14800 realUid=10114 packageUid=10114 definingUid=10114 user=0
          process=com.termux reason=4 (LOW MEMORY) subreason=0 (UNKNOWN) status=0
          importance=100 pss=115MB rss=238MB state=empty trace=null
          description=stop com.termux due to kill
  package: com.other
        ApplicationExitInfo #0:
          timestamp=2026-11-22 04:00:00.000 pid=1 realUid=10001 packageUid=10001 definingUid=10001 user=0
          process=com.other reason=1 (USER REQUESTED) subreason=0 (UNKNOWN) status=0
          importance=100 pss=10MB rss=20MB state=empty trace=null
          description=stop com.other
"""


def test_only_the_records_of_the_wanted_package_are_kept():
    entries = parsing.parse_exit_info(EXIT_INFO, "com.termux")
    assert len(entries) == 2
    assert all(entry["pname"] == "com.termux" for entry in entries)


def test_the_reason_code_and_the_description_are_read():
    entries = parsing.parse_exit_info(EXIT_INFO, "com.termux")
    assert entries[0]["reason_code"] == 16
    assert entries[0]["reason"] == "PACKAGE UPDATED"
    assert entries[0]["timestamp"] == "2026-11-22 06:17:21.551"
    assert entries[1]["reason_code"] == 4


def test_a_low_memory_kill_is_visible_as_such():
    entries = parsing.parse_exit_info(EXIT_INFO, "com.termux")
    low_memory = [entry for entry in entries if entry["reason_code"] == 4]
    assert len(low_memory) == 1
    assert low_memory[0]["description"].startswith("stop com.termux")


def test_an_empty_dump_gives_nothing():
    assert parsing.parse_exit_info("", "com.termux") == []