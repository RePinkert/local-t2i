import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "host"))

from at2i import adb


def test_adb_home_stays_inside_the_project():
    assert adb.HOME.is_relative_to(adb.ROOT)
    assert adb.TMP.is_relative_to(adb.ROOT)


def test_adb_env_points_every_key_lookup_at_the_project():
    env = adb.env()
    assert env["HOME"] == str(adb.HOME)
    assert env["ANDROID_SDK_HOME"] == str(adb.HOME)
    assert env["ANDROID_USER_HOME"] == str(adb.HOME)
    assert env["USERPROFILE"] == str(adb.HOME)
    assert env["TEMP"] == str(adb.TMP)


def test_the_host_key_lives_inside_the_project():
    assert adb.key_path().is_relative_to(adb.ROOT)


def test_the_key_file_is_reused_when_it_already_exists(tmp_path, monkeypatch):
    key = tmp_path / ".android" / "adbkey"
    key.parent.mkdir(parents=True)
    key.write_text("key")
    monkeypatch.setattr(adb, "HOME", tmp_path)
    monkeypatch.setattr(adb, "COMMAND", [sys.executable, "-c", "raise SystemExit(1)"])
    assert adb.ensure_key() == key
