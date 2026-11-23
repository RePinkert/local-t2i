import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ADB = ROOT / "tools" / "platform-tools" / "adb.exe"
COMMAND = [os.environ.get("AT2I_ADB") or str(ADB)]
TMP = ROOT / "artifacts" / "tmp"
HOME = ROOT / "artifacts" / "adbhome"


class AdbError(RuntimeError):
    pass


def env():
    TMP.mkdir(parents=True, exist_ok=True)
    HOME.mkdir(parents=True, exist_ok=True)
    merged = dict(os.environ)
    merged["TEMP"] = str(TMP)
    merged["TMP"] = str(TMP)
    merged["HOME"] = str(HOME)
    merged["ANDROID_SDK_HOME"] = str(HOME)
    merged["ANDROID_USER_HOME"] = str(HOME)
    merged["USERPROFILE"] = str(HOME)
    merged["ADB_VENDOR_KEYS"] = str(HOME / ".android")
    return merged


def key_path():
    return HOME / ".android" / "adbkey"


def ensure_key():
    path = key_path()
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run(
            [*COMMAND, "keygen", str(path)],
            capture_output=True,
            env=env(),
        )
    except OSError as error:
        raise AdbError("adb key generation could not run: %s" % error)
    if not path.is_file():
        raise AdbError("adb key generation failed: %s" % proc.stderr.decode("utf-8", "replace"))
    return path


def run(args, timeout=180):
    if not Path(COMMAND[0]).is_file():
        raise AdbError("adb missing at %s, run scripts/fetch-tools.ps1" % COMMAND[0])
    try:
        return subprocess.run(
            [*COMMAND, *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env(),
            timeout=timeout,
        )
    except OSError as error:
        raise AdbError("adb could not run: %s" % error)


def shell(command, timeout=180):
    proc = run(["shell", command], timeout=timeout)
    if proc.returncode != 0:
        raise AdbError("%s -> %s" % (command, proc.stderr.strip()))
    return proc.stdout


def devices():
    ensure_key()
    out = []
    for line in run(["devices"]).stdout.splitlines()[1:]:
        parts = line.split()
        if len(parts) < 2:
            continue
        entry = {"serial": parts[0], "state": parts[1]}
        if len(parts) > 2 and parts[2].startswith("transport_id:"):
            entry["transport_id"] = parts[2].split(":", 1)[1]
        out.append(entry)
    return out


def authorized_serial():
    allow_wireless = os.environ.get("AT2I_ALLOW_WIRELESS") == "1"
    for entry in devices():
        if entry["state"] != "device":
            continue
        if ":" in entry["serial"] and not allow_wireless:
            continue
        return entry["serial"]
    raise AdbError("no authorized device: %s" % devices())
