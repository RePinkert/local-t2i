import re

REASON_RE = re.compile(r"reason=(\d+)\s*\(([^)]*)\)")
SUBREASON_RE = re.compile(r"subreason=(\d+)")
TIMESTAMP_RE = re.compile(r"timestamp=([0-9]{4}-[0-9]{2}-[0-9]{2}(?:[ ][0-9:]+)?(?:\.[0-9]+)?)")
DESCRIPTION_RE = re.compile(r"description=(.*)")
STAMP_RE = re.compile(r"([0-9]{4}-[0-9]{2}-[0-9]{2} [0-9:]+)")
PNAME_RE = re.compile(r"(?:pname|process)=([^ \n]+)")


def parse_devices(text):
    out = []
    for line in text.splitlines()[1:]:
        parts = line.split()
        if len(parts) < 2:
            continue
        entry = {"serial": parts[0], "state": parts[1]}
        if len(parts) > 2 and parts[2].startswith("transport_id:"):
            entry["transport_id"] = parts[2].split(":", 1)[1]
        out.append(entry)
    return out


def parse_getprop(text):
    props = {}
    for line in text.splitlines():
        if ": " not in line:
            continue
        key, _, value = line.partition(": ")
        key = key.strip()
        if key.startswith("[") and key.endswith("]"):
            key = key[1:-1]
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            value = value[1:-1]
        props[key] = value
    return props


def parse_free_m(text):
    header = None
    row = None
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("Mem:"):
            row = stripped.split()[1:]
        elif header is None and "total" in stripped.split():
            header = stripped.split()
    if not header or not row:
        return {}
    values = {}
    for name, value in zip(header, row):
        try:
            values[name] = int(value)
        except ValueError:
            values[name] = None
    return {
        "total_mb": values.get("total"),
        "used_mb": values.get("used"),
        "free_mb": values.get("free"),
        "available_mb": values.get("available"),
        "buff_cache_mb": values.get("buff/cache"),
    }


def parse_df_h(text, mount="/data"):
    rows = []
    unit = ""
    for line in text.splitlines():
        parts = line.split()
        if parts and parts[0] == "Filesystem":
            if len(parts) > 1:
                unit = parts[1]
            continue
        if len(parts) < 5:
            continue
        if not parts[4].endswith("%"):
            continue
        rows.append({
            "filesystem": parts[0],
            "size": parts[1],
            "used": parts[2],
            "avail": parts[3],
            "use_percent": parts[4],
            "mount": parts[-1],
            "unit": unit,
        })
    for row in rows:
        if row["mount"] == mount or row["mount"].startswith(mount + "/"):
            return row
    return rows[0] if rows else {}


def parse_df_avail_bytes(text):
    values = parse_df_h(text)
    raw = values.get("avail")
    if not raw:
        return None
    raw = raw.strip()
    units = {"K": 1024, "M": 1024 ** 2, "G": 1024 ** 3, "T": 1024 ** 4}
    if raw and raw[-1].upper() in units:
        try:
            return int(float(raw[:-1]) * units[raw[-1].upper()])
        except ValueError:
            return None
    try:
        number = int(raw)
    except ValueError:
        return None
    if values.get("unit") == "1K-blocks":
        return number * 1024
    return number


def parse_battery(text):
    out = {}
    for line in text.splitlines():
        stripped = line.strip()
        if ":" not in stripped:
            continue
        key, _, value = stripped.partition(":")
        key = key.strip()
        value = value.strip()
        if key == "temperature":
            try:
                out["temperature_c"] = int(value) / 10.0
            except ValueError:
                out["temperature_c"] = None
        elif key in ("level", "scale", "voltage", "status", "health", "technology"):
            out[key] = value
    return out


def parse_surfaceflinger_gles(text):
    out = {"raw": None, "vendor": None, "renderer": None, "version": None}
    for line in text.splitlines():
        if "GLES:" not in line:
            continue
        payload = line.split("GLES:", 1)[1].strip()
        parts = [part.strip() for part in payload.split(",")]
        out["raw"] = payload
        if len(parts) >= 2:
            out["vendor"] = parts[0]
            out["renderer"] = parts[1]
        if len(parts) >= 3:
            out["version"] = parts[2]
        break
    return out


def parse_thermalservice(text):
    out = []
    for match in re.finditer(r"Temperature\{([^}]*)\}", text):
        body = match.group(1)
        entry = {}
        for part in body.split(","):
            if "=" not in part:
                continue
            key, _, value = part.partition("=")
            entry[key.strip()] = value.strip()
        out.append(entry)
    return out


def parse_package(text, package):
    out = {"package": package}
    for key in ("versionName", "versionCode", "firstInstallTime", "lastUpdateTime", "flags", "targetSdk"):
        match = re.search(r"%s=(.*)" % key, text)
        if match:
            out[key] = match.group(1).strip()
    return out


def parse_exit_info(text, package):
    entries = []
    blocks = re.split(r"ApplicationExitInfo #", text)
    for block in blocks[1:]:
        entry = {"package": package}
        reason = REASON_RE.search(block)
        if reason:
            entry["reason_code"] = int(reason.group(1))
            entry["reason"] = reason.group(2)
        subreason = SUBREASON_RE.search(block)
        if subreason:
            entry["subreason"] = int(subreason.group(1))
        timestamp = TIMESTAMP_RE.search(block)
        if timestamp:
            entry["timestamp"] = timestamp.group(1)
        description = DESCRIPTION_RE.search(block)
        if description:
            entry["description"] = description.group(1).strip()
        pname = PNAME_RE.search(block)
        if pname:
            entry["pname"] = pname.group(1)
        if package and entry.get("pname") and entry["pname"] != package:
            continue
        if len(entry) > 1:
            entries.append(entry)
    return entries


def parse_meminfo(text):
    raw = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        parts = value.split()
        if not parts:
            continue
        try:
            raw[key.strip()] = int(parts[0])
        except ValueError:
            continue

    def mb(name):
        if name not in raw:
            return None
        return raw[name] // 1024

    return {
        "total_mb": mb("MemTotal"),
        "available_mb": mb("MemAvailable"),
        "free_mb": mb("MemFree"),
        "swap_total_mb": mb("SwapTotal"),
        "swap_free_mb": mb("SwapFree"),
    }


def parse_uptime(text):
    parts = text.split()
    if not parts:
        return {}
    try:
        return {"uptime_seconds": float(parts[0])}
    except ValueError:
        return {}


DROPBOX_WATCH = ("SYSTEM_RESTART", "SYSTEM_BOOT", "SYSTEM_LAST_KMSG", "SYSTEM_TOMBSTONE", "WATCHDOG")


def parse_kmsg_summary(text):
    oom = 0
    hang = 0
    for line in text.splitlines():
        if "Out of memory" in line:
            oom += 1
        if "hang_detect" in line:
            hang += 1
    return {"oom_kill_lines": oom, "hang_detect_lines": hang}


def parse_dropbox(text):
    entries = []
    for line in text.splitlines():
        stamp = STAMP_RE.match(line)
        if not stamp:
            continue
        parts = line.split()
        tag = parts[2] if len(parts) > 2 else ""
        if tag not in DROPBOX_WATCH:
            continue
        entries.append({"timestamp": stamp.group(1), "tag": tag})
    return entries
