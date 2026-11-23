import argparse
import base64
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from at2i import adb
else:
    from . import adb

APP = "com.termux"
HOME = "files/home/.local/at2i"


def run_as_argv(command):
    quoted = "run-as %s sh -c '%s'" % (APP, command)
    return [*adb.COMMAND, "shell", quoted]


def run_as(command, stdin=None):
    return subprocess.run(
        run_as_argv(command),
        stdin=stdin,
        capture_output=True,
        env=adb.env(),
    )


def run_as_with_payload(command, payload):
    adb.TMP.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=str(adb.TMP)) as handle:
        handle.write(payload)
        handle.seek(0)
        return run_as(command, stdin=handle)


def normalize_text(data):
    return data.replace(b"\r\n", b"\n")


def device_size(dest_rel):
    proc = run_as("wc -c < %s 2>/dev/null" % dest_rel)
    text = proc.stdout.decode("utf-8", "replace").strip()
    parts = text.split()
    if not parts:
        return 0
    try:
        return int(parts[0])
    except ValueError:
        return 0


def device_sha256(dest_rel):
    proc = run_as("sha256sum %s" % dest_rel)
    parts = proc.stdout.decode("utf-8", "replace").split()
    return parts[0].lower() if parts else ""


def resume_offset(existing, total):
    if existing < 0 or existing > total:
        return 0
    return existing


def chunk_plan(total, offset, chunk_size):
    plan = []
    position = offset
    while position < total:
        size = min(chunk_size, total - position)
        plan.append((position, size))
        position += size
    return plan


def ensure_parent(dest_rel):
    parent = str(Path(dest_rel).parent).replace("\\", "/")
    if parent in ("", "."):
        return
    run_as("mkdir -p %s" % parent)


def push_file_resumable(source, dest_rel, chunk_size=64 * 1024 * 1024, text=False):
    source_path = Path(source)
    total = source_path.stat().st_size
    ensure_parent(dest_rel)
    if not text:
        push_binary(source, dest_rel)
        return total, True
    offset = resume_offset(device_size(dest_rel), total)
    if offset == total:
        return total, True
    with open(source_path, "rb") as handle:
        handle.seek(offset)
        while offset < total:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            payload = normalize_text(chunk) if text else chunk
            proc = run_as_with_payload("cat >> %s" % dest_rel, payload)
            if proc.returncode != 0:
                raise RuntimeError(
                    "push failed for %s at offset %d: %s"
                    % (source, offset, proc.stderr.decode("utf-8", "replace"))
                )
            offset += len(payload)
    return offset, offset == total


def stage_path(source):
    return "/data/local/tmp/at2i-%s" % Path(source).name


def push_binary(source, dest_rel):
    stage = stage_path(source)
    proc = adb.run(["push", str(source), stage], timeout=3600)
    if proc.returncode != 0:
        raise RuntimeError(
            "adb push failed for %s: %s" % (source, proc.stderr.decode("utf-8", "replace"))
        )
    adb.run(["shell", "chmod 644 %s" % stage], timeout=120)
    run_as("cp %s %s" % (stage, dest_rel))
    adb.run(["shell", "rm -f %s" % stage], timeout=120)


def push_file(source, dest_rel, text=False):
    source_path = Path(source)
    ensure_parent(dest_rel)
    if text:
        with open(source_path, "rb") as handle:
            payload = normalize_text(handle.read())
        proc = run_as_with_payload("cat > %s" % dest_rel, payload)
        if proc.returncode != 0:
            raise RuntimeError("push failed for %s: %s" % (source, proc.stderr.decode("utf-8", "replace")))
    else:
        push_binary(source, dest_rel)
    size = run_as("wc -c < %s" % dest_rel).stdout.decode("utf-8", "replace").strip()
    return size


def pull_file(dest_rel, local_path):
    proc = run_as("base64 %s" % dest_rel)
    if proc.returncode != 0:
        raise RuntimeError("pull failed for %s: %s" % (dest_rel, proc.stderr.decode("utf-8", "replace")))
    payload = base64.b64decode(proc.stdout)
    target = Path(local_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    return len(payload)


def exists(dest_rel):
    proc = run_as("test -f %s && echo yes || echo no" % dest_rel)
    return proc.stdout.decode("utf-8", "replace").strip().endswith("yes")


def mkdirs(dest_rel):
    run_as("mkdir -p %s" % dest_rel)


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--dest", required=True)
    args = parser.parse_args(argv)
    adb.authorized_serial()
    size = push_file(args.source, args.dest)
    print("pushed %s -> %s (%s bytes)" % (args.source, args.dest, size))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
