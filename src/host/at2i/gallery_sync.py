import argparse
import base64
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from at2i import adb

APP = "com.termux"
PRIVATE = "files/home/.local/at2i/out"
ALBUM = "/sdcard/Pictures/at2i"


def shell(command, timeout=120):
    proc = adb.run(["shell", command], timeout=timeout)
    return proc.stdout


def gallery_names():
    out = shell("run-as %s ls %s" % (APP, PRIVATE))
    names = []
    for line in out.splitlines():
        stripped = line.strip()
        if stripped.startswith("at2i-") and stripped.endswith(".png"):
            names.append(stripped)
    return names


def album_names():
    out = shell("ls %s" % ALBUM)
    names = set()
    for line in out.splitlines():
        stripped = line.strip()
        if stripped.startswith("at2i-") and stripped.endswith(".png"):
            names.add(stripped)
    return names


def pull_picture(name, scratch):
    encoded = shell("run-as %s base64 %s/%s" % (APP, PRIVATE, name), timeout=600)
    text = encoded
    text = "".join(text.split())
    raw = base64.b64decode(text)
    path = scratch / name
    path.write_bytes(raw)
    return path


def push_picture(path):
    proc = adb.run(["push", str(path), "%s/%s" % (ALBUM, path.name)], timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", "replace"))


def scan(name):
    shell("am broadcast -a android.intent.action.MEDIA_SCANNER_SCAN_FILE -d file://%s/%s" % (ALBUM, name))


NODE = "http://127.0.0.1:18082"


def node_items():
    try:
        adb.run(["forward", "tcp:18082", "tcp:8082"], timeout=30)
        raw = urllib.request.urlopen(NODE + "/gallery", timeout=15).read()
        return [item["name"] for item in json.loads(raw.decode("utf-8")).get("items", [])]
    except Exception:
        return []


def pull_node_picture(name, scratch):
    raw = urllib.request.urlopen(NODE + "/gallery/" + name, timeout=300).read()
    path = scratch / name
    path.write_bytes(raw)
    return path


def move(names, pull, already, scratch, limit):
    moved = 0
    for name in names:
        if name in already:
            continue
        try:
            path = pull(name, scratch)
            push_picture(path)
            scan(name)
            moved += 1
        except Exception as error:
            print("could not move %s: %s" % (name, error))
        if moved >= limit:
            break
    return moved


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--scratch", default=str(ROOT / "artifacts" / "gallery"))
    parser.add_argument("--limit", type=int, default=12)
    args = parser.parse_args(argv)
    scratch = Path(args.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    shell("mkdir -p %s" % ALBUM)
    already = album_names()
    moved = move(node_items(), pull_node_picture, already, scratch, args.limit)
    moved += move(gallery_names(), pull_picture, already, scratch, args.limit - moved)
    if not moved:
        print("no pictures to move")
        return 0
    print("moved %d picture(s) into %s and told the media scanner" % (moved, ALBUM))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
