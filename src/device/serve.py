import argparse
import base64
import shutil
import json
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

TOKEN_PATH = Path.home() / ".config" / "at2i" / "token"


DISCOVERY_PORT = 4711


def announce(port, name):
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    udp.settimeout(1.0)
    try:
        udp.sendto(b"at2i?", ("255.255.255.255", DISCOVERY_PORT))
    except OSError:
        pass
    while True:
        try:
            data, peer = udp.recvfrom(64)
        except OSError:
            break
        if data.decode("utf-8", "replace").strip().startswith("at2i?"):
            try:
                udp.sendto(("at2i %s:%d" % (name, port)).encode("utf-8"), peer)
            except OSError:
                pass
    udp.close()


def start_discovery(port, name):
    worker = threading.Thread(target=announce, args=(port, name), daemon=True)
    worker.start()
    return worker


SESSIONS = {}


def new_session():
    name = "%s-%s" % (int(time.time()), os.urandom(6).hex())
    SESSIONS[name] = True
    return name


def session_ok(name):
    return bool(name) and name in SESSIONS


def read_token(path):
    candidate = Path(path)
    if candidate.is_file():
        return candidate.read_text(encoding="utf-8").strip()
    return ""


SHARED_DIRS = [
    Path("/sdcard/Pictures/at2i"),
    Path("/storage/emulated/0/Pictures/at2i"),
    Path("/sdcard/DCIM/at2i"),
]


def shared_folder():
    for candidate in SHARED_DIRS:
        try:
            if candidate.is_dir():
                candidate.mkdir(parents=True, exist_ok=True)
                probe = candidate / ".at2i-write-probe"
                probe.write_text("ok", encoding="utf-8")
                probe.unlink()
                return candidate
        except OSError:
            continue
    return None


def scan_media(path):
    if not shutil.which("am"):
        return
    try:
        subprocess.run(
            ["am", "broadcast", "-a", "android.intent.action.MEDIA_SCANNER_SCAN_FILE", "-d", "file://%s" % path],
            capture_output=True,
            timeout=30,
        )
    except OSError:
        pass


GALLERY_ROOT = None


def gallery_folder():
    if GALLERY_ROOT is not None:
        return Path(GALLERY_ROOT) / "out"
    return Path(os.path.expanduser("~/.local/at2i/out"))


def save_to_gallery(raw, prompt):
    target = gallery_folder()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = target / ("at2i-%s.png" % stamp)
    counter = 1
    while path.exists():
        path = target / ("at2i-%s-%d.png" % (stamp, counter))
        counter += 1
    path.write_bytes(raw)
    path.with_suffix(".txt").write_text(prompt or "", encoding="utf-8")
    shared = shared_folder()
    if shared is not None:
        try:
            target = shared / path.name
            target.write_bytes(raw)
            scan_media(target)
            return target
        except OSError:
            pass
    return path


def gallery_items():
    items = []
    try:
        for item in sorted(gallery_folder().glob("at2i-*.png"), reverse=True)[:24]:
            prompt = ""
            sidecar = item.with_suffix(".txt")
            if sidecar.is_file():
                prompt = sidecar.read_text(encoding="utf-8", errors="replace").strip()
            items.append({"name": item.name, "prompt": prompt, "bytes": item.stat().st_size})
    except OSError:
        pass
    return items


def runtime(root):
    base = Path(root) / "src" / "stable-diffusion.cpp" / "build" / "bin"
    for name in ("sd", "sd-cli"):
        candidate = base / name
        if candidate.is_file():
            return candidate
    return None


def weights(root):
    base = Path(root) / "models" / "models"
    if not base.is_dir():
        base = Path(root) / "models"
    diffusion = base / "MOSS-Image-SFT-Q4_K.gguf"
    llm = base / "Qwen3.5-9B-UD-IQ2_XXS.gguf"
    vae = base / "flux2-vae_small.safetensors"
    tokenizer = base / "tokenizer.json"
    return (
        diffusion if diffusion.is_file() else None,
        llm if llm.is_file() else None,
        vae if vae.is_file() else None,
        tokenizer if tokenizer.is_file() else None,
    )


def generate(root, prompt, steps, seed, width, height):
    binary = runtime(root)
    if binary is None:
        return None, "runtime binary not found"
    model_file, llm_file, vae_file, tokenizer_file = weights(root)
    if model_file is None or llm_file is None or vae_file is None:
        return None, "missing moss weights"
    output = Path(root) / "out" / "request.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(binary),
        "--mmap",
        "--diffusion-model",
        str(model_file),
        "--llm",
        str(llm_file),
        "--vae",
        str(vae_file),
        "--steps",
        str(steps),
        "--cfg-scale",
        "3.0",
        "--offload-to-cpu",
        "--backend",
        "cpu",
        "-s",
        str(seed),
        "-W",
        str(width),
        "-H",
        str(height),
        "-p",
        prompt,
        "-o",
        str(output),
    ]
    if tokenizer_file is not None:
        command += ["--tokenizer", str(tokenizer_file)]
    proc = subprocess.run(command, capture_output=True, text=True)
    if proc.returncode != 0 or not output.is_file():
        return None, (proc.stderr or proc.stdout)[-500:]
    data = base64.b64encode(output.read_bytes()).decode("ascii")
    return data, None


class Handler(BaseHTTPRequestHandler):
    root = ""
    expected = ""
    keep_in_gallery = True

    def log_message(self, format, *args):
        sys.stderr.write("%s\n" % (format % args))

    def authorized(self):
        cookie = self.headers.get("Cookie", "")
        for part in cookie.split(";"):
            name, _, value = part.strip().partition("=")
            if name == "at2i_session" and session_ok(value):
                return True
        if not self.expected:
            return True
        header = self.headers.get("Authorization", "")
        return header.strip() == "Bearer %s" % self.expected

    def send_json(self, payload, code=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_bytes(self, body, kind):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            page = Path(__file__).resolve().parent / "index.html"
            if not page.is_file():
                self.send_json({"error": "the interface is not on the device"}, 404)
                return
            body = page.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Set-Cookie", "at2i_session=%s; Path=/" % new_session())
            self.end_headers()
            self.wfile.write(body)
            return
        if not self.authorized():
            self.send_json({"error": "unauthorized"}, 401)
            return
        if self.path == "/gallery":
            self.send_json({"folder": str(gallery_folder()), "items": gallery_items()})
            return
        if self.path.startswith("/gallery/"):
            name = self.path[len("/gallery/"):]
            if "/" in name or "\\" in name or name.startswith("."):
                self.send_json({"error": "bad name"}, 400)
                return
            image = gallery_folder() / name
            if not image.is_file():
                self.send_json({"error": "no such picture"}, 404)
                return
            self.send_bytes(image.read_bytes(), "image/png")
            return
        if self.path == "/health":
            self.send_json({"ok": True, "runtime": str(runtime(self.root)) is not None})
            return
        if self.path == "/result.json":
            result = Path(self.root) / "out" / "result.json"
            if not result.is_file():
                self.send_json({"error": "no result yet"}, 404)
                return
            self.send_bytes(result.read_bytes(), "application/json")
            return
        if self.path == "/image.png":
            image = Path(self.root) / "out" / "standalone-ref.png"
            if not image.is_file():
                self.send_json({"error": "no image yet"}, 404)
                return
            self.send_bytes(image.read_bytes(), "image/png")
            return
        self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        if not self.authorized():
            self.send_json({"error": "unauthorized"}, 401)
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            request = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            self.send_json({"error": "bad json"}, 400)
            return
        if self.path == "/save":
            encoded = request.get("b64", "")
            try:
                raw = base64.b64decode(encoded)
            except Exception:
                self.send_json({"error": "bad image"}, 400)
                return
            if not raw:
                self.send_json({"error": "no image"}, 400)
                return
            target = save_to_gallery(raw, request.get("prompt", ""))
            self.send_json({"path": str(target), "folder": str(gallery_folder())})
            return
        if self.path != "/v1/images/generations":
            self.send_json({"error": "not found"}, 404)
            return
        prompt = request.get("prompt", "a lovely cat")
        steps = int(request.get("steps", 4))
        seed = int(request.get("seed", 42))
        width = int(request.get("width", 512))
        height = int(request.get("height", 512))
        data, error = generate(self.root, prompt, steps, seed, width, height)
        if error:
            self.send_json({"error": error}, 500)
            return
        saved = ""
        if self.keep_in_gallery:
            try:
                saved = str(save_to_gallery(base64.b64decode(data), prompt))
            except Exception as failure:
                saved = ""
                sys.stderr.write("could not save the picture: %s\n" % failure)
        self.send_json({"created": 0, "data": [{"b64_json": data}], "saved": saved})


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--root", default=os.path.expanduser("~/.local/at2i"))
    parser.add_argument("--token-file", default=str(TOKEN_PATH))
    parser.add_argument("--no-gallery", action="store_true")
    parser.add_argument("--no-discovery", action="store_true")
    parser.add_argument("--name", default="at2i")
    args = parser.parse_args(argv)
    Handler.root = args.root
    Handler.expected = read_token(args.token_file)
    Handler.keep_in_gallery = not args.no_gallery
    global GALLERY_ROOT
    GALLERY_ROOT = args.root
    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    if not args.no_discovery:
        start_discovery(args.port, args.name)
    sys.stderr.write("at2i lan service on %d root %s\n" % (args.port, args.root))
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
