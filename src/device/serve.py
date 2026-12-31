import argparse
import base64
import hashlib
import shutil
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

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


STORAGE_CATEGORIES = (
    ("raw_redundant", "已编译原始权重（TE/VAE）", True),
    ("raw_dit", "原始 DiT 底模（NPU 必需）", False),
    ("dit_w8_dup", "重复/过期 W8 缓存", True),
    ("dit_w8_active", "NPU Fast DiT 权重缓存", False),
    ("vk_dit_unused", "闲置 Vulkan DiT 分片", True),
    ("compiled_core", "编译后核心（TE / VAE / Stem）", False),
    ("gallery", "应用内画廊图片", False),
    ("other", "LoRA / 模板 / 其他", False),
)
STORAGE_RECLAIMABLE = ("raw_redundant", "dit_w8_dup", "vk_dit_unused")


def storage_base_folder():
    root = Handler.root
    if isinstance(root, str) and root:
        return Path(root)
    return Path(os.path.expanduser("~/.local/at2i"))


def storage_vk_folder():
    return storage_base_folder() / "vk"


def file_bytes(path):
    try:
        if path.is_file():
            return path.stat().st_size
    except OSError:
        pass
    return 0


def dir_bytes(path):
    try:
        if path.is_file():
            return path.stat().st_size
        if not path.is_dir():
            return 0
    except OSError:
        return 0
    total = 0
    try:
        for child in path.rglob("*"):
            try:
                if child.is_file():
                    total += child.stat().st_size
            except OSError:
                continue
    except OSError:
        return total
    return total


def raw_dit_names(vk_root):
    names = set()
    state_path = vk_root / "state.json"
    if state_path.is_file():
        try:
            data = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        sources = data.get("sources") if isinstance(data, dict) else None
        checkpoints = sources.get("checkpoints") if isinstance(sources, dict) else None
        if isinstance(checkpoints, list):
            for item in checkpoints:
                if not isinstance(item, dict):
                    continue
                name = item.get("raw_file")
                if isinstance(name, str) and name and "/" not in name and "\\" not in name and ".." not in name:
                    names.add(name)
    return names


def is_raw_dit_name(name, known_names):
    if name in known_names:
        return True
    low = name.lower()
    if low.startswith("qwen3.5") or low.startswith("flux2-vae"):
        return False
    return "moss" in low or "dit" in low


def raw_storage_split(vk_root):
    raw_dir = vk_root / "raw"
    known = raw_dit_names(vk_root)
    dit = []
    redundant = []
    try:
        entries = sorted(raw_dir.iterdir()) if raw_dir.is_dir() else []
    except OSError:
        entries = []
    for entry in entries:
        try:
            if not entry.is_file():
                continue
        except OSError:
            continue
        if is_raw_dit_name(entry.name, known):
            dit.append(entry)
        else:
            redundant.append(entry)
    return dit, redundant


def dit_w8_entries(vk_root):
    active = []
    duplicate = []
    dit_root = vk_root / "compiled" / "dit"
    try:
        ckpt_dirs = sorted(dit_root.iterdir()) if dit_root.is_dir() else []
    except OSError:
        ckpt_dirs = []
    for ckpt in ckpt_dirs:
        try:
            if not ckpt.is_dir():
                continue
            files = sorted(ckpt.iterdir())
        except OSError:
            continue
        for entry in files:
            try:
                if not entry.is_file():
                    continue
            except OSError:
                continue
            name = entry.name
            if not name.startswith("dit_w8"):
                continue
            if name in ("dit_w8_base.bin", "dit_w8_base.sig"):
                active.append(entry)
            else:
                duplicate.append(entry)
    return active, duplicate


def vk_dit_unused_entries(vk_root):
    chunks = []
    lora_dirs = []
    dit_root = vk_root / "compiled" / "dit"
    try:
        ckpt_dirs = sorted(dit_root.iterdir()) if dit_root.is_dir() else []
    except OSError:
        ckpt_dirs = []
    for ckpt in ckpt_dirs:
        try:
            if not ckpt.is_dir():
                continue
            children = sorted(ckpt.iterdir())
        except OSError:
            continue
        for child in children:
            try:
                if child.is_dir():
                    if child.name.endswith("_lora"):
                        lora_dirs.append(child)
                    else:
                        for item in sorted(child.iterdir()):
                            if item.is_file() and item.name.startswith("moss_c") and item.name.endswith(".pte"):
                                chunks.append(item)
                    continue
                if not child.is_file():
                    continue
            except OSError:
                continue
            name = child.name
            if name.startswith("moss_c") and name.endswith(".pte"):
                chunks.append(child)
    return chunks, lora_dirs


def compiled_core_bytes(vk_root):
    compiled = vk_root / "compiled"
    total = dir_bytes(compiled / "te") + dir_bytes(compiled / "vae")
    dit_root = compiled / "dit"
    try:
        ckpt_dirs = sorted(dit_root.iterdir()) if dit_root.is_dir() else []
    except OSError:
        ckpt_dirs = []
    for ckpt in ckpt_dirs:
        try:
            if not ckpt.is_dir():
                continue
            children = sorted(ckpt.iterdir())
        except OSError:
            continue
        for child in children:
            try:
                if not child.is_dir():
                    continue
                for item in sorted(child.iterdir()):
                    if item.is_file() and item.name in ("moss_stem.pte", "moss_head.pte"):
                        total += file_bytes(item)
            except OSError:
                continue
    return total


def storage_snapshot():
    base = storage_base_folder()
    vk_root = storage_vk_folder()
    dit_raw, raw_redundant = raw_storage_split(vk_root)
    active_w8, dup_w8 = dit_w8_entries(vk_root)
    chunks, lora_dirs = vk_dit_unused_entries(vk_root)
    values = {
        "raw_redundant": sum(file_bytes(item) for item in raw_redundant),
        "raw_dit": sum(file_bytes(item) for item in dit_raw),
        "dit_w8_dup": sum(file_bytes(item) for item in dup_w8),
        "dit_w8_active": sum(file_bytes(item) for item in active_w8),
        "vk_dit_unused": sum(file_bytes(item) for item in chunks) + sum(dir_bytes(item) for item in lora_dirs),
        "compiled_core": compiled_core_bytes(vk_root),
        "gallery": dir_bytes(gallery_folder()),
    }
    assigned = sum(values[key] for key in values if key != "gallery")
    loras_bytes = 0
    for candidate in (base / "models" / "loras", base / "loras"):
        loras_bytes += dir_bytes(candidate)
    values["other"] = max(0, dir_bytes(vk_root) - assigned) + loras_bytes
    categories = []
    reclaimable_total = 0
    for key, label, reclaimable in STORAGE_CATEGORIES:
        amount = int(values.get(key, 0))
        if reclaimable:
            reclaimable_total += amount
        categories.append({
            "id": key,
            "label": label,
            "bytes": amount,
            "reclaimable": reclaimable,
        })
    try:
        usage = shutil.disk_usage(str(base if base.exists() else Path.cwd()))
        total_bytes = int(usage.total)
        free_bytes = int(usage.free)
    except OSError:
        total_bytes = 0
        free_bytes = 0
    return {
        "total_bytes": total_bytes,
        "free_bytes": free_bytes,
        "reclaimable_bytes": int(reclaimable_total),
        "categories": categories,
    }


def cleanup_storage(targets=None):
    if targets is None:
        wanted = set(STORAGE_RECLAIMABLE)
    else:
        wanted = set(target for target in targets if target in STORAGE_RECLAIMABLE)
    vk_root = storage_vk_folder()
    freed = 0
    if "raw_redundant" in wanted:
        _, redundant = raw_storage_split(vk_root)
        for path in redundant:
            try:
                size = path.stat().st_size
                path.unlink()
                freed += size
            except OSError:
                continue
    if "dit_w8_dup" in wanted:
        _, duplicate = dit_w8_entries(vk_root)
        for path in duplicate:
            try:
                size = path.stat().st_size
                path.unlink()
                freed += size
            except OSError:
                continue
    if "vk_dit_unused" in wanted:
        chunks, lora_dirs = vk_dit_unused_entries(vk_root)
        for path in chunks:
            try:
                size = path.stat().st_size
                path.unlink()
                freed += size
            except OSError:
                continue
        for folder in lora_dirs:
            try:
                size = dir_bytes(folder)
                shutil.rmtree(str(folder), ignore_errors=True)
                freed += size
            except OSError:
                continue
    return int(freed)


MAX_SEED = 2147483647
GALLERY_LOCK = threading.RLock()
ASPECTS = ["1:1", "4:3", "3:4", "16:9", "9:16", "3:2", "2:3"]
TIER_LABELS = {
    "512": "512 快速",
    "768": "768 均衡",
    "1024": "1K",
    "hd": "1K",
    "fhd": "FHD",
    "2k": "2K",
}


def is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def aspect_for_size(width, height, fallback="1:1"):
    if not is_int(width) or not is_int(height) or width <= 0 or height <= 0:
        return fallback if fallback in ASPECTS else "1:1"
    target = float(width) / float(height)
    best = ASPECTS[0]
    best_err = None
    for a in ASPECTS:
        rw, rh = a.split(":")
        err = abs(float(rw) / float(rh) - target)
        if best_err is None or err < best_err:
            best_err = err
            best = a
    return best


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def parse_seed(request):
    if "seed" not in request or request.get("seed") is None:
        return secrets.randbelow(MAX_SEED)
    value = request.get("seed")
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("seed must be an integer")
    if value < 0:
        return secrets.randbelow(MAX_SEED)
    if value > MAX_SEED:
        raise ValueError("seed out of range")
    return value


def sidecar_path(png_path):
    return png_path.with_name(png_path.name + ".json")


def legacy_prompt_path(png_path):
    return png_path.with_suffix(".txt")


def write_sidecar(png_path, meta):
    target = sidecar_path(png_path)
    payload = dict(meta)
    payload["name"] = png_path.name
    tmp = target.with_name(target.name + ".tmp")
    with GALLERY_LOCK:
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(str(tmp), str(target))


def read_sidecar(png_path):
    target = sidecar_path(png_path)
    if not target.is_file():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def gallery_item(png_path, sidecar=None):
    data = sidecar if sidecar is not None else read_sidecar(png_path)
    if not isinstance(data, dict):
        data = {}
    prompt = data.get("prompt")
    if not isinstance(prompt, str) or not prompt:
        legacy = legacy_prompt_path(png_path)
        if legacy.is_file():
            try:
                prompt = legacy.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                prompt = ""
        else:
            prompt = prompt if isinstance(prompt, str) else ""
    seed = data.get("seed")
    if not is_int(seed):
        seed = None
    steps = data.get("steps") if is_int(data.get("steps")) else 0
    accel = data.get("accel") if isinstance(data.get("accel"), str) else ""
    width = data.get("width") if is_int(data.get("width")) else 0
    height = data.get("height") if is_int(data.get("height")) else 0
    tier = data.get("tier") if isinstance(data.get("tier"), str) else ""
    stored_label = data.get("tier_label") if isinstance(data.get("tier_label"), str) else ""
    tier_label = TIER_LABELS.get(tier, stored_label)
    aspect = data.get("aspect") if isinstance(data.get("aspect"), str) else ""
    if aspect not in ASPECTS:
        aspect = aspect_for_size(width, height, "1:1")
    lora = data.get("lora") if isinstance(data.get("lora"), str) else ""
    favorite = data.get("favorite") if isinstance(data.get("favorite"), bool) else False
    created = data.get("created")
    if not is_int(created):
        try:
            created = int(png_path.stat().st_mtime * 1000)
        except OSError:
            created = 0
    cfg = data.get("cfg") if is_number(data.get("cfg")) else 1.0
    use_loras = data.get("use_loras") if isinstance(data.get("use_loras"), bool) else True
    base_steps = data.get("base_steps") if is_int(data.get("base_steps")) else 0
    tail_steps = data.get("tail_steps") if is_int(data.get("tail_steps")) else 0
    base_cfg = data.get("base_cfg") if is_number(data.get("base_cfg")) else 0
    tail_cfg = data.get("tail_cfg") if is_number(data.get("tail_cfg")) else 1.0
    try:
        size = png_path.stat().st_size
    except OSError:
        size = 0
    return {
        "name": png_path.name,
        "url": "/gallery/" + png_path.name,
        "bytes": size,
        "prompt": prompt,
        "seed": seed,
        "steps": steps,
        "accel": accel,
        "width": width,
        "height": height,
        "tier": tier,
        "tier_label": tier_label,
        "aspect": aspect,
        "lora": lora,
        "favorite": favorite,
        "created": created,
        "cfg": cfg,
        "use_loras": use_loras,
        "base_steps": base_steps,
        "tail_steps": tail_steps,
        "base_cfg": base_cfg,
        "tail_cfg": tail_cfg,
    }


def save_to_gallery(raw, prompt, meta=None):
    target = gallery_folder()
    target.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = target / ("at2i-%s.png" % stamp)
    counter = 1
    while path.exists():
        path = target / ("at2i-%s-%d.png" % (stamp, counter))
        counter += 1
    path.write_bytes(raw)
    data = {
        "name": path.name,
        "prompt": prompt if isinstance(prompt, str) else "",
        "seed": None,
        "steps": 0,
        "accel": "",
        "width": 0,
        "height": 0,
        "tier": "",
        "tier_label": "",
        "aspect": "",
        "lora": "",
        "favorite": False,
        "created": int(time.time() * 1000),
        "cfg": 1.0,
        "use_loras": True,
        "base_steps": 0,
        "tail_steps": 0,
        "base_cfg": 0,
        "tail_cfg": 1.0,
    }
    if isinstance(meta, dict):
        data.update(meta)
    write_sidecar(path, data)
    return path


def save_to_album(raw):
    folder = shared_folder()
    if folder is None:
        return None
    folder.mkdir(parents=True, exist_ok=True)
    display_name = "at2i-%s.png" % hashlib.sha256(raw).hexdigest()[:16]
    target = folder / display_name
    already_existed = target.is_file()
    if not already_existed:
        tmp = folder / (display_name + ".tmp")
        tmp.write_bytes(raw)
        os.replace(str(tmp), str(target))
        scan_media(target)
    return {
        "ok": True,
        "path": str(target),
        "uri": "file://" + str(target),
        "display_name": display_name,
        "bytes": len(raw),
        "already_existed": already_existed,
        "folder": str(folder),
    }


def gallery_items(favorite=False, limit=24):
    items = []
    try:
        paths = list(gallery_folder().glob("*.png"))
    except OSError:
        return []
    for path in paths:
        if not path.is_file():
            continue
        try:
            items.append(gallery_item(path))
        except OSError:
            continue
    if favorite:
        items = [item for item in items if item["favorite"]]
    items.sort(key=lambda item: (item["created"], item["name"]), reverse=True)
    if limit is not None:
        items = items[:limit]
    return items


def generation_meta(request, prompt, seed, steps, width, height, base_steps, tail_steps):
    accel = request.get("accel")
    if not isinstance(accel, str) or not accel:
        accel = "full"
    tier = request.get("tier")
    if not isinstance(tier, str):
        tier = ""
    aspect = request.get("aspect")
    if not isinstance(aspect, str) or aspect not in ASPECTS:
        aspect = aspect_for_size(width, height, "1:1")
    lora = request.get("lora")
    if isinstance(lora, str):
        names = []
        for part in lora.split(","):
            clean = part.strip()
            if clean.endswith(".safetensors"):
                clean = clean[:-len(".safetensors")]
            names.append(clean)
        lora = ",".join(name for name in names if name)
    else:
        lora = ""
    cfg = request.get("cfg")
    if not is_number(cfg):
        cfg = 3.0
    use_loras = request.get("use_loras")
    if not isinstance(use_loras, bool):
        use_loras = True
    base_cfg = request.get("base_cfg")
    if not is_number(base_cfg):
        base_cfg = 0
    tail_cfg = request.get("tail_cfg")
    if not is_number(tail_cfg):
        tail_cfg = 1.0
    return {
        "prompt": prompt,
        "seed": seed,
        "steps": steps,
        "accel": accel,
        "width": width,
        "height": height,
        "tier": tier,
        "tier_label": TIER_LABELS.get(tier, ""),
        "aspect": aspect,
        "lora": lora,
        "favorite": False,
        "created": int(time.time() * 1000),
        "cfg": cfg,
        "use_loras": use_loras,
        "base_steps": base_steps,
        "tail_steps": tail_steps,
        "base_cfg": base_cfg,
        "tail_cfg": tail_cfg,
    }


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
        if header.strip() == "Bearer %s" % self.expected:
            return True
        if self.headers.get("X-AT2I-Token", "").strip() == self.expected:
            return True
        query = parse_qs(urlsplit(self.path).query)
        return query.get("token", [""])[0] == self.expected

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
        split = urlsplit(self.path)
        route = split.path
        query = parse_qs(split.query)
        if route == "/vendor/anime.min.js":
            vendor = Path(__file__).resolve().parent / "vendor" / "anime.min.js"
            if not vendor.is_file():
                self.send_json({"error": "not found"}, 404)
                return
            self.send_bytes(vendor.read_bytes(), "application/javascript; charset=utf-8")
            return
        if not self.authorized():
            self.send_json({"error": "unauthorized"}, 401)
            return
        if route == "/dev/runs":
            self.send_json({"runs": []})
            return
        if route.startswith("/dev/runs/"):
            self.send_json({"error": "trace not found"}, 404)
            return
        if route == "/storage":
            self.send_json(storage_snapshot())
            return
        if route == "/telemetry":
            self.send_json({
                "ctx": "app",
                "ts": int(time.time() * 1000),
                "running": False,
                "fast_dit_ready": False,
                "effective_engine": "vulkan",
                "actual_backend": "vulkan",
            })
            return
        if route == "/gallery":
            favorite = query.get("favorite", [""])[0] in ("1", "true")
            limit = 24
            limit_given = False
            if "limit" in query:
                try:
                    candidate = int(query["limit"][0])
                    if 1 <= candidate <= 500:
                        limit = candidate
                        limit_given = True
                except (ValueError, TypeError):
                    pass
            if favorite and not limit_given:
                items = gallery_items(favorite=True, limit=None)
            else:
                items = gallery_items(favorite=favorite, limit=limit)
            self.send_json({"folder": str(gallery_folder()), "items": items})
            return
        if route.startswith("/gallery/"):
            name = route[len("/gallery/"):]
            if name == "" or "/" in name or "\\" in name or ".." in name or name.startswith("."):
                self.send_json({"error": "bad name"}, 400)
                return
            if not name.endswith(".png"):
                self.send_json({"error": "no such picture"}, 404)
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
        if not isinstance(request, dict):
            self.send_json({"error": "bad json"}, 400)
            return
        if self.path == "/save":
            raw = None
            if "name" in request and request.get("name") is not None:
                name = request.get("name")
                if not isinstance(name, str):
                    self.send_json({"error": "bad name"}, 400)
                    return
                if "/" in name or "\\" in name or ".." in name:
                    self.send_json({"error": "bad name"}, 400)
                    return
                if name:
                    candidate = gallery_folder() / name
                    if candidate.is_file():
                        try:
                            raw = candidate.read_bytes()
                        except OSError:
                            raw = None
            if not raw:
                encoded = request.get("b64")
                if isinstance(encoded, str) and encoded:
                    try:
                        raw = base64.b64decode(encoded, validate=True)
                    except Exception:
                        raw = None
                else:
                    raw = None
            if not raw:
                self.send_json({"error": "no image"}, 400)
                return
            try:
                result = save_to_album(raw)
            except OSError as failure:
                self.send_json({"error": str(failure)}, 500)
                return
            if result is None:
                self.send_json({"error": "shared album folder is not available"}, 503)
                return
            self.send_json(result)
            return
        if self.path == "/gallery/favorite":
            name = request.get("name")
            if not isinstance(name, str) or not name:
                self.send_json({"error": "bad name"}, 400)
                return
            if "/" in name or "\\" in name or ".." in name or not name.endswith(".png"):
                self.send_json({"error": "bad name"}, 400)
                return
            favorite = request.get("favorite")
            if not isinstance(favorite, bool):
                self.send_json({"error": "favorite must be a boolean"}, 400)
                return
            target = gallery_folder() / name
            if not target.is_file():
                self.send_json({"error": "no such picture"}, 404)
                return
            with GALLERY_LOCK:
                side = read_sidecar(target)
                if not isinstance(side, dict):
                    side = {"name": name}
                side["favorite"] = favorite
                write_sidecar(target, side)
                item = gallery_item(target)
            self.send_json({"ok": True, "favorite": favorite, "item": item})
            return
        if self.path == "/gallery/delete":
            name = request.get("name")
            if not isinstance(name, str) or not name:
                self.send_json({"error": "bad name"}, 400)
                return
            if "/" in name or "\\" in name or ".." in name or not name.endswith(".png"):
                self.send_json({"error": "bad name"}, 400)
                return
            target = gallery_folder() / name
            if not target.is_file():
                self.send_json({"error": "no such picture"}, 404)
                return
            with GALLERY_LOCK:
                try:
                    target.unlink()
                    side = target.with_name(target.name + ".json")
                    if side.is_file():
                        side.unlink()
                except OSError as failure:
                    self.send_json({"error": str(failure)}, 500)
                    return
            self.send_json({"ok": True, "deleted": name})
            return
        if self.path == "/storage/cleanup":
            targets = request.get("targets")
            if targets is not None and not isinstance(targets, list):
                self.send_json({"error": "targets must be a list"}, 400)
                return
            if isinstance(targets, list):
                clean_targets = [item for item in targets if isinstance(item, str)]
            else:
                clean_targets = None
            freed = cleanup_storage(clean_targets)
            self.send_json({"ok": True, "freed_bytes": freed, "storage": storage_snapshot()})
            return
        if self.path != "/v1/images/generations":
            self.send_json({"error": "not found"}, 404)
            return
        try:
            prompt = request.get("prompt", "a lovely cat")
            if not isinstance(prompt, str) or not prompt:
                prompt = "a lovely cat"
            steps = int(request.get("steps", 4))
            raw_width = request.get("width", 512)
            raw_height = request.get("height", 512)
            if not is_int(raw_width) or not is_int(raw_height):
                raise ValueError("width and height must be integers")
            width = raw_width
            height = raw_height
            if width < 256 or width > 2560 or height < 256 or height > 2560:
                raise ValueError("width and height out of range")
            if "tier" in request and request.get("tier") is not None:
                tier_value = request.get("tier")
                if not isinstance(tier_value, str) or tier_value not in TIER_LABELS:
                    raise ValueError("未知的像素档位: %s" % tier_value)
            if "aspect" in request and request.get("aspect") is not None:
                aspect_value = request.get("aspect")
                if not isinstance(aspect_value, str) or aspect_value not in ASPECTS:
                    raise ValueError("未知的画面比例: %s" % aspect_value)
            req_base = request.get("base_steps")
            req_tail = request.get("tail_steps")
            base_steps = req_base if is_int(req_base) and req_base > 0 else 0
            tail_steps = req_tail if is_int(req_tail) and req_tail > 0 else 0
            if base_steps + tail_steps > 0:
                steps = base_steps + tail_steps
            seed = parse_seed(request)
        except (ValueError, TypeError) as failure:
            self.send_json({"error": str(failure)}, 400)
            return
        data, error = generate(self.root, prompt, steps, seed, width, height)
        if error:
            self.send_json({"error": error}, 500)
            return
        meta = generation_meta(request, prompt, seed, steps, width, height, base_steps, tail_steps)
        saved = ""
        name = ""
        url = ""
        if self.keep_in_gallery:
            try:
                png_path = save_to_gallery(base64.b64decode(data), prompt, meta)
                saved = str(png_path)
                name = png_path.name
                url = "/gallery/" + name
            except Exception as failure:
                saved = ""
                sys.stderr.write("could not save the picture: %s\n" % failure)
        item = {"b64_json": data, "seed": seed, "name": name, "url": url}
        self.send_json({
            "created": meta["created"],
            "seed": seed,
            "name": name,
            "url": url,
            "prompt": prompt,
            "steps": steps,
            "accel": meta["accel"],
            "width": width,
            "height": height,
            "tier": meta["tier"],
            "tier_label": meta["tier_label"],
            "aspect": meta["aspect"],
            "lora": meta["lora"],
            "favorite": False,
            "cfg": meta["cfg"],
            "use_loras": meta["use_loras"],
            "base_steps": base_steps,
            "tail_steps": tail_steps,
            "base_cfg": meta["base_cfg"],
            "tail_cfg": meta["tail_cfg"],
            "data": [item],
            "saved": saved,
        })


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
