import importlib.util
import json
import struct
import sys
import threading
import zipfile
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "host"))

from at2i import client

NODE = ROOT / "src" / "apk" / "node"
JAVA = NODE / "com" / "at2i" / "node"
VK = JAVA / "vk"
SERVE = ROOT / "src" / "device" / "serve.py"


def load_serve():
    spec = importlib.util.spec_from_file_location("at2i_storage_serve", SERVE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_align():
    script = ROOT / "scripts" / "align_apk_16k.py"
    spec = importlib.util.spec_from_file_location("at2i_align_apk", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DeviceService:
    def __init__(self, root, token=""):
        self.module = load_serve()
        self.root = root
        self.module.Handler.root = str(root)
        self.module.Handler.expected = token
        self.module.Handler.keep_in_gallery = True
        self.module.GALLERY_ROOT = str(root)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self.module.Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def get(self, path, headers=None, token=""):
        body, status = client.request("127.0.0.1", path, port=self.port, headers=headers, token=token)
        return json.loads(body.decode("utf-8")), status

    def get_raw(self, path, headers=None, token=""):
        return client.request("127.0.0.1", path, port=self.port, headers=headers, token=token)

    def post(self, path, payload, token=""):
        body, status = client.request("127.0.0.1", path, method="POST", payload=payload, port=self.port, token=token)
        return json.loads(body.decode("utf-8")), status

    def status_of(self, path, method="GET", payload=None, token=""):
        try:
            client.request("127.0.0.1", path, method=method, payload=payload, port=self.port, token=token)
        except client.ClientError as error:
            text = str(error)
            for code in (400, 401, 404, 500):
                if ("-> %d" % code) in text:
                    return code
            raise
        return 200


def write_file(path, size, byte=b"x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(byte * size)
    return path


def make_storage_tree(root):
    vk = root / "vk"
    raw = vk / "raw"
    write_file(raw / "qwen3.5-9b.safetensors", 1000)
    write_file(raw / "flux2-vae.safetensors", 200)
    write_file(raw / "moss-raw.safetensors", 5000)
    state = {"sources": {"checkpoints": [{"id": "ckpt", "raw_file": "moss-raw.safetensors"}]}}
    state_path = vk / "state.json"
    state_path.write_text(json.dumps(state), encoding="utf-8")
    compiled = vk / "compiled"
    quant = compiled / "dit" / "ckpt" / "int4_wo_g128"
    write_file(quant / "moss_stem.pte", 300)
    write_file(quant / "moss_head.pte", 200)
    write_file(quant / "moss_c0.pte", 400)
    write_file(quant / "moss_c1.pte", 100)
    write_file(compiled / "dit" / "ckpt" / "int4_wo_g128_lora" / "moss_c0.pte", 250)
    write_file(compiled / "dit" / "ckpt" / "dit_w8_base.bin", 700)
    write_file(compiled / "dit" / "ckpt" / "dit_w8_base.sig", 10)
    write_file(compiled / "dit" / "ckpt" / "dit_w8.bin", 900)
    write_file(compiled / "dit" / "ckpt" / "dit_w8.sig", 5)
    write_file(compiled / "dit" / "ckpt" / "dit_w8_old.bin", 600)
    write_file(compiled / "dit" / "ckpt" / "dit_w8_abcdef.bin", 500)
    write_file(compiled / "te" / "int4_wo_g128" / "qwen35_c0.pte", 150)
    write_file(compiled / "vae" / "vae_bn.bin", 80)
    write_file(vk / "templates" / "t.at2t.gz", 40)
    write_file(root / "out" / "at2i-a.png", 50)
    write_file(root / "out" / "at2i-a.png.json", 20)
    write_file(root / "models" / "loras" / "style.safetensors", 30)
    return state_path.stat().st_size


def test_storage_breakdown_matches_categories_and_safe_cleanup(tmp_path):
    root = tmp_path / "device"
    state_size = make_storage_tree(root)
    service = DeviceService(root)
    try:
        storage, status = service.get("/storage")
        assert status == 200
        assert set(storage) == {"total_bytes", "free_bytes", "reclaimable_bytes", "categories"}
        assert isinstance(storage["total_bytes"], int) and storage["total_bytes"] > 0
        assert isinstance(storage["free_bytes"], int) and storage["free_bytes"] >= 0
        ids = [item["id"] for item in storage["categories"]]
        assert ids == [
            "raw_redundant", "raw_dit", "dit_w8_dup", "dit_w8_active",
            "vk_dit_unused", "compiled_core", "gallery", "other",
        ]
        categories = {item["id"]: item for item in storage["categories"]}
        assert categories["raw_redundant"] == {"id": "raw_redundant", "label": "已编译原始权重（TE/VAE）", "bytes": 1200, "reclaimable": True}
        assert categories["raw_dit"] == {"id": "raw_dit", "label": "原始 DiT 底模（NPU 必需）", "bytes": 5000, "reclaimable": False}
        assert categories["dit_w8_dup"] == {"id": "dit_w8_dup", "label": "重复/过期 W8 缓存", "bytes": 2005, "reclaimable": True}
        assert categories["dit_w8_active"] == {"id": "dit_w8_active", "label": "NPU Fast DiT 权重缓存", "bytes": 710, "reclaimable": False}
        assert categories["vk_dit_unused"] == {"id": "vk_dit_unused", "label": "闲置 Vulkan DiT 分片", "bytes": 750, "reclaimable": True}
        assert categories["compiled_core"] == {"id": "compiled_core", "label": "编译后核心（TE / VAE / Stem）", "bytes": 730, "reclaimable": False}
        assert categories["gallery"] == {"id": "gallery", "label": "应用内画廊图片", "bytes": 70, "reclaimable": False}
        assert categories["other"] == {"id": "other", "label": "LoRA / 模板 / 其他", "bytes": state_size + 40 + 30, "reclaimable": False}
        assert storage["reclaimable_bytes"] == 1200 + 2005 + 750
        safe, status = service.post("/storage/cleanup", {"targets": ["raw_dit", "dit_w8_active", "compiled_core", "gallery", "other"]})
        assert status == 200
        assert safe["ok"] is True
        assert safe["freed_bytes"] == 0
        assert (root / "vk" / "raw" / "moss-raw.safetensors").is_file()
        assert (root / "vk" / "compiled" / "dit" / "ckpt" / "dit_w8_base.bin").is_file()
        assert (root / "vk" / "compiled" / "dit" / "ckpt" / "int4_wo_g128" / "moss_stem.pte").is_file()
        assert (root / "out" / "at2i-a.png").is_file()
        assert (root / "models" / "loras" / "style.safetensors").is_file()
        cleaned, status = service.post("/storage/cleanup", {})
        assert status == 200
        assert cleaned["ok"] is True
        assert cleaned["freed_bytes"] == 1200 + 2005 + 750
        assert not (root / "vk" / "raw" / "qwen3.5-9b.safetensors").exists()
        assert not (root / "vk" / "raw" / "flux2-vae.safetensors").exists()
        assert (root / "vk" / "raw" / "moss-raw.safetensors").is_file()
        assert (root / "vk" / "compiled" / "dit" / "ckpt" / "dit_w8_base.bin").is_file()
        assert not (root / "vk" / "compiled" / "dit" / "ckpt" / "dit_w8.bin").exists()
        assert not (root / "vk" / "compiled" / "dit" / "ckpt" / "dit_w8_old.bin").exists()
        assert not (root / "vk" / "compiled" / "dit" / "ckpt" / "dit_w8_abcdef.bin").exists()
        assert not (root / "vk" / "compiled" / "dit" / "ckpt" / "int4_wo_g128" / "moss_c0.pte").exists()
        assert not (root / "vk" / "compiled" / "dit" / "ckpt" / "int4_wo_g128_lora").exists()
        assert (root / "vk" / "compiled" / "dit" / "ckpt" / "int4_wo_g128" / "moss_stem.pte").is_file()
        assert (root / "vk" / "compiled" / "dit" / "ckpt" / "int4_wo_g128" / "moss_head.pte").is_file()
        assert (root / "vk" / "compiled" / "te" / "int4_wo_g128" / "qwen35_c0.pte").is_file()
        assert (root / "out" / "at2i-a.png").is_file()
        assert (root / "out" / "at2i-a.png.json").is_file()
        assert (root / "models" / "loras" / "style.safetensors").is_file()
        after = cleaned["storage"]
        assert after["reclaimable_bytes"] == 0
        remaining = {item["id"]: item["bytes"] for item in after["categories"]}
        assert remaining["raw_redundant"] == 0
        assert remaining["raw_dit"] == 5000
        assert remaining["dit_w8_dup"] == 0
        assert remaining["dit_w8_active"] == 710
        assert remaining["vk_dit_unused"] == 0
        assert remaining["gallery"] == 70
    finally:
        service.close()


def test_gallery_delete_removes_image_and_sidecar_and_validates_names(tmp_path):
    root = tmp_path / "device"
    (root / "out").mkdir(parents=True)
    service = DeviceService(root)
    try:
        write_file(root / "out" / "at2i-one.png", 33, b"\x89PNG")
        (root / "out" / "at2i-one.png.json").write_text('{"name":"at2i-one.png"}', encoding="utf-8")
        bad_payloads = [
            {}, {"name": ""}, {"name": 12}, {"name": "../at2i-one.png"}, {"name": "a/b.png"},
            {"name": "a\\b.png"}, {"name": "notpng.jpg"}, {"name": None},
        ]
        for payload in bad_payloads:
            assert service.status_of("/gallery/delete", method="POST", payload=payload) == 400
        assert service.status_of("/gallery/delete", method="POST", payload={"name": "missing.png"}) == 404
        answer, status = service.post("/gallery/delete", {"name": "at2i-one.png"})
        assert status == 200
        assert answer == {"ok": True, "deleted": "at2i-one.png"}
        assert not (root / "out" / "at2i-one.png").exists()
        assert not (root / "out" / "at2i-one.png.json").exists()
        assert service.status_of("/gallery/delete", method="POST", payload={"name": "at2i-one.png"}) == 404
    finally:
        service.close()


def test_vendor_asset_dev_runs_and_telemetry_endpoints(tmp_path, monkeypatch):
    root = tmp_path / "device"
    (root / "out").mkdir(parents=True)
    service = DeviceService(root, token="secret")
    try:
        dev_dir = tmp_path / "dev"
        (dev_dir / "vendor").mkdir(parents=True)
        (dev_dir / "vendor" / "anime.min.js").write_text("window.anime={};", encoding="utf-8")
        monkeypatch.setattr(service.module, "__file__", str(dev_dir / "serve.py"))
        raw, status = service.get_raw("/vendor/anime.min.js")
        assert status == 200
        assert raw == b"window.anime={};"
        monkeypatch.setattr(service.module, "__file__", str(SERVE))
        assert service.status_of("/vendor/anime.min.js") in (200, 404)
        assert service.status_of("/dev/runs") == 401
        for path in ("/dev/runs?token=secret", "/dev/runs"):
            headers = {"X-AT2I-Token": "secret"} if "?" not in path else None
            runs, status = service.get(path, headers=headers)
            assert status == 200
            assert runs == {"runs": []}
        runs, status = service.get("/dev/runs", token="secret")
        assert status == 200 and runs == {"runs": []}
        assert service.status_of("/dev/runs/abc", token="secret") == 404
        telemetry, status = service.get("/telemetry", token="secret")
        assert status == 200
        assert isinstance(telemetry["fast_dit_ready"], bool)
        assert isinstance(telemetry["effective_engine"], str) and telemetry["effective_engine"]
        assert isinstance(telemetry["actual_backend"], str) and telemetry["actual_backend"]
    finally:
        service.close()


def data_offset(apk_path, info):
    with open(apk_path, "rb") as fp:
        fp.seek(info.header_offset)
        sig, _, _, _, _, _, _, _, _, nlen, elen = struct.unpack("<IHHHHHIIIHH", fp.read(30))
    assert sig == 0x04034B50
    return info.header_offset + 30 + nlen + elen


def test_align_apk_preserves_deflated_so_and_aligns_arsc(tmp_path):
    align = load_align()
    src = tmp_path / "in.apk"
    dst = tmp_path / "out.apk"
    so_compressed = b"\x7fELF" + b"compressed-so" * 64
    so_stored = b"\x7fELF" + b"stored-so" * 64
    arsc = b"\x02\x00\x0c\x00" + b"resources" * 32
    with zipfile.ZipFile(src, "w") as z:
        z.writestr("resources.arsc", arsc, compress_type=zipfile.ZIP_DEFLATED)
        info = zipfile.ZipInfo("lib/arm64-v8a/libcompressed.so", date_time=(2024, 1, 2, 3, 4, 6))
        info.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(info, so_compressed)
        info = zipfile.ZipInfo("lib/arm64-v8a/libstored.so", date_time=(2024, 1, 2, 3, 4, 6))
        info.compress_type = zipfile.ZIP_STORED
        z.writestr(info, so_stored)
        z.writestr("assets/readme.txt", b"hello", compress_type=zipfile.ZIP_DEFLATED)
    align.align_apk(src, dst)
    with zipfile.ZipFile(dst, "r") as z:
        assert z.testzip() is None
        entries = {info.filename: info for info in z.infolist()}
        assert entries["resources.arsc"].compress_type == zipfile.ZIP_STORED
        assert data_offset(dst, entries["resources.arsc"]) % 4 == 0
        assert entries["lib/arm64-v8a/libcompressed.so"].compress_type == zipfile.ZIP_DEFLATED
        assert entries["lib/arm64-v8a/libstored.so"].compress_type == zipfile.ZIP_STORED
        assert data_offset(dst, entries["lib/arm64-v8a/libstored.so"]) % 16384 == 0
        assert entries["assets/readme.txt"].compress_type == zipfile.ZIP_DEFLATED
        assert z.read("resources.arsc") == arsc
        assert z.read("lib/arm64-v8a/libcompressed.so") == so_compressed
        assert z.read("lib/arm64-v8a/libstored.so") == so_stored
        assert z.read("assets/readme.txt") == b"hello"


def method_body(text, name):
    start = text.index(name)
    brace = text.index("{", start)
    depth = 0
    for i in range(brace, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[brace + 1:i]
    raise AssertionError("unterminated " + name)


def test_java_backend_storage_w8_cleanup_and_routes_contract():
    server = (JAVA / "NodeServer.java").read_text(encoding="utf-8")
    store = (VK / "CompiledStore.java").read_text(encoding="utf-8")
    pipeline = (VK / "VkPipeline.java").read_text(encoding="utf-8")
    assert 'path.equals("/storage")' in server
    assert 'path.equals("/storage/cleanup")' in server
    assert 'path.equals("/gallery/delete")' in server
    assert 'path.equals("/vendor/anime.min.js")' in server
    assert "private JSONObject storageJson()" in server
    assert "private TinyHttp.Answer storageCleanup(" in server
    assert "private TinyHttp.Answer deleteGallery(" in server
    assert "private TinyHttp.Answer vendorAsset(" in server
    assert '"application/javascript; charset=utf-8"' in server
    for label in (
        "已编译原始权重（TE/VAE）", "原始 DiT 底模（NPU 必需）", "重复/过期 W8 缓存",
        "NPU Fast DiT 权重缓存", "闲置 Vulkan DiT 分片", "编译后核心（TE / VAE / Stem）",
        "应用内画廊图片", "LoRA / 模板 / 其他",
    ):
        assert label in server
    for cid in ("raw_redundant", "raw_dit", "dit_w8_dup", "dit_w8_active", "vk_dit_unused", "compiled_core", "gallery", "other"):
        assert '"%s"' % cid in server
    assert "vkStore.clearRawRedundant()" in server
    assert "vkStore.cleanupDuplicateDitW8(" in server
    assert "vkStore.cleanupVkDitUnused()" in server
    assert "vkStore.clearRawCache(includeDit)" in server
    assert 'parsed.optBoolean("include_dit", false)' in server
    auth = method_body(server, "private boolean isAuthorized(TinyHttp.Request req)")
    assert 'parts[i].startsWith("token=")' in auth
    tel_at = server.index('path.equals("/telemetry")')
    tel_route = server[tel_at:tel_at + 1600]
    assert 'tel.put("fast_dit_ready"' in tel_route
    assert 'tel.put("effective_engine"' in tel_route
    assert 'tel.put("actual_backend"' in tel_route
    assert "path.equals(\"/dev/runs\")" in server
    assert "handleDevRunsList()" in server
    assert 'return ditW8File(ckptId, null);' in store
    assert 'return new File(d, "dit_w8_base.bin");' in store
    assert 'return new File(d, "dit_w8_base.sig");' in store
    assert "migrateLegacyW8Locked" in store
    assert 'legacySigVariant' in store
    cleaned = method_body(store, "public synchronized int cleanupDitW8Variants(String ckptId, String keepVariantA, String keepVariantB)")
    assert "migrateLegacyW8Locked(cid)" in cleaned
    assert '"dit_w8.bin".equals(n)' in cleaned
    other = method_body(store, "public synchronized long cleanupOtherQuants(String keepQuant)")
    assert 'q + "_lora"' in other
    dit_compiled = method_body(store, "private boolean isDitCompiledLocked(JSONObject ckpt, String quant)")
    assert "NativeFastDit.isAvailable() && rawDitFile(cid) != null" in dit_compiled
    assert dit_compiled.index("ditStemFile") < dit_compiled.index("NativeFastDit.isAvailable()")
    assert "ensureDitVulkanChunks" in store
    compile_fn = method_body(store, "public void compileMissingOrDirty(String quant, String tier, ProgressCb cb, AtomicBoolean cancel, boolean requireReady)")
    assert 'deleteCompiledRawSourceLocked(v, "vae")' in compile_fn
    assert 'deleteCompiledRawSourceLocked(te, "te")' in compile_fn
    clear_fn = method_body(store, "public synchronized long clearRawCache(boolean includeDit)")
    assert "NativeFastDit.isAvailable()" in clear_fn
    assert "protectDit" in clear_fn
    w8_current = method_body(store, "public synchronized boolean isDitW8CacheCurrent(String ckptId, List<LoraItem> loras, String variant)")
    assert "migrateLegacyW8Locked(cid)" in w8_current
    assert "store.ditW8File(ckptId, currentVariant)" in pipeline
    assert "store.ditW8File(ckptId, tailVariant)" in pipeline
    assert "store.cleanupDitW8Variants(ckptId, currentVariant, baseVariant)" in pipeline
    assert "ensureDitW8Cache(ckptId, req.loras, mergeCb, cancel)" in pipeline
    assert "store.hasDitStemHead(ckptId, quant)" in pipeline
    assert "public int baseSteps = 0;" in pipeline
    assert "final boolean staged = (reqBaseSteps + reqTailSteps) > 0;" in pipeline
    assert 'cfgObj.put("staged", staged);' in pipeline
    assert "fastDitDisabledForMode" in store
    assert "!store.fastDitDisabledForMode()" in pipeline
    assert "!vkStore.fastDitDisabledForMode()" in server
    assert "ensureDitVulkanChunks(ckptId, q, srcTier, cb, cancel)" in store


def test_build_and_align_scripts_compress_native_libs(tmp_path):
    build = (ROOT / "scripts" / "build-apk.ps1").read_text(encoding="utf-8")
    align = (ROOT / "scripts" / "align_apk_16k.py").read_text(encoding="utf-8")
    assert "NoCompression" not in build
    assert "function Add-CompressedLib" in build
    assert "[System.IO.Compression.CompressionLevel]::Optimal" in build
    assert "Add-CompressedLib $zip $runtimePath 'libat2isd.so'" in build
    assert "-Wl,-z,max-page-size=16384" in build
    assert "src\\device\\vendor" in build
    assert "@(Join-Path $assets 'vendor')" in build or "Join-Path $assets 'vendor'" in build
    assert "ZIP_DEFLATED" in align
    assert "ZIP_STORED" in align
    assert "resources.arsc" in align
    assert "testzip()" in align
    assert "16384" in align


def test_serve_py_storage_categories_match_java_labels():
    serve = SERVE.read_text(encoding="utf-8")
    for label in (
        "已编译原始权重（TE/VAE）", "原始 DiT 底模（NPU 必需）", "重复/过期 W8 缓存",
        "NPU Fast DiT 权重缓存", "闲置 Vulkan DiT 分片", "编译后核心（TE / VAE / Stem）",
        "应用内画廊图片", "LoRA / 模板 / 其他",
    ):
        assert label in serve
    assert 'route == "/storage"' in serve
    assert 'self.path == "/storage/cleanup"' in serve
    assert 'self.path == "/gallery/delete"' in serve
    assert 'route == "/vendor/anime.min.js"' in serve
    assert 'route == "/dev/runs"' in serve
    assert '"application/javascript; charset=utf-8"' in serve
    assert "X-AT2I-Token" in serve
