import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VK = ROOT / "research" / "executorch" / "t2i_apk"
UI = VK / "assets" / "ui" / "index.html"
SRC = VK / "src" / "com" / "at2i" / "nodevk"
JNI = VK / "jni"
MANIFEST_XML = VK / "AndroidManifest.xml"
OFFICIAL_MANIFEST = VK / "assets" / "vk_official_manifest.json"
TEMPLATES_DIR = VK / "assets" / "templates"
TEMPLATES_INDEX = TEMPLATES_DIR / "templates_index.json"

SPACE_SCALE = {4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 640, 768}
TYPE_SCALE = {12, 14, 16, 18, 20, 24, 30, 36, 48, 60, 72}

RED_LINE_PATTERNS = {
    "adb root": re.compile(r"adb\s+root"),
    "magisk": re.compile(r"magisk", re.IGNORECASE),
    "fastboot flash": re.compile(r"fastboot\s+flash"),
    "BOOT_COMPLETED": re.compile(r"BOOT_COMPLETED"),
    "pm enable": re.compile(r"pm\s+enable"),
    "termux-boot": re.compile(r"termux-boot"),
    "su": re.compile(r"(?<![A-Za-z0-9_])su(?![A-Za-z0-9_])"),
}


def _ui():
    return UI.read_text(encoding="utf-8")


def _block(text, selector):
    start = text.index(selector)
    end = text.index("}", start)
    return text[start:end]


def _write_safetensors(path, tensors, metadata=None):
    header = {}
    body = bytearray()
    for name, (dtype_str, shape, raw_bytes) in tensors.items():
        start = len(body)
        body.extend(raw_bytes)
        end = len(body)
        header[name] = {"dtype": dtype_str, "shape": list(shape), "data_offsets": [start, end]}
    if metadata:
        header["__metadata__"] = metadata
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(body))


def _ensure_cli(tmp_path):
    prebuilt = ROOT / "artifacts" / "test_at2i_compiler"
    if prebuilt.is_file() and os.access(prebuilt, os.X_OK):
        src_mtime = max((JNI / "at2i_compiler_core.cpp").stat().st_mtime, (JNI / "test_compiler_cli.cpp").stat().st_mtime)
        if prebuilt.stat().st_mtime >= src_mtime:
            return prebuilt
    gxx = shutil.which("g++")
    if not gxx:
        pytest.skip("g++ not available")
    out = tmp_path / "test_at2i_compiler"
    proc = subprocess.run(
        [
            gxx,
            "-O2",
            "-std=c++17",
            str(JNI / "at2i_compiler_core.cpp"),
            str(JNI / "test_compiler_cli.cpp"),
            "-lz",
            "-lpthread",
            "-o",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        pytest.skip(f"g++ build failed: {proc.stderr[:200]}")
    return out


def test_vk_ui_satisfies_all_design_rules():
    text = _ui()
    assert '<html lang="zh-CN">' in text
    for family in ("PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC"):
        assert family in text
    assert "line-break: strict" in text
    assert "overflow-wrap: normal" in text
    assert "word-break: normal" in text
    assert "break-all" not in text
    assert "@supports (text-spacing: auto)" in text
    assert text.count("text-spacing: auto") == 2
    for line in text.splitlines():
        if "text-spacing" in line:
            assert "text-spacing: auto" in line
    assert "letter-spacing" not in text
    assert "--leading-loose: 1.75" in text
    assert "line-height: var(--leading-loose)" in text
    placeholder = re.search(r'placeholder="([^"]+)"', text).group(1)
    assert "，" in placeholder
    assert "：" in placeholder
    assert "," not in placeholder
    assert ":" not in placeholder
    sizes = re.findall(r"font-size:\s*([^;]+);", text)
    assert sizes
    for size in sizes:
        assert size.strip().startswith("var(--text-"), size
    assert "--weight-normal: 400" in text
    assert "--weight-bold: 600" in text
    for weight in re.findall(r"font-weight:\s*([^;]+);", text):
        assert weight.strip() in ("var(--weight-normal)", "var(--weight-bold)"), weight
    for value in re.findall(r"^\s*(?:padding|margin|gap)[^:]*:\s*([^;]+);", text, re.MULTILINE):
        for part in value.split():
            assert part == "0" or part.startswith("var(--space-"), part
    for name, value in re.findall(r"--(space-\d+|text-[a-z0-9-]+):\s*(\d+)px;", text):
        assert int(value) in (SPACE_SCALE | TYPE_SCALE), (name, value)
    for value in re.findall(r"box-shadow:\s*([^;]+);", text):
        v = value.strip()
        assert v == "none" or v.startswith("var(--shadow-") or v.startswith("inset 0 0 0 1px"), v
    for value in re.findall(r"border-radius:\s*([^;]+);", text):
        assert value.strip() in ("var(--radius)", "var(--radius-full)"), value
    for banned in ("lighten(", "darken(", "saturate("):
        assert banned not in text
    for hex_color in re.findall(r"#[0-9a-fA-F]{3,8}\b", text):
        assert hex_color.lower() in ("#fff", "#ffffff"), hex_color
    used = {v.strip() for v in re.findall(r"^\s*color:\s*([^;]+);", text, re.MULTILINE)}
    allowed = {
        "var(--text-primary)",
        "var(--text-secondary)",
        "var(--text-tertiary)",
        "var(--text-disabled)",
        "var(--action-text)",
        "var(--action)",
        "var(--danger)",
    }
    assert used <= allowed, used - allowed
    assert text.count('class="primary"') == 1
    assert "color: var(--action-text)" in _block(text, "button.primary")
    dark = text[text.index("@media (prefers-color-scheme: dark)"):]
    assert "--surface: var(--grey-900)" in dark
    assert "--text-primary: var(--grey-200)" in dark


def test_vk_ui_removes_legacy_friction():
    text = _ui()
    assert "vk_manifest.json" not in text
    assert "/Android/data/" not in text
    assert "Android/data" not in text
    assert "scanFolderBtn" in text
    assert "pickFilesBtn" in text
    assert "downloadBtn" in text
    assert "compileBtn" in text
    assert "X-AT2I-Token" in text
    assert "w4a8_g128" in text
    assert "int4_wo_g128" in text


def test_vk_security_and_redlines():
    pipeline = (SRC / "VkPipeline.java").read_text(encoding="utf-8")
    server = (SRC / "NodeServer.java").read_text(encoding="utf-8")
    tiny = (SRC / "TinyHttp.java").read_text(encoding="utf-8")
    activity = (SRC / "MainActivity.java").read_text(encoding="utf-8")
    manifest = MANIFEST_XML.read_text(encoding="utf-8")

    assert "CPU_ALLOWED = false" in pipeline
    assert "CPU_ALLOWED = false" in server
    assert "getMethodMetadata(\"forward\")" in pipeline
    assert "getBackends()" in pipeline
    assert "VulkanBackend" in pipeline
    assert "Module.LOAD_MODE_MMAP" in pipeline
    assert "PictureCheck.looksWrong" in pipeline
    assert "releaseTokenizer()" in pipeline
    assert "127.0.0.1" in tiny
    assert "Access-Control-Allow-Origin" not in tiny
    assert "Access-Control-Allow-Origin" not in server
    assert "x-at2i-token" in server.lower()
    assert "ACTION_OPEN_DOCUMENT_TREE" in activity
    assert "EXTRA_ALLOW_MULTIPLE" in activity
    assert "android:versionName=\"0.5.6\"" in manifest
    assert "android:versionCode=\"9\"" in manifest
    assert "com.at2i.nodevk.MainActivity" in manifest
    assert "com.at2i.nodevk.NodeService" in manifest
    assert "android:extractNativeLibs=\"true\"" in manifest
    assert "android:largeHeap=\"true\"" in manifest

    for path in list(SRC.glob("*.java")) + [MANIFEST_XML]:
        body = path.read_text(encoding="utf-8")
        assert "huggingface.co" not in body, path
        assert "dumpsys meminfo" not in body, path
        assert "/sys/class/thermal" not in body, path
        for label, pat in RED_LINE_PATTERNS.items():
            assert not pat.search(body), f"{path} carries red line token {label}"


def test_vk_official_manifest_and_templates_index():
    official = json.loads(OFFICIAL_MANIFEST.read_text(encoding="utf-8"))
    entries = official.get("entries") or []
    assert len(entries) == 4
    roles = {e["role"] for e in entries}
    assert roles == {"moss_dit", "qwen35_te", "flux2_vae", "tokenizer"}
    for e in entries:
        assert e["url"].startswith("https://")
        assert e["size_bytes"] > 0
        assert re.fullmatch(r"[0-9a-f]{64}", e["sha256"])

    idx = json.loads(TEMPLATES_INDEX.read_text(encoding="utf-8"))
    templates = idx.get("templates") or {}
    assert len(templates) == 26
    total_gz = 0
    for name, meta in templates.items():
        fpath = TEMPLATES_DIR / meta["file"]
        assert fpath.is_file(), f"Missing {fpath}"
        assert fpath.stat().st_size > 0
        total_gz += fpath.stat().st_size
    assert total_gz <= 25 * 1024 * 1024


def test_host_compiler_inspect_sha256_hadamard_vae_embed(tmp_path):
    cli = _ensure_cli(tmp_path)

    bf16_path = tmp_path / "bf16_fused.safetensors"
    _write_safetensors(bf16_path, {
        "layers.0.proj.qkv.weight": ("BF16", [96, 32], b"\x00" * (96 * 32 * 2)),
        "layers.0.norm1.weight": ("BF16", [32], b"\x00" * 64),
    })
    r = json.loads(subprocess.run([str(cli), "inspect", str(bf16_path)], capture_output=True, text=True, check=True).stdout)
    assert r["ok"] is True
    assert r["role"] == "moss_dit"
    assert r["prefix"] == ""
    assert r["qkv_layout"] == "fused"
    assert r["quant_format"] == "bf16"

    fp8_path = tmp_path / "fp8_split.safetensors"
    _write_safetensors(fp8_path, {
        "model.diffusion_model.layers.0.proj.q.weight": ("F8_E4M3", [32, 32], b"\x00" * 1024),
        "model.diffusion_model.layers.0.proj.q.weight_scale": ("F32", [1], struct.pack("<f", 1.0)),
    })
    r = json.loads(subprocess.run([str(cli), "inspect", str(fp8_path)], capture_output=True, text=True, check=True).stdout)
    assert r["ok"] is True
    assert r["role"] == "moss_dit"
    assert r["prefix"] == "model.diffusion_model."
    assert r["qkv_layout"] == "separate"
    assert r["quant_format"] == "float8_e4m3fn"

    cq_json = json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}).encode("utf-8")
    cq_path = tmp_path / "comfy_int8.safetensors"
    _write_safetensors(cq_path, {
        "diffusion_model.layers.0.proj.q.weight": ("I8", [32, 256], b"\x00" * (32 * 256)),
        "diffusion_model.layers.0.proj.q.weight_scale": ("F32", [32, 1], b"\x00" * 128),
        "diffusion_model.layers.0.proj.q.comfy_quant": ("U8", [len(cq_json)], cq_json),
    })
    r = json.loads(subprocess.run([str(cli), "inspect", str(cq_path)], capture_output=True, text=True, check=True).stdout)
    assert r["ok"] is True
    assert r["role"] == "moss_dit"
    assert r["prefix"] == "diffusion_model."
    assert r["convrot"] is True
    assert r["convrot_groupsize"] == 256

    fm_meta = {"_quantization_metadata": json.dumps({"format": "int8_tensorwise", "layers": {"layers.0.proj.q": {"convrot": True, "convrot_groupsize": 256}}})}
    fm_path = tmp_path / "meta_int8.safetensors"
    _write_safetensors(fm_path, {
        "layers.0.proj.q.weight": ("I8", [32, 256], b"\x00" * (32 * 256)),
        "layers.0.proj.q.weight_scale": ("F32", [32, 1], b"\x00" * 128),
    }, metadata=fm_meta)
    r = json.loads(subprocess.run([str(cli), "inspect", str(fm_path)], capture_output=True, text=True, check=True).stdout)
    assert r["ok"] is True
    assert r["convrot"] is True
    assert r["convrot_groupsize"] == 256

    tao_meta = {"layers.0.proj.q.weight": json.dumps({"_type": "Int8Tensor"})}
    tao_path = tmp_path / "moss_convrot_unmarked.safetensors"
    _write_safetensors(tao_path, {
        "layers.0.proj.q._weight_qdata": ("I8", [32, 256], b"\x00" * (32 * 256)),
        "layers.0.proj.q._weight_scale": ("F32", [32, 1], b"\x00" * 128),
    }, metadata=tao_meta)
    r = json.loads(subprocess.run([str(cli), "inspect", str(tao_path)], capture_output=True, text=True, check=True).stdout)
    assert r["ok"] is True
    assert r["quant_format"] == "torchao_Int8Tensor"
    assert r["unmarked_convrot_risk"] is True

    aio_path = tmp_path / "aio.safetensors"
    _write_safetensors(aio_path, {
        "layers.0.proj.qkv.weight": ("BF16", [96, 32], b"\x00" * (96 * 32 * 2)),
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": ("BF16", [32, 32], b"\x00" * (32 * 32 * 2)),
        "vae.decoder.conv_in.weight": ("F32", [4, 4, 3, 3], b"\x00" * (4 * 4 * 9 * 4)),
        "vae.bn.running_mean": ("F32", [128], b"\x00" * 512),
        "vae.bn.running_var": ("F32", [128], b"\x00" * 512),
    })
    r = json.loads(subprocess.run([str(cli), "inspect", str(aio_path)], capture_output=True, text=True, check=True).stdout)
    assert r["ok"] is True
    assert r["role"] == "moss_aio"
    assert r["is_aio"] is True

    gguf_path = tmp_path / "bad.gguf"
    gguf_path.write_bytes(b"GGUF" + b"\x00" * 64)
    r = json.loads(subprocess.run([str(cli), "inspect", str(gguf_path)], capture_output=True, text=True, check=True).stdout)
    assert r["ok"] is False
    assert ".gguf" in r["error"]

    trunc_path = tmp_path / "trunc.safetensors"
    _write_safetensors(trunc_path, {"a.weight": ("F32", [16], b"\x00" * 64)})
    trunc_path.write_bytes(trunc_path.read_bytes()[:-16])
    r = json.loads(subprocess.run([str(cli), "inspect", str(trunc_path)], capture_output=True, text=True, check=True).stdout)
    assert r["ok"] is False

    exp_sha = hashlib.sha256(bf16_path.read_bytes()).hexdigest()
    got_sha = subprocess.run([str(cli), "sha256", str(bf16_path)], capture_output=True, text=True, check=True).stdout.strip()
    assert got_sha == exp_sha

    mean = [float(i) * 0.1 for i in range(128)]
    var = [float(i) * 0.05 + 1.0 for i in range(128)]
    vae_path = tmp_path / "vae.safetensors"
    _write_safetensors(vae_path, {
        "decoder.conv_in.weight": ("F32", [4, 4, 3, 3], b"\x00" * (4 * 4 * 9 * 4)),
        "bn.running_mean": ("F32", [128], struct.pack("<128f", *mean)),
        "bn.running_var": ("F32", [128], struct.pack("<128f", *var)),
    })
    bn_out = tmp_path / "vae_bn.bin"
    subprocess.run([str(cli), "compile-vae-bn", str(vae_path), str(bn_out)], check=True)
    assert bn_out.read_bytes() == struct.pack("<128f", *mean) + struct.pack("<128f", *var)

    emb_vals = bytes([(i % 120) - 60 & 0xFF for i in range(4 * 256)])
    emb_sc = struct.pack("<4f", 0.01, 0.02, 0.03, 0.04)
    emb_path = tmp_path / "emb.safetensors"
    _write_safetensors(emb_path, {
        "model.language_model.embed_tokens.weight": ("I8", [4, 256], emb_vals),
        "model.language_model.embed_tokens.weight_scale": ("F32", [4, 1], emb_sc),
    })
    emb_out = tmp_path / "qwen35_embed.bin"
    subprocess.run([str(cli), "compile-embed", str(emb_path), str(emb_out)], check=True)
    raw_emb = emb_out.read_bytes()
    assert raw_emb[:16] == struct.pack("<IIII", 0x454D4231, 4, 256, 0)
    assert raw_emb[16:32] == emb_sc
    assert raw_emb[32:] == emb_vals

    et_exec = ROOT / "research" / "executorch"
    sys.path.insert(0, str(et_exec))
    import random
    rng = random.Random(123)
    vals = [rng.gauss(0.0, 1.0) for _ in range(4 * 256)]
    had_bin = tmp_path / "had.bin"
    had_bin.write_bytes(struct.pack(f"<{len(vals)}f", *vals))
    subprocess.run([str(cli), "hadamard-test", str(had_bin), "4", "256", "256"], check=True)
    got_had = struct.unpack(f"<{len(vals)}f", had_bin.read_bytes())
    h_ref = list(vals)
    import math
    for r_idx in range(4):
        base = r_idx * 256
        stride = 1
        while stride < 256:
            step = stride * 4
            for b in range(0, 256, step):
                for j in range(stride):
                    a = h_ref[base + b + j]
                    bv = h_ref[base + b + j + stride]
                    c = h_ref[base + b + j + 2 * stride]
                    d = h_ref[base + b + j + 3 * stride]
                    h_ref[base + b + j] = a + bv + c - d
                    h_ref[base + b + j + stride] = a + bv - c + d
                    h_ref[base + b + j + 2 * stride] = a - bv + c + d
                    h_ref[base + b + j + 3 * stride] = -a + bv + c + d
            stride = step
        inv = 1.0 / math.sqrt(256.0)
        for j in range(256):
            h_ref[base + j] *= inv
    max_diff = max(abs(a - b) for a, b in zip(got_had, h_ref))
    assert max_diff < 1e-5


def test_vk_templates_cover_every_kernel_tier_and_chunk():
    idx = json.loads(TEMPLATES_INDEX.read_text(encoding="utf-8"))
    templates = idx["templates"]
    expected = {"flux2_vae_t256_fp16", "moss_head_dyn_fp32"}
    for quant in ("int4_wo_g128", "w4a8_g128"):
        expected.add(f"qwen35_c4_{quant}")
        expected.add(f"qwen35_c4_last_{quant}")
        expected.add(f"moss_stem_dyn_{quant}")
        for tier in ("512", "768", "1024"):
            for cnt in (1, 8, 11):
                expected.add(f"moss_c{cnt}_t{tier}_{quant}")
    assert set(templates) == expected
    for name in sorted(expected):
        fpath = TEMPLATES_DIR / templates[name]["file"]
        assert fpath.is_file(), name


def test_vk_model_panel_is_a_popup_and_not_a_banner_monolith():
    text = _ui()
    banners = text[text.index('<div class="banners"'):text.index('<main class="viewport">')]
    for moved in ("compList", "scanFolderBtn", "pickFilesBtn", "downloadBtn", "compileBtn", "prepHint"):
        assert f'id="{moved}"' not in banners, moved
    for kept in ("openModelBtn", "collapseSetupBtn", "prepCancelBtn", "prepMeterBox"):
        assert f'id="{kept}"' in banners, kept
    modal = text[text.index('<div class="lightbox" id="modelModal"'):text.index('<div class="lightbox" id="convrotWarnModal"')]
    for ident in ("compList", "scanFolderBtn", "pickFilesBtn", "downloadBtn", "compileBtn", "prepHint", "closeModelBtn", "modalCancelBtn"):
        assert f'id="{ident}"' in modal, ident
    assert 'data-tab="model"' in text
    assert "function openModelModal()" in text
    assert "function closeModelModal()" in text
    assert "prepCollapsed" in text
    assert "modelModal.hidden = true" in text


def test_vk_ui_refreshes_models_when_any_job_ends():
    text = _ui()
    body = text[text.index("async function pollProgress()"):text.index("async function refreshGallery()")]
    assert "await refreshAll();" in body
    assert "finishedJob === 'generate'" in body
    assert "activeJob = 'prepare'" in body
    assert "pendingGenerate" in body
    assert "data.status === 'preparing'" in text


def test_vk_generate_auto_prepares_when_the_kernel_is_not_ready():
    server = (SRC / "NodeServer.java").read_text(encoding="utf-8")
    store = (SRC / "CompiledStore.java").read_text(encoding="utf-8")
    pipeline = (SRC / "VkPipeline.java").read_text(encoding="utf-8")
    assert "isReadyFor(reqQuant, reqCheckpoint)" in server
    assert 'out.put("status", "preparing")' in server
    assert "startPrepareJob(reqQuant" in server
    assert "resetResultFields();" in server
    assert "public synchronized boolean isReadyFor(" in store
    assert "store.isTeReady(quant)" in pipeline
    assert "store.isDitReady(ckptId, quant)" in pipeline


def test_vk_kernel_switch_keeps_sources_and_readiness_is_per_kernel():
    store = (SRC / "CompiledStore.java").read_text(encoding="utf-8")
    assert "maybeCleanupRaw" not in store
    assert store.count("delete_raw_after_compile") == 2
    assert 'state.remove("delete_raw_after_compile")' in store
    assert 'optBoolean("delete_raw_after_compile"' not in store
    assert '!quant.equals(ckpt.optString("compiled_quant"' not in store
    assert "compiled_tiers" in store
    assert "requireSourcesLocked" in store
    assert "requireReadyLocked" in store


def test_vk_download_binds_the_role_and_rescans_keep_compiled_state():
    store = (SRC / "CompiledStore.java").read_text(encoding="utf-8")
    assert "未识别为 MOSS / Qwen3.5 / Flux.2 VAE 模型文件（识别结果：" in store
    assert "sameSourceLocked" in store
    assert 'throw new IOException("下载的 " + e.file + " 未被识别为 "' in store
    assert "if (!isRoleBound(e.role, q))" in store


def test_vk_state_file_is_never_clobbered_by_a_second_store():
    store = (SRC / "CompiledStore.java").read_text(encoding="utf-8")
    activity = (SRC / "MainActivity.java").read_text(encoding="utf-8")
    assert "new CompiledStore(" not in activity
    assert "if (changed) {" in store
    assert "state.json.bad" in store
    assert "galleryFileIn" in activity


def test_vk_soc_detection_selects_the_kernel_automatically():
    store = (SRC / "CompiledStore.java").read_text(encoding="utf-8")
    server = (SRC / "NodeServer.java").read_text(encoding="utf-8")
    assert "quant_explicit" in store
    assert "public String recommendedQuant()" in store
    assert "SystemTelemetry.isDimensity9400Class() ? TURBO_QUANT : DEFAULT_QUANT" in store
    assert "maybeAutoPrepare" in server
    assert "startBackgroundCompile" in server
    assert "auto_quant" in store


def test_vk_kernel_switch_auto_compiles_and_cleans_the_old_kernel():
    store = (SRC / "CompiledStore.java").read_text(encoding="utf-8")
    server = (SRC / "NodeServer.java").read_text(encoding="utf-8")
    ui = _ui()
    assert "cleanupOtherQuants" in store
    assert "cleanupStaleCompiledLocked" in store
    assert "/models/cleanup" in server
    assert "cleanupQuantsBtn" in ui
    assert "idleTimer" in ui


def test_vk_signing_keystore_is_pinned_across_builds():
    ks = VK / "at2i-vk-debug.keystore"
    assert ks.is_file() and ks.stat().st_size > 0
    script = (ROOT / "research" / "executorch" / "build_t2i_apk.py").read_text(encoding="utf-8")
    assert "at2i-vk-debug.keystore" in script


def test_vk_ui_does_not_overflow_at_phone_width():
    text = _ui()
    assert "@media (max-width: 520px)" in text
    assert "flex-wrap: wrap" in text
    block = text[text.index(".meter-meta {"):text.index("}", text.index(".meter-meta {"))]
    assert "flex-wrap: wrap" in block
    block = text[text.index(".where {"):text.index("}", text.index(".where {"))]
    assert "min-width: 0" in block


def test_vk_compile_entries_share_busy_state_and_show_running_progress():
    ui = _ui()
    assert "recompileBtn.disabled = true" in ui
    assert "recompileBtn.disabled = false" in ui
    assert "function refreshProgress" in ui
    assert "已显示当前任务的进度" in ui
    store = (SRC / "CompiledStore.java").read_text(encoding="utf-8")
    server = (SRC / "NodeServer.java").read_text(encoding="utf-8")
    assert "public synchronized void adoptQuant(" in store
    assert "store.adoptQuant(body.optString" in server


def test_vk_mobile_studio_does_not_shrink_the_preview_and_busy_shows_progress():
    text = _ui()
    assert "@media (max-width: 759px)" in text
    assert "flex: 0 0 auto" in text
    assert "flex-shrink: 0" in text
    assert "const show = prepareBusy || (!state.ready && !prepCollapsed);" in text
    assert "requestAnimationFrame(fitPreviewFrame);" in text


def test_vk_w4a8_stem_uses_the_verified_int4_template_and_invalidates_old_stems():
    store = (SRC / "CompiledStore.java").read_text(encoding="utf-8")
    assert "TURBO_QUANT.equals(q) ? DEFAULT_QUANT : q" in store
    assert "stem_fix_level" in store
