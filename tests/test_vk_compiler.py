import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JNI = ROOT / "src" / "apk" / "node" / "jni"
VK_JAVA = ROOT / "src" / "apk" / "node" / "com" / "at2i" / "node" / "vk"
ASSETS = ROOT / "src" / "apk" / "node" / "assets"


def test_unified_vk_assets_present():
    official = json.loads((ASSETS / "vk_official_manifest.json").read_text(encoding="utf-8"))
    entries = official.get("entries") or []
    assert len(entries) == 4
    idx = json.loads((ASSETS / "templates" / "templates_index.json").read_text(encoding="utf-8"))
    templates = idx.get("templates") or {}
    assert len(templates) == 38
    for meta in templates.values():
        p = ASSETS / "templates" / meta["file"]
        assert p.is_file() and p.stat().st_size > 0


def test_compiler_supports_gguf_multi_lora_and_repack_quant():
    core = (JNI / "at2i_compiler_core.cpp").read_text(encoding="utf-8")
    hpp = (JNI / "at2i_compiler_core.hpp").read_text(encoding="utf-8")
    jni = (JNI / "at2i_compiler_jni.cpp").read_text(encoding="utf-8")
    assert "load_gguf_doc" in core
    assert "dequant_row_q4_k" in core
    assert "dequant_row_q5_k" in core
    assert "dequant_row_q6_k" in core
    assert "compile_pte_with_loras_fd" in core
    assert "compile_dit_lora_from_pte" in core
    assert "repack_quant" in core
    assert "lora_unet_" in core
    assert "lora_A.weight" in core
    assert "struct LoraSpec" in hpp
    assert "Java_com_at2i_node_vk_NativeCompiler_nativeCompilePteWithLorasFd" in jni
    assert "Java_com_at2i_node_vk_NativeCompiler_nativeCompileDitLoraFromPte" in jni
    assert "Java_com_at2i_node_vk_NativeCompiler_nativeRepackQuant" in jni
    assert "nodevk" not in jni


def test_compiled_store_slimming_and_multi_lora_overlay():
    store = (VK_JAVA / "CompiledStore.java").read_text(encoding="utf-8")
    assert "teQuantFor" in store
    assert "String keepTe = teQuantFor(keep);" in store
    assert "head_hw_cap" in store
    assert "\"fhd\".equals(tier)" in store
    assert "\"2k\".equals(tier)" in store
    assert "ensureDitLoraOverlay" in store
    assert "tryRepackDitQuant" in store
    assert "dst.delete()" in store
    for path in VK_JAVA.glob("*.java"):
        text = path.read_text(encoding="utf-8")
        assert "package com.at2i.node.vk;" in text
        assert "->" not in text, path.name
        assert "huggingface.co" not in text, path.name
    html = (ROOT / "src" / "device" / "index.html").read_text(encoding="utf-8")
    assert "@media (max-width: 759px)" in html
    assert "flex: 0 0 auto;" in html
    assert "flex-shrink: 0;" in html
    assert "@media (max-width: 520px)" in html
    main_act = (ROOT / "src" / "apk" / "node" / "com" / "at2i" / "node" / "MainActivity.java").read_text(encoding="utf-8")
    assert "WindowInsets.Type.systemBars()" in main_act
    assert "requestApplyInsets()" in main_act
    assert "FEATURE_NO_TITLE" in main_act
    manifest = (ROOT / "src" / "apk" / "node" / "AndroidManifest.xml").read_text(encoding="utf-8")
    assert "NoActionBar" in manifest


def test_the_vulkan_trace_serializes_telemetry_under_its_lock():
    pipeline = (VK_JAVA / "VkPipeline.java").read_text(encoding="utf-8")
    block = re.search(
        r"synchronized \(telemetrySeries\) \{\s*"
        r'traceObj\.put\("telemetry_series", telemetrySeries\);\s*'
        r"traceJson = traceObj\.toString\(\);\s*\}",
        pipeline,
    )
    assert block
    assert "res.traceJson = traceJson;" in pipeline
    assert "res.traceJson = traceObj.toString();" not in pipeline
