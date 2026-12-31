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
    assert len(templates) == 68
    assert idx.get("lora_bypass_rank") == 16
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
    assert "private static boolean isStepCfg(" in pipeline
    assert '"hybrid".equals(accel)' in pipeline
    assert "private static boolean isReuseStep(" in pipeline
    assert '"turbo".equals(accel) && useFastDit' in pipeline
    assert "private static int remainingActivePasses(" in pipeline
    assert "activePassesDone" in pipeline
    assert "activePassSumMs" in pipeline
    assert "estVaeSec" in pipeline
    assert "elapsedMs / (double) si" not in pipeline
    assert "VAE_STRIDE_UNP = Flux2VaeTile.DEFAULT_STRIDE_UNP;" in pipeline
    assert "VAE_OVERLAP_PX = Flux2VaeTile.DEFAULT_OVERLAP_PX;" in pipeline
    assert "PictureCheck.looksWrong(argb, req.width, req.height)" in pipeline
    assert "PictureCheck.looksWrong(checkTmp)" not in pipeline
    cs = (VK_JAVA / "CompiledStore.java").read_text(encoding="utf-8")
    assert '"AT2W8V02|"' in cs
    ms = (ROOT / "src" / "apk" / "node" / "com" / "at2i" / "node" / "ModelStore.java").read_text(encoding="utf-8")
    assert "extractBundledLoras()" in ms
    assert "loras/bundled_loras.json" in ms
    assert '\\"credit\\"' in ms
    html = (ROOT / "src" / "device" / "index.html").read_text(encoding="utf-8")
    assert "moss_image_sft_4step_v2.0_rank1" in html
    assert "BakaPotatoLord" in html


def test_aesthetic_alignment_prompt_rope_and_full_layers():
    bpe = (VK_JAVA / "ByteLevelBpe.java").read_text(encoding="utf-8")
    assert "public int[] encodeMossPrompt(String prompt, int maxTokens)" in bpe
    pipeline = (VK_JAVA / "VkPipeline.java").read_text(encoding="utf-8")
    assert "encodeMossPrompt(req.prompt, TEXT_LEN)" in pipeline
    assert "encodeMossPrompt(req.negativePrompt, TEXT_LEN)" in pipeline
    assert "i != 2" not in pipeline
    assert "posRopeEval" in pipeline and "negRopeEval" in pipeline
    store = (VK_JAVA / "CompiledStore.java").read_text(encoding="utf-8")
    assert "TEXT_LEN = 384;" in store
    idx = json.loads((ASSETS / "templates" / "templates_index.json").read_text(encoding="utf-8"))
    assert idx.get("text_len") == 384
    for tier in idx.get("tiers") or []:
        assert tier["s_cap"] == tier["hw_cap"] + 384


def test_runtime_lora_bypass_and_default_accel_wiring():
    core = (JNI / "at2i_compiler_core.cpp").read_text(encoding="utf-8")
    hpp = (JNI / "at2i_compiler_core.hpp").read_text(encoding="utf-8")
    jni = (JNI / "at2i_compiler_jni.cpp").read_text(encoding="utf-8")
    assert "compile_dit_lora_bypass_from_pte" in core
    assert "lora_down_f16" in core and "lora_up_f16" in core
    assert "BYPASS_RANK_EXCEEDED" in core
    assert "compile_dit_lora_bypass_from_pte" in hpp
    assert "Java_com_at2i_node_vk_NativeCompiler_nativeCompileDitLoraBypassFromPte" in jni
    nc = (VK_JAVA / "NativeCompiler.java").read_text(encoding="utf-8")
    assert "nativeCompileDitLoraBypassFromPte" in nc
    cs = (VK_JAVA / "CompiledStore.java").read_text(encoding="utf-8")
    assert "loraBypassRank()" in cs
    assert "hasLoraBypassTemplate(" in cs
    assert "nativeCompileDitLoraBypassFromPte" in cs
    ms = (ROOT / "src" / "apk" / "node" / "com" / "at2i" / "node" / "ModelStore.java").read_text(encoding="utf-8")
    assert "DEFAULT_ACCEL_LORA = \"moss_image_sft_4step_v2.0_rank1\"" in ms
    assert "isAccelLoraName(" in ms
    idx = json.loads((ASSETS / "templates" / "templates_index.json").read_text(encoding="utf-8"))
    templates = idx.get("templates") or {}
    for tier in ("512", "768", "1024", "fhd", "2k"):
        for quant in ("w4a8_g128", "int4_wo_g128"):
            for cnt in (1, 8, 11):
                key = f"moss_c{cnt}_t{tier}_{quant}_lora_r16"
                assert key in templates, key
                assert templates[key].get("lora_rank") == 16


def test_apk_build_does_not_duplicate_assets_sd():
    build_ps1 = (ROOT / "scripts" / "build-apk.ps1").read_text(encoding="utf-8")
    assert "Join-Path $assets 'sd'" not in build_ps1
    assert "Add-CompressedLib $zip $runtimePath 'libat2isd.so'" in build_ps1


def test_fast_dit_jni_contract():
    java_p = ROOT / "src" / "apk" / "node" / "com" / "at2i" / "node" / "vk" / "NativeFastDit.java"
    cpp_p = ROOT / "src" / "apk" / "node" / "jni" / "at2i_fast_dit.cpp"
    build_ps1 = (ROOT / "scripts" / "build-apk.ps1").read_text(encoding="utf-8")
    java_txt = java_p.read_text(encoding="utf-8")
    cpp_txt = cpp_p.read_text(encoding="utf-8")
    assert "->" not in java_txt
    assert 'System.loadLibrary("at2i_fast_dit")' in java_txt
    assert 'dlopen("libneuralnetworks.so"' in cpp_txt
    assert "libat2i_fast_dit.so" in build_ps1


def test_vk_pipeline_native_direct_buffer_and_cold_eta_contracts():
    pipeline = (VK_JAVA / "VkPipeline.java").read_text(encoding="utf-8")
    assert "allocNativeFloatBuf(sCap * DIM)" in pipeline
    assert "xMemC.prefixSlice(hw * DIM)" in pipeline
    assert "(!useFastDit && needNeg) ? allocNativeFloatBuf(sCap * DIM) : null" in pipeline
    assert "xMemC.release();" in pipeline
    assert "startFastDitPrepare(openW8Path, hw, Math.max(posValid, negValid), fastDitHandleBox, fastDitPrepErr)" in pipeline
    assert "acquireVaeModules(logBuf)" in pipeline
    assert "releaseVaeModules()" in pipeline
    assert "(req.trace && si == 0) ? tensorStatsObj : null" in pipeline
    assert "float[] chunk = new float[8192];" in pipeline
    assert "static long computeEtaStepMs(" in pipeline
    assert "boolean hasWarmPasses = false;" in pipeline
    assert "if (si > 0 && !hasWarmPasses)" in pipeline
    assert "estVaeTiles * 0.30" in pipeline

    def py_eta_step(si, step_ms, pools_ms, pure_ms, passes, fast_dit):
        cleaned = max(1, step_ms - max(0, pools_ms))
        if si == 0 and fast_dit and pure_ms > 0:
            return min(cleaned, pure_ms + max(1, passes) * 800)
        return cleaned

    assert py_eta_step(0, 147600, 7400, 82000, 2, True) == 83600
    assert py_eta_step(0, 36800, 3600, 28200, 1, True) == 29000
    assert py_eta_step(1, 85700, 0, 84500, 2, True) == 85700
    assert py_eta_step(0, 40000, 0, 0, 1, False) == 40000
