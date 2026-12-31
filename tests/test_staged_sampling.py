import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NODE = ROOT / "src" / "apk" / "node"
JNI = NODE / "jni"
VK = NODE / "com" / "at2i" / "node" / "vk"
NODE_SERVER = NODE / "com" / "at2i" / "node" / "NodeServer.java"
MODEL_STORE = NODE / "com" / "at2i" / "node" / "ModelStore.java"


def read(path):
    return path.read_text(encoding="utf-8")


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


def test_node_server_parses_staged_request_fields_and_defaults():
    server = read(NODE_SERVER)
    gen = method_body(server, "private TinyHttp.Answer generateVulkan")
    assert 'body.has("base_steps") || body.has("tail_steps")' in gen
    assert 'int reqBaseSteps = body.optInt("base_steps", 0);' in gen
    assert 'int reqTailSteps = body.optInt("tail_steps", 0);' in gen
    assert "boolean stagedReq = hasStagedFields && (reqBaseSteps + reqTailSteps) > 0;" in gen
    assert "job.baseSteps = reqBaseSteps;" in gen
    assert "job.tailSteps = reqTailSteps;" in gen
    assert "job.steps = reqBaseSteps + reqTailSteps;" in gen
    assert 'body.has("base_cfg")' in gen
    assert 'body.has("tail_cfg")' in gen
    assert "job.baseCfg = reqBaseCfg;" in gen
    assert "job.tailCfg = reqTailCfg;" in gen
    assert "1.0f" in gen
    assert "if (reqBaseSteps < 0 || reqTailSteps < 0)" in gen
    assert "base_steps 与 tail_steps 不能为负数" in gen
    assert "if (reqBaseCfg <= 0.0f)" in gen
    assert "if (reqTailCfg <= 0.0f)" in gen
    assert "final boolean useLoras = body.optBoolean(\"use_loras\", true);" in gen
    assert "if (useLoras)" in gen


def test_staged_request_requires_fast_dit_and_keeps_accel_enum():
    server = read(NODE_SERVER)
    gen = method_body(server, "private TinyHttp.Answer generateVulkan")
    assert "boolean fastDitReady = NativeFastDit.isAvailable() && vkStore.rawDitFile(resolvedCkpt) != null" in gen
    assert "!vkStore.fastDitDisabledForMode()" in gen
    assert "if (stagedReq && !fastDitReady)" in gen
    assert "staged 采样需要 NNAPI FastDiT" in gen
    assert "w8StagedWanted = true;" in gen
    pipeline = read(VK / "VkPipeline.java")
    assert "if (staged && !useFastDit)" in pipeline
    assert "staged 采样需要 NNAPI FastDiT" in pipeline
    store = read(MODEL_STORE)
    accels = re.search(r"ACCELS = \{([^}]*)\}", store, re.S)
    assert accels
    assert re.findall(r'"([^"]+)"', accels.group(1)) == ["turbo", "hybrid", "guided", "full"]


def test_node_server_background_worker_prepares_staged_caches():
    server = read(NODE_SERVER)
    worker = method_body(server, "private void scheduleW8CompileIfNeeded")
    assert "w8StagedWanted" in worker
    assert "vkStore.ditW8VariantFor(loras)" in worker
    assert "CompiledStore.W8_VARIANT_BASE" in worker
    assert "vkStore.isDitW8CacheCurrent(ckpt, baseLoras, CompiledStore.W8_VARIANT_BASE)" in worker
    assert "vkStore.isDitW8CacheCurrent(ckpt, loras, tailVariant)" in worker
    assert "vkStore.cleanupDitW8Variants(ckpt, CompiledStore.W8_VARIANT_BASE, tailVariant)" in worker
    assert "vkStore.ensureDitW8Cache(ckpt, loras, mergeCb, vkCompileCancel)" in worker
    run_vk = method_body(server, "private VkPipeline.Result runVkJob")
    assert "if (w8StagedWanted)" in run_vk
    assert "scheduleW8CompileIfNeeded();" in run_vk


def test_compiled_store_named_w8_variants_and_legacy_compatibility():
    store = read(VK / "CompiledStore.java")
    assert 'public static final String W8_VARIANT_BASE = "base";' in store
    assert "public File ditW8File(String ckptId) {" in store
    assert "return ditW8File(ckptId, null);" in store
    assert "public File ditW8File(String ckptId, String variant)" in store
    assert 'return new File(d, "dit_w8_base.bin");' in store
    assert 'return new File(d, "dit_w8_" + v + ".bin");' in store
    assert "public File ditW8SigFile(String ckptId, String variant)" in store
    assert 'return new File(d, "dit_w8_base.sig");' in store
    assert 'return new File(d, "dit_w8_" + v + ".sig");' in store
    assert "private static String checkW8Variant(String variant)" in store
    assert 'variant.matches("[A-Za-z0-9_]+")' in store
    assert "public synchronized boolean isDitW8CacheCurrent(String ckptId, List<LoraItem> loras, String variant)" in store
    assert "public void ensureDitW8Cache(" in store
    assert "String variant," in store
    assert store.count("return ditW8File(ckptId, null);") == 1
    assert store.count("return ditW8SigFile(ckptId, null);") == 1
    assert "nativeCompileDitW8CacheFd" in store


def test_compiled_store_lora_variant_hash_is_stable_and_namespaced():
    store = read(VK / "CompiledStore.java")
    variant_fn = method_body(store, "public String ditW8VariantFor(List<LoraItem> loras)")
    assert "if (loras == null || loras.isEmpty())" in variant_fn
    assert "return W8_VARIANT_BASE;" in variant_fn
    assert "li.name" in variant_fn
    assert "li.file.length()" in variant_fn
    assert "li.file.lastModified()" in variant_fn
    assert 'String.format(Locale.US, "%.3f", li.strength)' in variant_fn
    assert "return shortHash(sb.toString());" in variant_fn
    hash_fn = method_body(store, "private static String shortHash(String text)")
    assert 'MessageDigest.getInstance("SHA-256")' in hash_fn
    assert "digest(text.getBytes(StandardCharsets.UTF_8))" in hash_fn
    assert "for (int i = 0; i < 8 && i < digest.length; i++)" in hash_fn
    assert "hex.append(Integer.toHexString(v));" in hash_fn
    assert "->" not in store


def test_compiled_store_cleanup_keeps_active_variants_and_checks_disk():
    store = read(VK / "CompiledStore.java")
    cleanup = method_body(store, "public synchronized int cleanupDitW8Variants(String ckptId, String keepVariantA, String keepVariantB)")
    assert 'n.startsWith("dit_w8_")' in cleanup
    assert 'n.endsWith(".bin")' in cleanup
    assert 'n.endsWith(".sig")' in cleanup
    assert 'n.endsWith(".bin.part")' in cleanup
    assert "variant.equals(keepVariantA) || variant.equals(keepVariantB)" in cleanup
    assert "isDitW8PathActive(f)" in cleanup
    assert "markDitW8InUse" in store
    assert "activeDitW8Paths" in store
    assert "new HashSet<String>()" in store
    assert "StatFs" in store
    assert "getAvailableBytes()" in store
    assert "DIT_W8_EXPECTED_BYTES = 4762550272L" in store
    assert "DIT_W8_DISK_MARGIN_BYTES" in store
    assert "磁盘空间不足" in store
    assert "private static void ensureDitW8DiskSpace(File w8File)" in store
    assert store.index("ensureDitW8DiskSpace(w8File);") < store.index("NativeCompiler.nativeCompileDitW8CacheFd(")


def test_native_fast_dit_switch_weights_contract():
    hpp = read(JNI / "at2i_fast_dit.hpp")
    jni = read(JNI / "at2i_fast_dit_jni.cpp")
    native = read(VK / "NativeFastDit.java")
    assert "bool fast_dit_switch_weights(int64_t handle, const std::string& w8_path, std::string& err);" in hpp
    assert "Java_com_at2i_node_vk_NativeFastDit_nativeSwitchWeights" in jni
    assert "at2i::fast_dit_switch_weights(" in jni
    assert '"OK"' in jni
    assert '"ERR:"' in jni
    assert "public static native String nativeSwitchWeights(long handle, String w8Path);" in native
    assert "->" not in native


def test_cpp_rebind_switches_weights_and_reuses_compatible_spare():
    cpp = read(JNI / "at2i_fast_dit.cpp")
    assert "struct W8Mapping" in cpp
    assert "static bool load_w8_mapping(const std::string& path, W8Mapping& m, std::string& err)" in cpp
    assert "static bool w8_layout_compatible(const FastDitCtx& ctx, const W8Mapping& m)" in cpp
    assert "void adopt_w8(W8Mapping& m)" in cpp
    assert "void release_w8()" in cpp
    assert '"AT2W8V02"' in cpp and '"AT2W8V01"' in cpp
    assert "invalid dit_w8.bin layout" in cpp
    assert "incompatible dit_w8.bin layout" in cpp
    assert "ctx.header_bytes != m.header_bytes || ctx.layer_stride != m.layer_stride" in cpp
    assert "ctx.rel_offsets[i] != m.rel_offsets[i]" in cpp
    assert "g_spare_ctx->file_ino == static_cast<unsigned long long>(st.st_ino)" not in cpp
    open_fn = method_body(cpp, "int64_t fast_dit_open(const std::string& w8_path, std::string& err)")
    assert "load_w8_mapping(w8_path, mapping, err)" in open_fn
    assert "w8_layout_compatible(*g_spare_ctx, mapping)" in open_fn
    assert "ctx->adopt_w8(mapping);" in open_fn
    assert "ctx->pool.init(FastDitCtx::kThreads);" in open_fn
    assert "g_spare_ctx.reset();" in open_fn
    switch_fn = method_body(cpp, "bool fast_dit_switch_weights(int64_t handle, const std::string& w8_path, std::string& err)")
    assert "load_w8_mapping(w8_path, mapping, err)" in switch_fn
    assert "w8_layout_compatible(*ctx, mapping)" in switch_fn
    assert "ctx->adopt_w8(mapping);" in switch_fn
    assert "std::unique_lock<std::mutex> run_lk(ctx->run_mu, std::try_to_lock);" in switch_fn
    assert "FastDiT busy: pass in progress" in switch_fn
    assert "invalid FastDit handle" in switch_fn
    assert "file_ino = m.file_ino;" in cpp
    assert "file_size = m.file_size;" in cpp
    assert "mt_sec = m.mt_sec;" in cpp
    assert "mt_nsec = m.mt_nsec;" in cpp
    assert "header_bytes = m.header_bytes;" in cpp
    assert "layer_stride = m.layer_stride;" in cpp
    assert cpp.count("std::lock_guard<std::mutex> run_lk(ctx->run_mu);") >= 2
    assert "std::thread weight_thread" in cpp


def test_vk_pipeline_staged_request_fields_and_loop():
    pipeline = read(VK / "VkPipeline.java")
    assert "public int baseSteps = 0;" in pipeline
    assert "public int tailSteps = 0;" in pipeline
    assert "public float baseCfg = 0f;" in pipeline
    assert "public float tailCfg = 1.0f;" in pipeline
    assert "final boolean staged = (reqBaseSteps + reqTailSteps) > 0;" in pipeline
    assert "final int baseSteps = Math.max(0, reqBaseSteps);" in pipeline
    assert "final int tailSteps = Math.max(0, reqTailSteps);" in pipeline
    assert "int steps = staged ? (baseSteps + tailSteps) : (req.steps > 0 ? req.steps : 12);" in pipeline
    assert "baseSteps > 0 && Math.abs(baseCfg - 1.0f) > 1e-4f" in pipeline
    assert "tailSteps > 0 && Math.abs(tailCfg - 1.0f) > 1e-4f" in pipeline
    assert "MossScheduler.build(steps, NUM_TRAIN_TIMESTEPS, SHIFT, TRAINING_SHIFT);" in pipeline
    assert "remainingStagedPasses(baseSteps, tailSteps, baseCfg, tailCfg, si, numSteps)" in pipeline
    loop = method_body(pipeline, "public Result generate(Request req, AtomicBoolean cancel, final Listener listener)")
    assert "si == baseSteps" in loop
    assert "NativeFastDit.nativeSwitchWeights(fastDitHandle, tailW8File.getAbsolutePath())" in loop
    assert '"OK".equals(swRes)' in loop
    assert "switchMsStep = Math.round((System.nanoTime() - sw0) / 1e6);" in loop
    assert "stObj.put(\"stage\", stageName);" in loop
    assert "stObj.put(\"cfg_value\", stepCfgValue);" in loop
    assert "stObj.put(\"switch_ms\", switchMsStep);" in loop
    assert "String stageName = staged ? (baseStage ? \"base\" : \"tail\") : null;" in loop
    assert "boolean reuseStep = !staged" in loop
    assert "store.ditW8File(ckptId, baseVariant)" in loop
    assert "store.ditW8File(ckptId, tailVariant)" in loop
    assert "store.ditW8File(ckptId, currentVariant)" in loop
    assert "NativeFastDit.nativeClose(fastDitHandle);" in loop
    assert "store.markDitW8InUse" in loop
    assert "phObj.put(\"w8_switch_ms\", w8SwitchMs);" in pipeline
    for token in ("cfgObj.put(\"staged\", staged);", "cfgObj.put(\"base_steps\", baseSteps);",
                  "cfgObj.put(\"tail_steps\", tailSteps);", "cfgObj.put(\"base_cfg\", baseCfg);",
                  "cfgObj.put(\"tail_cfg\", tailCfg);", "cfgObj.put(\"tail_lora_names\", tailNames);",
                  "cfgObj.put(\"w8_base_variant\"", "cfgObj.put(\"w8_tail_variant\"",
                  "cfgObj.put(\"w8_base_path\"", "cfgObj.put(\"w8_tail_path\"",
                  "cfgObj.put(\"w8_base_sig\"", "cfgObj.put(\"w8_tail_sig\""):
        assert token in pipeline, token
    assert '"\\0staged\\0"' in pipeline
    assert "store.cleanupDitW8Variants(ckptId, baseVariant, tailSteps > 0 ? tailVariant : null)" in pipeline
    assert "store.ensureDitW8Cache(ckptId, new ArrayList<CompiledStore.LoraItem>(), baseVariant, mergeCb, cancel)" in pipeline
    assert "store.ensureDitW8Cache(ckptId, req.loras, mergeCb, cancel)" in pipeline
    assert "->" not in pipeline


def test_staged_pass_formula_and_non_staged_helpers_are_preserved():
    pipeline = read(VK / "VkPipeline.java")
    helper = method_body(pipeline, "private static int remainingStagedPasses(int baseSteps, int tailSteps, float baseCfg, float tailCfg, int fromSi, int numSteps)")
    assert "for (int j = fromSi; j < numSteps; j++)" in helper
    assert "boolean baseStage = j < baseSteps;" in helper
    assert "float cfgValue = baseStage ? baseCfg : tailCfg;" in helper
    assert "boolean cfgStep = Math.abs(cfgValue - 1.0f) > 1e-4f;" in helper
    assert "passes += cfgStep ? 2 : 1;" in helper
    assert "int guidedLimit = Math.max(1, (int) Math.ceil(numSteps * 0.6));" in pipeline
    assert '"hybrid".equals(accel)' in pipeline
    assert "int hybridLimit = Math.max(1, Math.min(numSteps - 1, (numSteps + 2) / 3));" in pipeline
    assert '"turbo".equals(accel) && useFastDit' in pipeline
    assert "String accel = req.accel == null ? \"full\" : req.accel;" in pipeline
    assert '"turbo".equals(accel) && Math.abs(cfg - 1.0f) > 1e-4f' in pipeline
    assert "if (staged) {" in pipeline
    cases = [
        (2, 2, 2.5, 1.0, 6),
        (2, 4, 2.5, 1.0, 8),
        (4, 4, 2.5, 1.0, 12),
        (4, 8, 2.5, 1.0, 16),
        (4, 4, 1.0, 1.0, 8),
        (2, 3, 2.5, 2.0, 10),
        (0, 4, 2.5, 1.0, 4),
        (4, 0, 2.5, 1.0, 8),
    ]
    for base_steps, tail_steps, base_cfg, tail_cfg, expected in cases:
        passes = 0
        for j in range(base_steps + tail_steps):
            cfg_value = base_cfg if j < base_steps else tail_cfg
            passes += 2 if abs(cfg_value - 1.0) > 1e-4 else 1
        assert passes == expected
