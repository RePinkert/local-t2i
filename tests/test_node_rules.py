from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NODE = ROOT / "src" / "apk" / "node"


def read(name):
    return (NODE / "com" / "at2i" / "node" / name).read_text(encoding="utf-8")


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


def test_the_lora_retry_stays_on_npu_and_never_falls_back_to_cpu():
    server = read("NodeServer.java")
    assert "retrying on npu without lora" in server
    assert "falling back to the cpu" not in server
    assert "--max-vram" not in server


def test_the_picture_guard_checks_noise_and_color_diversity():
    server = read("NodeServer.java")
    assert "PictureCheck.looksWrong" in server
    check = read("PictureCheck.java")
    assert "small / full < 0.6" in check
    assert "seen.size() < 2000" in check


def test_qnn_vae_url_return_and_async_album_are_wired():
    server = read("NodeServer.java")
    assert "runQnnVae(" in server
    assert "AT2I_DUMP_LATENT" in server
    assert "AT2I_SKIP_VAE" in server
    assert "saveToAlbumAsync" not in server
    activity = read("MainActivity.java")
    assert "OnBackInvokedCallback" in activity
    assert "handleBackNavigation()" in activity
    assert "at2iHandleBack" in activity
    assert "confirmExitOnBack()" in activity
    assert "notifyConnectResult(" in activity
    assert 'candidate + "health"' in activity
    tel = read("SystemTelemetry.java")
    assert "BATTERY_PROPERTY_CURRENT_AVERAGE" in tel
    assert r'\"plugged\"' in tel
    cancel_body = method_body(server, "private TinyHttp.Answer cancelActive()")
    assert "NativeFastDit.nativeCancel();" in cancel_body
    pipe = (NODE / "com" / "at2i" / "node" / "vk" / "VkPipeline.java").read_text(encoding="utf-8")
    assert pipe.count("NativeFastDit.nativeRunPass(") == 2
    assert "checkCancel(cancel);" in pipe[pipe.index("NativeFastDit.nativeRunPass("):pipe.index("NPU FastDiT 执行失败")]
    assert "AlbumStore.save(" in server
    assert "resolveSeed(" in server
    assert "SecureRandom" in server
    assert "availableMb < 3500" in server
    assert '"/gallery/" + picture.getName()' in server
    store = read("ModelStore.java")
    assert "hasQnnVae()" in store
    assert "libqnn_vae_dec.so" in store


def test_lora_trigger_word_is_persisted_injected_and_cleaned_on_delete():
    store = read("ModelStore.java")
    server = read("NodeServer.java")
    page = (ROOT / "src" / "device" / "index.html").read_text(encoding="utf-8")
    assert "loraTrigger(" in store
    assert "setLoraTrigger(" in store
    assert "removeLoraTrigger(" in store
    assert "loraStrength(String name)" in store
    assert "removeLoraStrength(" in store
    assert '"/loras/trigger"' in server
    assert "store.removeLoraTrigger(" in server
    assert "store.removeLoraStrength(" in server
    assert "store.loraTrigger(" in server
    assert "loraTriggerModal" in page
    assert "openLoraTriggerModal" in page


def test_both_engines_share_the_seed_contract():
    server = read("NodeServer.java")
    assert "private static long resolveSeed(JSONObject body)" in server
    npu = server.index("private TinyHttp.Answer generateLocked")
    vk = server.index("private TinyHttp.Answer generateVulkan")
    assert "resolveSeed(body)" in server[npu:vk]
    assert "resolveSeed(body)" in server[vk:]
    assert "SEED_RANDOM.nextInt" in server
    assert 'number(text, "seed"' not in server
    assert 'body.optLong("seed"' not in server
    assert 'snap.optLong("seed"' not in server
    assert "progressSeed = seed" in server
    assert "progressSeed = job.seed" in server
    assert '\\"seed\\":' in server
    store = read("ModelStore.java")
    assert 'prefs.getInt("job_seed"' in store
    assert '\\"seed\\":' in store


def test_the_gallery_exposes_metadata_and_a_favorite_route():
    server = read("NodeServer.java")
    assert 'path.equals("/gallery/favorite")' in server
    assert "private TinyHttp.Answer favorite(TinyHttp.Request incoming)" in server
    assert 'side.put("favorite"' in server
    assert 'resp.put("favorite"' in server
    assert 'out.put("items", array)' in server
    assert 'out.put("folder"' in server
    assert "private JSONObject galleryItem(File png)" in server
    for key in (
        "name", "url", "bytes", "prompt", "seed", "steps", "accel", "width", "height",
        "tier", "lora", "favorite", "created", "cfg", "use_loras", "base_steps",
        "tail_steps", "base_cfg", "tail_cfg",
    ):
        assert 'item.put("%s"' % key in server, key
    assert "SIDECAR_LOCK" in server
    assert ".json.tmp" in server
    assert 'getQueryParameter("favorite")' in server
    assert 'getQueryParameter("limit")' in server
    assert "JSONObject.NULL" in server
    assert 'name.endsWith(".png")' in server


def test_saving_and_sharing_keep_the_media_store_out_of_generation_and_share():
    server = read("NodeServer.java")
    activity = read("MainActivity.java")
    album = read("AlbumStore.java")
    provider = read("ShareProvider.java")
    manifest = (NODE / "AndroidManifest.xml").read_text(encoding="utf-8")
    assert "saveToAlbumAsync" not in server
    assert "writeToAlbum" not in activity
    assert "MediaStore" not in activity
    assert 'getCacheDir(), "share"' in activity
    assert "ClipData.newRawUri" in activity
    assert "ShareProvider.AUTHORITY" in activity
    assert "AlbumStore.save(" in activity
    assert "MediaStore.Images.Media.DISPLAY_NAME" in album
    assert "ContentUris.withAppendedId" in album
    assert "cursor.close()" in album
    assert "SHA-256" in album
    assert "synchronized (LOCK)" in album
    assert '"com.at2i.node.share"' in manifest
    assert 'android:name=".ShareProvider"' in manifest
    assert "OpenableColumns.DISPLAY_NAME" in provider
    assert "OpenableColumns.SIZE" in provider
    assert "ParcelFileDescriptor.open" in provider
    assert '"r".equals(mode)' in provider
    assert '"image/png"' in provider
    assert "MatrixCursor" in provider


def test_progress_label_uses_the_resolved_dimensions_of_the_active_task():
    server = read("NodeServer.java")
    prog = method_body(server, "private String progress()")
    assert "escape(store.qualityName())" not in prog
    assert "qualityLabel(" in prog
    assert "activeWidth" in prog
    assert "activeHeight" in prog
    assert "settingsDims()" in prog
    assert "computeVkTierDims(" in prog or "settingsDims()" in prog
    settings = method_body(server, "private String settingsJson()")
    assert "escape(store.qualityName())" not in settings
    assert "qualityLabel(" in settings
    assert "effectiveTier()" in settings
    dims = method_body(server, "private int[] settingsDims()")
    assert "computeVkTierDims(" in dims
    assert '"vulkan".equals(store.effectiveEngine())' in dims
    label = method_body(server, "private static String qualityLabel(")
    assert 'aspect + " · " + w + "×" + h + " px · " + steps + " 步"' in label
    npu = method_body(server, "private TinyHttp.Answer generateLocked")
    assert "activeWidth = width;" in npu
    assert "activeHeight = height;" in npu
    assert "activeAspect = resolvedAspect;" in npu
    assert "activeTier = resolvedTier;" in npu
    vk = method_body(server, "private TinyHttp.Answer generateVulkan")
    assert "activeWidth = job.width;" in vk
    assert "activeHeight = job.height;" in vk
    assert "activeAspect = aspect;" in vk
    assert "activeTier = job.tier;" in vk
    assert "int[] dims = computeVkTierDims(aspect, job.tier);" in vk
    assert "job.width = body.optInt(\"width\", dims[0]);" in vk
    assert "job.height = body.optInt(\"height\", dims[1]);" in vk


def test_w8_precompile_requires_fast_dit_capability():
    server = read("NodeServer.java")
    sched = method_body(server, "private void scheduleW8CompileIfNeeded")
    assert "fastDitReadyNow()" in sched
    assert "if (!fastDitReadyNow())" in sched
    helper = method_body(server, "private boolean fastDitReadyNow()")
    assert "SystemTelemetry.hasUsableNpu(context)" not in helper
    assert "NativeFastDit.isAvailable()" in helper
    assert "vkStore.rawDitFile(" in helper
    gen = method_body(server, "private TinyHttp.Answer generateVulkan")
    assert "boolean fastDitReady = NativeFastDit.isAvailable() && vkStore.rawDitFile(resolvedCkpt) != null" in gen
    assert "!vkStore.fastDitDisabledForMode()" in gen
    assert "if (stagedReq && !fastDitReady)" in gen
    assert "w8StagedWanted = false;" in gen
    run_vk = method_body(server, "private VkPipeline.Result runVkJob")
    assert "if (w8StagedWanted)" in run_vk
    pipeline = (NODE / "com" / "at2i" / "node" / "vk" / "VkPipeline.java").read_text(encoding="utf-8")
    assert "npuUsable" not in pipeline
    assert "final boolean useFastDit = NativeFastDit.isAvailable() && store.rawDitFile(ckptId) != null" in pipeline
    assert "!store.fastDitDisabledForMode()" in pipeline
