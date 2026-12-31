import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NODE = ROOT / "src" / "apk" / "node"


def read(name):
    return (NODE / "com" / "at2i" / "node" / name).read_text(encoding="utf-8")


def test_the_unified_app_ships_the_runtime_and_the_interface():
    assert not (ROOT / "src" / "apk" / "client").exists()
    manifest = (NODE / "AndroidManifest.xml").read_text(encoding="utf-8")
    assert 'package="com.at2i.node"' in manifest
    assert "android.permission.INTERNET" in manifest
    assert "android.permission.FOREGROUND_SERVICE" in manifest
    build = (ROOT / "scripts" / "build-apk.ps1").read_text(encoding="utf-8")
    assert "assets" in build
    assert "build-android-runtime.ps1" in build
    assert "index.html" in build


def test_the_node_runs_in_the_foreground():
    service = read("NodeService.java")
    assert "startForeground" in service
    assert "NodeService" in read("MainActivity.java")
    assert "startForegroundService" in read("MainActivity.java")


def test_the_node_speaks_http_without_the_jdk_server():
    server = read("NodeServer.java")
    assert "com.sun.net.httpserver" not in server
    assert "TinyHttp" in server
    tiny = read("TinyHttp.java")
    assert "ServerSocket" in tiny
    assert "0.0.0.0" in tiny


def test_the_node_downloads_only_moss_weights_with_checksums():
    store = read("ModelStore.java")
    assert "SHA-256" in store
    assert "checksum mismatch" in store
    service = read("NodeService.java")
    assert "huggingface.co" in service
    assert "902dbb0364d8b313cd91792b3cfe7c87b987386f0c5414986f3f1027b82b2225" in service
    assert "stable-diffusion-v1-5" not in service
    assert "lcm-lora-sdv1-5" not in service
    assert "taesd" not in service


def test_sd15_is_completely_removed_from_app_and_manifest():
    manifest = json.loads((ROOT / "models" / "models.manifest.json").read_text(encoding="utf-8"))
    ids = {entry["id"] for entry in manifest["entries"]}
    assert not any("sd15" in item or "taesd" in item or "lcm-lora" in item for item in ids)
    for name in ("ModelStore.java", "NodeServer.java", "NodeService.java"):
        text = read(name)
        assert "sd15" not in text.lower(), name
        assert "taesd" not in text.lower(), name
        assert "lcm-lora" not in text.lower(), name


def test_the_node_runs_moss_with_the_prompt_it_was_given():
    server = read("NodeServer.java")
    assert 'command.add("-p")' in server
    assert "command.add(effectivePrompt);" in server
    assert "--backend" in server
    assert "diffusion=HTP0,te=HTP0,vae=cpu" in server
    assert "store.backend()" in server
    assert '"--diffusion-model"' in server
    assert '"--llm"' in server
    assert '"--vae"' in server
    assert '"--tokenizer"' in server
    assert "MOSS-Image-SFT-Q4_K.gguf" in read("ModelStore.java")
    assert "Qwen3.5-9B-UD-IQ2_XXS.gguf" in read("ModelStore.java")
    assert "flux2-vae_small.safetensors" in read("ModelStore.java")


def test_the_manifest_lists_the_modern_model():
    manifest = json.loads((ROOT / "models" / "models.manifest.json").read_text(encoding="utf-8"))
    files = {entry["file"] for entry in manifest["entries"]}
    assert "MOSS-Image-SFT-Q4_K.gguf" in files
    assert "Qwen3.5-9B-UD-IQ2_XXS.gguf" in files
    assert "flux2-vae_small.safetensors" in files
    assert "tokenizer.json" in files


def test_the_node_keeps_one_generation_in_flight():
    server = read("NodeServer.java")
    assert "AtomicBoolean" in server
    assert "BUSY.compareAndSet(false, true)" in server
    assert "BUSY.set(false)" in server
    assert "another generation is already running" in server


def test_the_node_checks_free_memory_before_generating():
    server = read("NodeServer.java")
    assert '"/proc/meminfo"' in server
    assert "MemAvailable:" in server
    assert "not enough free memory to generate" in server


def test_the_hard_timeout_covers_the_longest_advertised_run():
    server = read("NodeServer.java")
    store = read("ModelStore.java")
    assert "waitFor(budgetSeconds" in server
    assert "1800 + 2L *" in server
    assert "waitFor(900" not in server
    assert "public int secondsFor(" in store


def test_npu_is_default_and_never_uses_max_vram_or_vulkan_sharding():
    store = read("ModelStore.java")
    server = read("NodeServer.java")
    page = (ROOT / "src" / "device" / "index.html").read_text(encoding="utf-8")
    assert 'getString("backend", "htp")' in store
    assert "Vulkan0-sharded" not in store
    assert "--max-vram" not in server
    assert "--lora-apply-mode" not in server
    assert "diffusion=HTP0,te=HTP0,vae=cpu" in server
    assert "off,diffusion=on" in server
    assert "^vae\\\\.=f16" in server
    assert "guidance_schedule=" in server
    assert "分片显存预算" not in page
    assert "vramGroup" not in page
    assert "Vulkan0-sharded" not in page


def test_the_node_says_what_it_is_downloading_in_readable_chinese():
    service = read("NodeService.java")
    assert "正在下载" in service
    assert "已就绪" in service
    assert "宸插氨" not in service


def test_the_node_apk_avoids_what_android_cannot_compile():
    for name in ("MainActivity.java", "NodeServer.java", "NodeService.java", "ModelStore.java", "TinyHttp.java", "SystemTelemetry.java", "LoraCheck.java", "NpuPlan.java", "AlbumStore.java", "ShareProvider.java"):
        text = read(name)
        assert "->" not in text, name
        assert ".resolve(" not in text, name
        assert "com.sun.net.httpserver" not in text, name


def test_the_cross_build_asks_for_the_toolchain_we_need():
    script = (ROOT / "scripts" / "build-android-runtime.ps1").read_text(encoding="utf-8")
    assert "android.toolchain.cmake" in script
    assert "cmake-3.22.1-windows-x86_64" in script
    assert "GGML_VULKAN=OFF" in script
    assert "arm64-v8a" in script


def test_the_unified_app_supports_discovery_insets_and_sharing():
    activity = read("MainActivity.java")
    assert "DISCOVERY_PORT = 4711" in activity
    assert "255.255.255.255" in activity
    assert "setOnApplyWindowInsetsListener" in activity
    assert "getSystemWindowInsetTop" in activity
    assert "ACTION_SEND" in activity
    assert "FLAG_GRANT_READ_URI_PERMISSION" in activity
    assert "ShareProvider.AUTHORITY" in activity
    assert "ClipData.newRawUri" in activity
    manifest = (NODE / "AndroidManifest.xml").read_text(encoding="utf-8")
    assert "com.at2i.node.share" in manifest
    assert "android:grantUriPermissions=\"true\"" in manifest
    assert "android:exported=\"false\"" in manifest


def test_the_node_answers_the_discovery_broadcast():
    text = read("NodeServer.java")
    assert "DISCOVERY_PORT" in text
    assert "at2i?" in text
    assert "startDiscovery" in text


def test_the_node_reads_the_size_and_the_step_count_from_the_request():
    server = read("NodeServer.java")
    assert 'jsonInt(body, "steps"' in server
    assert 'jsonInt(body, "width"' in server
    assert 'jsonInt(body, "height"' in server


def test_a_number_field_is_not_read_as_a_quoted_string():
    server = read("NodeServer.java")
    assert "text.charAt(start)" in server
    assert 'Integer.parseInt(text.substring(start, end))' in server


def test_the_app_exposes_aspect_ratio_fhd_budget_and_settings():
    store = read("ModelStore.java")
    server = read("NodeServer.java")
    page = (ROOT / "src" / "device" / "index.html").read_text(encoding="utf-8")
    assert "ASPECTS" in store
    assert '{"hd", "fhd"}' in store
    assert "2073600L" in store
    assert "qhd" not in store
    assert "qhd" not in page
    assert '"GGML_HEXAGON_MBUF"' in server
    assert '"cpu_fallback"' in server
    assert "widthFor" in store
    assert "heightFor" in store
    assert "Range" in store
    assert '"/settings"' in server
    assert '"/prepare"' in server
    assert '"/dismiss-job"' in server
    assert '"/cancel"' in server
    assert '"/logs"' in server
    assert '\\"rss_mb\\"' in server
    assert '"--vae-tiling"' in server
    assert '"--extra-sample-args"' in server
    assert '"-t"' in server
    assert '\\"eta_seconds\\"' in server
    assert "[hidden] { display: none !important; }" in page
    assert "meterEta" in page
    assert "cancelBtn" in page
    assert "ensureProgressPolling" in page
    assert "visibilitychange" in page
    assert "nav.tabbar" in page
    assert "fitPreviewFrame" in page
    assert "showRatioPreview(true)" in page
    assert "openLightbox" in page
    assert "@media (min-width: 760px)" in page
    assert "ratioBox" in page
    assert "aspectChips" in page
    assert "tierChips" in page
    assert "data-tier=\"draft\"" not in page
    assert "data-tier=\"preview\"" not in page
    assert "settingsPanel" in page
    assert 'data-backend="htp"' in page
    assert "loraChips" in page
    assert "startReconnect" in page
    assert "recoveryCard" in page


def test_lora_is_validated_priced_retried_without_lora_and_reported():
    server = read("NodeServer.java")
    store = read("ModelStore.java")
    plan = read("NpuPlan.java")
    page = (ROOT / "src" / "device" / "index.html").read_text(encoding="utf-8")
    assert "LoraCheck.check" in store
    assert "lora_rejected" in server
    assert "retrying on npu without lora" in server
    assert "lora_dropped" in server
    assert "lora_notice" in server
    assert "PictureCheck.looksWrong" in server
    assert "3.35" in plan
    assert "+3.35" in page or "3.35" in page
    assert "lora_dropped" in page
    assert "lora_notice" in page


def test_the_noise_check_compares_the_picture_with_its_own_blocks():
    check = read("PictureCheck.java")
    assert "deviation" in check
    assert "small / full" in check
    assert "tooFewColors" in check


def test_the_node_watches_the_numbers_the_runtime_reports():
    server = read("NodeServer.java")
    assert "unet out:" in server
    assert "unetPeak" in server


def test_the_node_reports_the_progress_of_a_run():
    server = read("NodeServer.java")
    assert '"/progress"' in server
    assert "unetDone" in server
    assert "elapsed" in server
    assert "running" in server


def test_the_node_rejects_vulkan_and_uses_npu_for_text_encoder():
    server = read("NodeServer.java")
    assert "generateVulkan" in server
    assert "diffusion=HTP0,te=HTP0,vae=cpu" in server


def test_the_node_says_which_model_file_is_missing():
    server = read("NodeServer.java")
    store = read("ModelStore.java")
    assert "missing" in server
    assert "store.missing()" in server
    assert "public String missing()" in store
    assert "the runtime" in store
    assert "503" in server
    assert "the model is not on the device yet" in server


def test_the_failed_run_carries_the_runtime_output():
    server = read("NodeServer.java")
    assert "lastRuntimeOutput" in server
    assert "escape(lastRuntimeOutput)" in server
    assert "tail.append(line)" in server


def test_the_step_selector_offers_a_twenty_five_step_iteration():
    store = read("ModelStore.java")
    assert "{4, 8, 16, 25}" in store
    assert "public int steps()" in store


def test_the_gallery_serves_the_pictures_it_lists():
    server = read("NodeServer.java")
    assert '"/gallery/"' in server
    assert 'out.put("items", array)' in server
    assert "image/png" in read("TinyHttp.java")
    assert "at2i-" in server


def test_the_node_only_saves_into_the_system_album_on_explicit_save():
    server = read("NodeServer.java")
    album = read("AlbumStore.java")
    activity = read("MainActivity.java")
    assert "saveToAlbumAsync" not in server
    assert "saveToAlbum(" not in server
    assert server.count("AlbumStore.save(") == 1
    assert activity.count("AlbumStore.save(") == 1
    assert "MediaStore.Images.Media.EXTERNAL_CONTENT_URI" in album
    assert 'Environment.DIRECTORY_PICTURES + "/at2i"' in album
    assert "MediaStore.Images.Media.DISPLAY_NAME" in album
    assert "MessageDigest" in album
    assert "SHA-256" in album
    assert "synchronized (LOCK)" in album


def test_the_node_serves_a_save_route():
    server = read("NodeServer.java")
    assert 'path.equals("/save")' in server
    assert 'body.opt("b64")' in server
    assert "Base64.decode" in server
    assert "AlbumStore.save(" in server
    assert "no image" in server


def test_the_web_view_saves_and_shares_through_the_bridge():
    activity = read("MainActivity.java")
    assert "public void save(final String encoded)" in activity
    assert "public void share(final String encoded)" in activity
    assert "saveToAlbum(encoded)" in activity
    assert "shareToAlbum(encoded)" in activity
    assert "ClipData.newRawUri" in activity
    assert "getCacheDir()" in activity
    assert "writeToAlbum" not in activity
    page = (ROOT / "src" / "device" / "index.html").read_text(encoding="utf-8")
    assert "window.android.save" in page
    assert "window.android.share" in page


def test_the_node_memory_maps_the_model_weights():
    server = read("NodeServer.java")
    assert '"--mmap"' in server


def test_the_runtime_environment_defaults_are_pinned_before_overrides():
    server = read("NodeServer.java")
    start = server.index("private String run(")
    arch = server.index('builder.environment().put("GGML_HEXAGON_ARCH"', start)
    loop = server.index("for (int i = 0; i < extraEnv.size(); i++)", start)
    assert arch < loop
    assert '"GGML_HEXAGON_RT_REPACK"' in server


def test_the_node_runs_text_encoder_on_npu_without_disk_sharding():
    server = read("NodeServer.java")
    assert "diffusion=HTP0,te=HTP0,vae=cpu" in server
    assert "--params-backend" not in server
    assert "--max-vram" not in server


def test_the_node_watches_the_runtime_memory_and_persists_jobs():
    server = read("NodeServer.java")
    service = read("NodeService.java")
    assert "processRssKb" in server
    assert "VmRSS:" in server
    assert "destroyForcibly" in server
    assert "512L * 1024" in server
    assert "7000L * 1024" in server
    assert "residency_kill_kb" in server
    assert "saveJob(" in server
    assert "markRunningJobInterrupted" in service


def test_the_web_view_waits_for_the_node_to_listen():
    activity = read("MainActivity.java")
    assert "onReceivedError" in activity
    assert "pageReady" in activity
    assert "127.0.0.1:8082" in activity


def test_the_page_never_hardcodes_a_size_or_a_step_count():
    page = (ROOT / "src" / "device" / "index.html").read_text(encoding="utf-8")
    assert "width: 512" not in page
    assert "steps: 4" not in page
    assert "/progress" in page
    assert "watchProgress" in page


def test_the_request_can_pick_the_backend():
    server = read("NodeServer.java")
    assert 'field(text, "backend")' in server
    assert "backendAsked" in server
    assert "ModelStore.BACKENDS" in server


def test_the_quality_label_names_the_ratio_dimensions_and_steps():
    store = read("ModelStore.java")
    assert "qualityName" in store
    assert "px" in store
    assert "步" in store


def test_telemetry_panel_and_one_second_timer():
    telemetry = read("SystemTelemetry.java")
    server = read("NodeServer.java")
    page = (ROOT / "src" / "device" / "index.html").read_text(encoding="utf-8")
    assert "/proc/meminfo" in telemetry
    assert "/sys/class/kgsl/kgsl-3d0" in telemetry
    assert "/proc/pressure/memory" in telemetry
    assert '"/telemetry"' in server
    assert 'id="panePerf"' in page
    assert "setInterval(watchProgress, 1000)" in page
    assert "setInterval(renderProgressClock, 1000)" in page
    assert "inFlightGenerate" in page
    assert "bench-tmp.png" in server

def test_the_telemetry_reports_only_what_it_can_measure():
    telemetry = read("SystemTelemetry.java")
    page = (ROOT / "src" / "device" / "index.html").read_text(encoding="utf-8")
    assert "BatteryManager" in telemetry
    assert "BATTERY_PROPERTY_CURRENT_NOW" in telemetry
    assert "/vendor/lib/rfsa/adsp" in telemetry
    assert "Skel.so" in telemetry
    assert "/sys/class/thermal" not in telemetry
    assert "gpuPct = 95" not in telemetry
    assert "gpuPct = 20" not in telemetry
    assert "loadPct = -1" in telemetry
    assert "getCurrentThermalStatus" in telemetry
    assert 'id="perfNpuPower"' in page
    assert 'id="perfNpuArch"' in page
    assert "npuLoad >= 0 ? npuLoad + '%' : '--'" in page

def test_the_apk_carries_the_npu_stack_and_reports_its_backends():
    server = read("NodeServer.java")
    build = (ROOT / "scripts" / "build-apk.ps1").read_text(encoding="utf-8")
    page = (ROOT / "src" / "device" / "index.html").read_text(encoding="utf-8")
    assert 'path.equals("/devices")' in server
    assert "libat2ihex.so" in server
    assert "GGML_HEXAGON_LIBHTP_DIR" in server
    assert "GGML_HEXAGON_ARCH" in server
    assert "artifacts\\hexagon" in build
    assert 'id="perfNpuDevices"' in page
    assert "fetch('/devices'" in page
    assert "buildNpuCommand" in server
    assert 'data-backend="htp"' in page

def test_a_cpu_run_is_refused_and_never_used_as_a_fallback():
    server = read("NodeServer.java")
    agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert "CPU_ALLOWED = false" in server
    assert "\"cpu is disabled" in server
    assert "falling back to the cpu" not in server
    assert "开发期禁止 CPU" in agents
