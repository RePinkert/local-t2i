import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NODE = ROOT / "src" / "apk" / "node"


def read(name):
    return (NODE / "com" / "at2i" / "node" / name).read_text(encoding="utf-8")


def test_the_node_ships_the_runtime_and_the_interface():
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


def test_the_node_downloads_the_weights_with_a_checksum():
    store = read("ModelStore.java")
    assert "SHA-256" in store
    assert "checksum mismatch" in store
    service = read("NodeService.java")
    assert "huggingface.co" in service
    assert "c2f6e92f9d08d69cc673a1003528ac8199274b3c0eaec88d5fbefe5af67bd42b" in service


def test_the_node_runs_the_runtime_with_the_prompt_it_was_given():
    server = read("NodeServer.java")
    assert 'command.add("-p")' in server
    assert "command.add(prompt +" in server
    assert "--backend" in server
    assert 'store.backend()' in server


def test_the_node_can_run_the_modern_moss_model():
    server = read("NodeServer.java")
    assert '"--diffusion-model"' in server
    assert '"--llm"' in server
    assert '"--vae"' in server
    assert '"--tokenizer"' in server
    assert "mossReady()" in server
    store = read("ModelStore.java")
    assert "MOSS-Image-SFT-Q4_K.gguf" in store
    assert "Qwen3.5-9B-UD-IQ2_XXS.gguf" in store
    assert "flux2-vae_small.safetensors" in store


def test_the_manifest_lists_the_modern_model():
    manifest = json.loads((ROOT / "models" / "models.manifest.json").read_text(encoding="utf-8"))
    files = {entry["file"] for entry in manifest["entries"]}
    assert "MOSS-Image-SFT-Q4_K.gguf" in files
    assert "Qwen3.5-9B-UD-IQ2_XXS.gguf" in files
    assert "flux2-vae_small.safetensors" in files
    assert "tokenizer.json" in files


def test_the_node_asks_for_the_lora_by_name_in_the_prompt():
    server = read("NodeServer.java")
    assert "<lora:lcm-lora-sdv1-5:1>" in server
    guarded = (
        'if ("moss".equals(store.model())) {\n'
        '            command.add(prompt);\n'
        '        } else {\n'
        '            command.add(prompt + "<lora:lcm-lora-sdv1-5:1>");\n'
        '        }'
    )
    assert guarded in server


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


def test_the_moss_gpu_path_does_not_park_params_on_the_cpu():
    server = read("NodeServer.java")
    moss_block = server.split('} else if ("moss".equals(store.model())) {')[1].split("        } else {")[0]
    assert "params-backend" not in moss_block
    assert 'te=" + te' in moss_block


def test_each_weight_downloads_to_its_own_file():
    service = read("NodeService.java")
    store = read("ModelStore.java")
    assert "checkpointQ4()" in service
    assert "checkpointQ8()" in service
    assert "store.checkpoint()," not in service
    assert "public File checkpointQ4()" in store


def test_the_node_says_what_it_is_downloading_in_readable_chinese():
    service = read("NodeService.java")
    assert "正在下载" in service
    assert "已就绪" in service


def test_the_node_apk_avoids_what_android_cannot_compile():
    for name in ("MainActivity.java", "NodeServer.java", "NodeService.java", "ModelStore.java", "TinyHttp.java"):
        text = read(name)
        assert "->" not in text, name
        assert ".resolve(" not in text, name
        assert "com.sun.net.httpserver" not in text, name


def test_the_client_app_also_avoids_lambdas():
    text = (ROOT / "src" / "apk" / "client" / "com" / "at2i" / "client" / "MainActivity.java").read_text(encoding="utf-8")
    assert "->" not in text
    assert "com.sun.net.httpserver" not in text


def test_the_cross_build_asks_for_the_toolchain_we_need():
    script = (ROOT / "scripts" / "build-android-runtime.ps1").read_text(encoding="utf-8")
    assert "android.toolchain.cmake" in script
    assert "cmake-3.22.1-windows-x86_64" in script
    assert "GGML_VULKAN=OFF" in script
    assert "arm64-v8a" in script


def test_the_client_prefers_a_discovered_node_over_the_local_default():
    text = (ROOT / "src" / "apk" / "client" / "com" / "at2i" / "client" / "MainActivity.java").read_text(encoding="utf-8")
    assert "DISCOVERY_PORT = 4711" in text
    assert "255.255.255.255" in text
    assert "startsWith(\"127.0.0.1\")" in text
    assert "getPreferences" in text


def test_the_node_answers_the_discovery_broadcast():
    text = read("NodeServer.java")
    assert "DISCOVERY_PORT" in text
    assert "at2i?" in text
    assert "startDiscovery" in text


def test_the_client_finds_a_node_without_being_told_where_it_is():
    text = (ROOT / "src" / "apk" / "client" / "com" / "at2i" / "client" / "MainActivity.java").read_text(encoding="utf-8")
    assert "127.0.0.1:8082" in text
    assert "127.0.0.1:8081" in text
    assert "probe(" in text
    assert "/health" in text


def test_the_client_keeps_its_rows_below_the_status_bar():
    text = (ROOT / "src" / "apk" / "client" / "com" / "at2i" / "client" / "MainActivity.java").read_text(encoding="utf-8")
    assert "setOnApplyWindowInsetsListener" in text
    assert "getSystemWindowInsetTop" in text


def test_the_client_can_share_the_picture_it_drew():
    text = (ROOT / "src" / "apk" / "client" / "com" / "at2i" / "client" / "MainActivity.java").read_text(encoding="utf-8")
    assert "ACTION_SEND" in text
    assert "FLAG_GRANT_READ_URI_PERMISSION" in text
    assert "MediaStore.Images.Media.RELATIVE_PATH" in text


def test_the_node_reads_the_size_and_the_step_count_from_the_request():
    server = read("NodeServer.java")
    assert 'number(text, "steps"' in server
    assert 'number(text, "width"' in server
    assert 'number(text, "height"' in server


def test_a_number_field_is_not_read_as_a_quoted_string():
    server = read("NodeServer.java")
    assert "text.charAt(start)" in server
    assert 'Integer.parseInt(text.substring(start, end))' in server


def test_the_app_offers_a_quality_switch():
    store = read("ModelStore.java")
    main = read("MainActivity.java")
    assert "nextQuality" in store
    assert "qualityName" in store
    assert "quality" in main


def test_moss_gets_more_steps_than_sd15():
    store = read("ModelStore.java")
    assert "stepsFor" in store
    assert '"moss".equals(model)' in store


def test_the_node_falls_back_to_the_cpu_when_the_gpu_gives_nothing():
    server = read("NodeServer.java")
    assert "looksWrong" in server
    assert "falling back to the cpu" in server
    assert "PictureCheck" in server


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


def test_the_gpu_path_avoids_the_broken_quantized_matmul():
    server = read("NodeServer.java")
    assert "GGML_VK_FORCE_DEQUANT_MMQ" not in server
    assert "GGML_IM2COL_F32" in server
    assert "GGML_VK_NO_F16ACC" in server
    patch = (ROOT / "scripts" / "patches" / "0001-vulkan-quantized-matmul-on-this-gpu.patch").read_bytes()
    assert b"GGML_VK_FORCE_DEQUANT_MMQ" in patch


def test_the_quantized_matmul_is_forced_down_the_dequant_route():
    patch = (ROOT / "scripts" / "patches" / "0001-vulkan-quantized-matmul-on-this-gpu.patch").read_bytes()
    assert b'getenv("GGML_VK_FORCE_DEQUANT_MMQ")' in patch
    assert b"qx_needs_dequant = mmp_map == nullptr || x_non_contig || (force_dequant && ggml_is_quantized(src0->type))" in patch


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


def test_the_quality_knob_offers_a_twenty_five_step_iteration():
    store = read("ModelStore.java")
    assert '{"quick", "good", "fine"}' in store
    assert "return 25;" in store
    assert "精细" in store
    assert "1015" in store


def test_the_gallery_serves_the_pictures_it_lists():
    server = read("NodeServer.java")
    assert '"/gallery/"' in server
    assert "image/png" in read("TinyHttp.java")
    assert "at2i-" in server


def test_the_node_saves_every_picture_into_the_system_album():
    server = read("NodeServer.java")
    assert "saveToAlbum(picture)" in server
    assert "MediaStore.Images.Media.EXTERNAL_CONTENT_URI" in server
    assert 'Environment.DIRECTORY_PICTURES + "/at2i"' in server


def test_the_node_serves_a_save_route():
    server = read("NodeServer.java")
    assert 'path.equals("/save")' in server
    assert 'field(text, "b64")' in server
    assert "Base64.decode" in server


def test_the_web_view_saves_pictures_through_the_bridge():
    activity = read("MainActivity.java")
    assert "public void save(final String encoded)" in activity
    assert "saveToAlbum(encoded)" in activity
    page = (ROOT / "src" / "device" / "index.html").read_text(encoding="utf-8")
    assert "window.android.save" in page


def test_the_moss_gpu_path_does_not_offload_params_to_the_cpu():
    server = read("NodeServer.java")
    guarded = (
        'if ("cpu".equals(backend)) {\n'
        '                command.add("--offload-to-cpu");\n'
        '            }'
    )
    assert guarded in server
    assert 'command.add("3.0");\n            command.add("--offload-to-cpu");' not in server


def test_the_node_memory_maps_the_model_weights():
    server = read("NodeServer.java")
    assert '"--mmap"' in server


def test_the_node_picks_the_text_encoder_backend_by_free_memory():
    server = read("NodeServer.java")
    assert 'String te = availableMb >= 7500 ? backend : "cpu";' in server
    assert '",te=" + te + ",vae=cpu"' in server


def test_the_node_watches_the_runtime_memory():
    server = read("NodeServer.java")
    assert "processRssKb" in server
    assert "VmRSS:" in server
    assert "destroyForcibly" in server
    assert "1200L * 1024" in server
    assert "7000L * 1024" in server
    assert "residency_kill_kb" in server


def test_the_web_view_waits_for_the_node_to_listen():
    activity = read("MainActivity.java")
    assert "onReceivedError" in activity
    assert "pageReady" in activity
    assert "127.0.0.1:8082" in activity


def test_the_page_leaves_the_size_and_the_steps_to_the_node():
    page = (ROOT / "src" / "device" / "index.html").read_text(encoding="utf-8")
    assert "width: 512" not in page
    assert "steps: 4" not in page
    assert "/progress" in page
    assert "watchProgress" in page


def test_the_moss_model_always_runs_on_the_cpu():
    server = read("NodeServer.java")
    assert "the moss model runs on the cpu" in server
    store = read("ModelStore.java")
    assert '"moss".equals(store.model())' in server
    assert "!backendAsked" in server


def test_the_request_can_pick_the_backend():
    server = read("NodeServer.java")
    assert 'field(text, "backend")' in server
    assert "backendAsked" in server
    assert "ModelStore.BACKENDS" in server
    assert 'field(text, "model")' in server
    assert "store.setModel(wantedModel)" in server


def test_moss_is_the_model_the_node_starts_with():
    store = read("ModelStore.java")
    assert 'getString("model", "moss")' in store


def test_the_quality_label_names_the_size_the_steps_and_the_time():
    store = read("ModelStore.java")
    assert "qualityName" in store
    assert "px" in store
    assert "步" in store
    assert "分" in store
