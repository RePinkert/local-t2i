import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NODE = ROOT / "src" / "apk" / "node"
JAVA = NODE / "com" / "at2i" / "node"
VK = JAVA / "vk"
JDK = ROOT / "tools" / "apk" / "jdk17"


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


def javac_path():
    if not JDK.is_dir():
        return None
    for child in JDK.iterdir():
        cand = child / "bin" / "javac.exe"
        if cand.is_file():
            return cand
    return None


def android_jar():
    base = ROOT / "tools" / "apk" / "platform-35"
    if not base.is_dir():
        return None
    for child in base.iterdir():
        cand = child / "android.jar"
        if cand.is_file():
            return cand
    return None


def test_accel_lora_name_only_matches_step_families(tmp_path):
    store = read(JAVA / "ModelStore.java")
    body = method_body(store, "public static boolean isAccelLoraName(String name)")
    assert 'low.contains("accel")' not in body
    assert 'low.contains("turbo")' not in body
    assert 'low.contains("dmd")' not in body
    assert "DEFAULT_ACCEL_LORA.equals(low)" in body
    for token in ("4step", "4_step", "4-step", "8step", "8_step", "8-step", "4步", "8步"):
        assert 'low.contains("%s")' % token in body, token
    four_body = method_body(store, "public static boolean isFourStepAccelLoraName(String name)")
    for token in ("4step", "4_step", "4-step", "4步"):
        assert 'low.contains("%s")' % token in four_body, token
    javac = javac_path()
    jar = android_jar()
    if javac is None or jar is None:
        pytest.skip("jdk17 or android.jar not unpacked")
    java = javac.parent / "java.exe"
    harness = tmp_path / "LoraNameHarness.java"
    harness.write_text(
        "import com.at2i.node.ModelStore;\n"
        "public class LoraNameHarness {\n"
        "  public static void main(String[] args) {\n"
        "    String[] names = {\"my_turbo_style\", \"my_accel_style\", \"my_dmd_style\","
        " \"moss_image_sft_4step_v2.0_rank1\", \"moss_image_sft_8step_v1.0_rank1\","
        " \"style_4_step_x\", \"style-8step\", \"foo4步\", \"foo8步\","
        " \"watercolor_style\"};\n"
        "    for (int i = 0; i < names.length; i++) {\n"
        "      System.out.println(names[i] + \"=\" + ModelStore.isAccelLoraName(names[i])"
        " + \":\" + ModelStore.isFourStepAccelLoraName(names[i]));\n"
        "    }\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    cls = tmp_path / "cls"
    cls.mkdir()
    sources = [
        JAVA / "ModelStore.java",
        JAVA / "LoraCheck.java",
        JAVA / "ModelCheck.java",
        JAVA / "NpuPlan.java",
        JAVA / "SystemTelemetry.java",
        harness,
    ]
    compiled = subprocess.run(
        [str(javac), "-encoding", "UTF-8", "-d", str(cls), "-cp", str(jar)] + [str(s) for s in sources],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert compiled.returncode == 0, compiled.stderr
    ran = subprocess.run(
        [str(java), "-Dfile.encoding=UTF-8", "-cp", str(cls) + os.pathsep + str(jar), "LoraNameHarness"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert ran.returncode == 0, ran.stdout + ran.stderr
    result = dict(line.split("=", 1) for line in ran.stdout.strip().splitlines())
    assert result["my_turbo_style"] == "false:false"
    assert result["my_accel_style"] == "false:false"
    assert result["my_dmd_style"] == "false:false"
    assert result["watercolor_style"] == "false:false"
    assert result["moss_image_sft_4step_v2.0_rank1"] == "true:true"
    assert result["moss_image_sft_8step_v1.0_rank1"] == "true:false"
    assert result["style_4_step_x"] == "true:true"
    assert result["style-8step"] == "true:false"
    assert result["foo4步"] == "true:true"
    assert result["foo8步"] == "true:false"


def test_vulkan_last_job_is_recorded_and_interrupted_on_startup():
    server = read(JAVA / "NodeServer.java")
    ctor = method_body(server, "public NodeServer(Context context)")
    assert "this.vkStore.markRunningJobInterrupted();" in ctor
    gen = method_body(server, "private TinyHttp.Answer generateVulkan")
    assert 'vkStore.recordLastJob("running", requestedPrompt, job.tier, aspect, job.steps, "");' in gen
    run_vk = method_body(server, "private VkPipeline.Result runVkJob")
    assert 'vkStore.recordLastJob("done", requestedPrompt, job.tier, aspect, job.steps, "");' in run_vk
    assert 'vkStore.recordLastJob("cancelled", requestedPrompt, job.tier, aspect, job.steps, "已由用户手动停止");' in run_vk
    assert 'vkStore.recordLastJob("failed", requestedPrompt, job.tier, aspect, job.steps, vkLastError);' in run_vk
    service = read(JAVA / "NodeService.java")
    assert "new ModelStore(this).markRunningJobInterrupted();" in service
    compiled = read(VK / "CompiledStore.java")
    snapshot = method_body(compiled, "public synchronized JSONObject settingsSnapshot()")
    assert 'out.put("last_job", state.optJSONObject("last_job"));' in snapshot
    dismiss = method_body(compiled, "public synchronized void dismissLastJob()")
    assert 'state.remove("last_job")' not in dismiss
    assert '"interrupted".equals(status)' in dismiss
    assert '"oom_guard".equals(status)' in dismiss
    assert 'job.put("status", "dismissed")' in dismiss
    npu_dismiss = method_body(read(JAVA / "ModelStore.java"), "public void clearJobAlert()")
    assert '"interrupted".equals(status)' in npu_dismiss
    assert '"oom_guard".equals(status)' in npu_dismiss
    assert 'putString("job_status", "dismissed")' in npu_dismiss
    settings = method_body(server, "private String settingsJson()")
    assert "vkStore.settingsSnapshot()" in settings
    handle = read(JAVA / "NodeServer.java")
    assert 'path.equals("/dismiss-job")' in handle
    dismiss_block = handle[handle.index('path.equals("/dismiss-job")'):handle.index('path.equals("/cancel")')]
    assert "store.clearJobAlert();" in dismiss_block
    assert "vkStore.dismissLastJob();" in dismiss_block


def test_set_lora_syncs_the_active_lora_csv():
    store = read(JAVA / "ModelStore.java")
    body = method_body(store, "public void setLora(String name)")
    assert "String previous = lora();" in body
    assert "activeLoras()" in body
    assert "cur.remove(previous)" in body
    assert "cur.clear()" in body
    assert "cur.add(chosen)" in body
    assert 'putString("active_loras_csv", sb.toString())' in body
    assert 'putString("lora", chosen)' in body
    assert 'putBoolean("lora_user_configured", true)' in body
    assert 'putString("lora", "")' not in body
    server = read(JAVA / "NodeServer.java")
    update = method_body(server, "private TinyHttp.Answer updateSettings")
    assert 'store.setLora(field(text, "lora"));' in update
    delete_lora = method_body(server, "private TinyHttp.Answer deleteLora")
    assert 'store.setLora("");' in delete_lora


def test_vulkan_store_accepts_the_hybrid_accel():
    compiled = read(VK / "CompiledStore.java")
    update = method_body(compiled, "public synchronized JSONObject updateSettings(JSONObject patch)")
    assert '|| "hybrid".equals(ac)' in update
    assert '"guided".equals(ac)' in update
    assert '"full".equals(ac)' in update
    assert '"turbo".equals(ac)' in update
    snapshot = method_body(compiled, "public synchronized JSONObject settingsSnapshot()")
    assert 'out.put("accel", state.optString("accel", "full"));' in snapshot
    server = read(JAVA / "NodeServer.java")
    settings = method_body(server, "private TinyHttp.Answer updateSettings")
    assert 'if (patch.has("accel")) vkPatch.put("accel", patch.optString("accel"));' in settings
    store = read(JAVA / "ModelStore.java")
    accels = re.search(r"ACCELS = \{([^}]*)\}", store, re.S)
    assert accels
    assert re.findall(r'"([^"]+)"', accels.group(1)) == ["turbo", "hybrid", "guided", "full"]


def test_progress_reports_the_fast_dit_flag():
    server = read(JAVA / "NodeServer.java")
    prog = method_body(server, "private String progress()")
    assert "boolean fastDit = isVkRun && vkUsingFastDit;" in prog
    assert '\\"fast_dit\\":' in prog
    assert '(fastDit ? "true" : "false")' in prog
    assert "if (!isRun && !vkPrepActive) {" in prog
    assert "reportedEta = -1L;" in prog
    gen = method_body(server, "private TinyHttp.Answer generateVulkan")
    assert "vkUsingFastDit = fastDitReady;" in gen
    assert "if (!SystemTelemetry.hasUsableNpu(context))" not in gen
    run_vk = method_body(server, "private VkPipeline.Result runVkJob")
    assert "vkUsingFastDit = false;" in run_vk
    helper = method_body(server, "private String progressDownloadText(boolean vkPrepActive)")
    assert 'text.contains("NPU")' in helper
    assert 'return "正在准备 Vulkan GPU 模型";' in helper
    assert "escape(progressDownloadText(vkPrepActive))" in prog
    settings = method_body(server, "private String settingsJson()")
    assert "escape(progressDownloadText(vkPrepActive))" in settings
    assert '\\"fast_dit_ready\\":' in settings
    assert 'resp.put("actual_backend", actualBackend);' in gen
    assert 'resp.put("fast_dit", "nnapi_fast_dit".equals(actualBackend));' in gen


def test_vulkan_model_delete_returns_settings_shape_with_deleted_and_models():
    server = read(JAVA / "NodeServer.java")
    delete = method_body(server, "private TinyHttp.Answer deleteModel(TinyHttp.Request incoming)")
    branch = delete[delete.index('if (!vkId.isEmpty())'):delete.index("String name = ModelStore.stripGguf")]
    assert "JSONObject out = vkStore.modelsStatusJson();" not in branch
    assert "out = new JSONObject(settingsJson());" in branch
    assert 'out.put("deleted", ok);' in branch
    assert 'out.put("models", vkStore.modelsStatusJson());' in branch
    assert "return TinyHttp.Answer.json(out.toString());" in branch
    assert "return TinyHttp.Answer.json(settingsJson());" in delete


def test_npu_request_parsing_uses_a_json_object_not_text_scanning():
    server = read(JAVA / "NodeServer.java")
    npu = method_body(server, "private TinyHttp.Answer generateLocked")
    assert 'body = new JSONObject(text);' in npu
    for needle in (
        'field(text, "prompt")',
        'field(text, "backend")',
        'field(text, "engine")',
        'number(text, "steps"',
        'number(text, "width"',
        'number(text, "height"',
        'decimal(text, "lora_strength"',
        'text.contains("\\"lora\\"")',
        'text.contains("\\"benchmark\\"',
        'text.contains("\\"b64_json\\"")',
        'text.contains("\\"include_b64\\"',
    ):
        assert needle not in npu, needle
    assert 'jsonString(body, "prompt", "")' in npu
    assert 'jsonString(body, "model", "")' in npu
    assert 'jsonString(body, "backend", "")' in npu
    assert 'jsonString(body, "engine", "")' in npu
    assert 'jsonInt(body, "steps", store.steps())' in npu
    assert 'jsonInt(body, "width", store.width())' in npu
    assert 'jsonInt(body, "height", store.height())' in npu
    assert 'jsonString(body, "accel", "")' in npu
    assert 'jsonDouble(body, "lora_strength", store.loraStrength(loraName))' in npu
    assert 'body.has("lora")' in npu
    assert 'jsonBoolean(body, "use_loras", true)' in npu
    assert 'jsonBoolean(body, "save_gallery", true)' in npu
    assert 'jsonBoolean(body, "benchmark", false)' in npu
    assert 'body.has("b64_json")' in npu
    assert 'jsonBoolean(body, "include_b64", false)' in npu
    assert 'jsonString(body, "hex_env", "")' in npu
    assert "parseEnv(" in npu
    assert "resolveSeed(body)" in npu


def test_npu_tier_aspect_and_lora_metadata_follow_the_request():
    server = read(JAVA / "NodeServer.java")
    npu = method_body(server, "private TinyHttp.Answer generateLocked")
    assert 'String resolvedAspect = resolveNpuAspect(jsonString(body, "aspect", ""), store.aspect());' in npu
    assert 'String resolvedTier = resolveNpuTier(jsonString(body, "tier", ""), store.tier());' in npu
    assert 'meta.put("aspect", resolvedAspect);' in npu
    assert 'resp.put("aspect", resolvedAspect);' in npu
    assert 'resp.put("tier", resolvedTier);' in npu
    assert "store.saveJob(prompt, resolvedAspect, resolvedTier," in npu
    assert 'String loraName = body.has("lora") ? ModelStore.stripSafetensors(jsonString(body, "lora", "").trim()) : store.lora();' in npu
    assert "if (!requestUseLoras) {" in npu
    assert 'loraName = "";' in npu
    assert "if (requestUseLoras && !loraName.isEmpty()) {" in npu
    assert "List<String> command = buildNpuCommand(prompt, width, height, steps, seed, accel, loraName, loraStrength, availableMb, picture, useQnnVae, requestUseLoras);" in npu
    assert 'List<String> retryCommand = buildNpuCommand(prompt, width, height, steps, seed, accel, "", 1.0, memAvailableMb(), picture, useQnnVae, false);' in npu
    assert 'String usedLora = loraDropped ? "" : joinLoras(npuEnabledLoras(loraName, requestUseLoras));' in npu
    assert "metadataJson(picture, prompt, seed, steps, accel, width, height, resolvedTier," in npu
    tier_helper = method_body(server, "private static String resolveNpuTier(String requested, String fallback)")
    assert 'if ("hd".equals(tier))' in tier_helper
    assert 'return "1024";' in tier_helper
    assert "CompiledStore.normalizeTier(tier)" in tier_helper
    aspect_helper = method_body(server, "private static String resolveNpuAspect(String requested, String fallback)")
    assert "ModelStore.ASPECTS" in aspect_helper
    helper = method_body(server, "private List<String> npuEnabledLoras(String loraName, boolean useLoras)")
    assert "if (!useLoras)" in helper
    assert "store.activeLoras()" in helper
    assert "!enabled.contains(clean)" in helper
    build = method_body(server, "private List<String> buildNpuCommand(")
    assert "List<String> enabledLoras = npuEnabledLoras(loraName, applyLoras);" in build
    assert "boolean applyLoras" in server


def test_progress_seed_is_null_when_unknown():
    server = read(JAVA / "NodeServer.java")
    prog = method_body(server, "private String progress()")
    assert 'progressSeed >= 0 ? String.valueOf(progressSeed) : "null"' in prog
    assert "progressSeed >= 0 ? progressSeed : 0" not in prog
    ctor = method_body(server, "public NodeServer(Context context)")
    assert 'if ("idle".equals(restoredJob.optString("status", "idle")))' in ctor
    assert "restoredSeed = -1L;" in ctor
