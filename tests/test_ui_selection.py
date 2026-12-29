import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "src" / "device" / "index.html"
STORE = ROOT / "src" / "apk" / "node" / "com" / "at2i" / "node" / "ModelStore.java"
SERVER = ROOT / "src" / "apk" / "node" / "com" / "at2i" / "node" / "NodeServer.java"
VK_STORE = ROOT / "src" / "apk" / "node" / "com" / "at2i" / "node" / "vk" / "CompiledStore.java"


def page():
    return PAGE.read_text(encoding="utf-8")


def script():
    text = page()
    return text[text.index("<script>"):text.index("</script>")]


def chip_values(container, attr):
    block = re.search(r'id="%s"(.*?)</div>' % container, page(), re.S).group(1)
    return re.findall(r'%s="([^"]+)"' % attr, block)


def tier_values(engine):
    block = re.search(r'id="tierChips"(.*?)</div>', page(), re.S).group(1)
    buttons = re.findall(r"<button[^>]*>", block)
    return set(
        re.search(r'data-tier="([^"]+)"', b).group(1)
        for b in buttons
        if ('data-engine="%s"' % engine) in b
    )


def java_list(name):
    text = STORE.read_text(encoding="utf-8")
    return re.findall(r'"([^"]+)"', re.search(r"%s = \{(.*?)\}" % name, text, re.S).group(1))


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


def vk_tiers():
    text = VK_STORE.read_text(encoding="utf-8")
    body = method_body(text, "public static String normalizeTier")
    found = set(re.findall(r'if \("([^"]+)"\.equals\(tier\)\)', body))
    assert 'return "512";' in body
    return found | {"512"}


def test_the_generate_request_carries_the_selected_size_and_steps():
    text = script()
    body = re.search(r"const request = \{(.*?)\n  \};", text, re.S).group(1)
    assert "width: dims.w" in body
    assert "height: dims.h" in body
    assert "steps: steps" in body
    assert "tier: currentState.tier" in body
    assert "aspect: currentState.aspect" in body
    assert "accel: currentState.accel" in body
    assert "lora: typeof currentState.lora === 'string'" in body
    assert body.index("prompt: prompt") > body.index("tier: currentState.tier")
    assert "body: JSON.stringify(request)" in text
    assert "width: 512" not in page()
    assert "steps: 4" not in page()


def test_the_page_checks_the_size_of_the_picture_it_got():
    text = script()
    assert "shot.naturalWidth" in text
    assert "shot.naturalHeight" in text
    assert text.count("reportSize(") >= 3
    assert "与所选" in text


def test_an_older_node_answer_cannot_overwrite_a_newer_choice():
    text = script()
    assert "choiceEpoch" in text
    assert "confirmedEpoch" in text
    assert "withoutChoices(data)" in text
    assert "applySettings(await answer.json(), { epoch: epoch })" in text
    assert "applySettings(data, { fromWrite: true, epoch: epoch })" in text


def test_a_settings_write_the_node_does_not_take_is_reported():
    text = script()
    assert 'id="settingsNote"' in page()
    assert "let result = 'unreachable'" in text
    assert "result = 'rejected'" in text
    assert "showSettingsNote(" in text


def test_changing_the_pixel_scale_keeps_the_picture_on_screen():
    text = script()
    choose = re.search(r"function choose\(.*?\n\}", text, re.S).group(0)
    assert "showRatioPreview(false)" in choose
    assert "showRatioPreview(true)" not in choose
    assert "showRatioPreview(true);" in text


def test_the_shape_choices_are_locked_while_a_job_runs():
    text = script()
    assert "function setChoicesLocked(locked)" in text
    assert "setChoicesLocked(true)" in text
    assert "setChoicesLocked(false)" in text
    assert "if (choicesLocked) { return; }" in text
    assert "setChoicesLocked(!!data.running || inFlightGenerate)" in text


def test_album_and_share_work_for_a_picture_served_by_url():
    text = script()
    assert "async function imageBytes()" in text
    assert "await fetchBase64(src)" in text
    assert "await imageBytes()" in text


def test_the_chips_expose_their_pressed_state():
    text = script()
    assert "aria-pressed" in text
    assert "function markPressed()" in text


def test_the_page_has_no_dead_element_references():
    text = page()
    wanted = set(re.findall(r"getElementById\('([^']+)'\)", text))
    have = set(re.findall(r'id="([^"]+)"', text))
    assert wanted <= have, sorted(wanted - have)


def test_every_choice_the_page_offers_is_one_the_node_accepts():
    store = STORE.read_text(encoding="utf-8")
    assert set(chip_values("aspectChips", "data-aspect")) <= set(java_list("ASPECTS"))
    assert set(java_list("ACCELS")) == {"turbo", "hybrid", "guided", "full"}
    assert chip_values("accelChips", "data-accel") == ["turbo", "hybrid", "guided", "full"]
    assert set(chip_values("accelChips", "data-accel")) <= set(java_list("ACCELS"))
    assert set(chip_values("backendChips", "data-backend")) <= set(java_list("BACKENDS"))
    assert set(chip_values("engineChips", "data-engine-mode")) <= {"auto", "htp", "vulkan"}
    assert tier_values("htp") <= set(java_list("TIERS"))
    assert tier_values("vulkan") <= vk_tiers()
    assert len(tier_values("htp")) == len(java_list("TIERS"))
    assert len(tier_values("vulkan")) == len(vk_tiers())
    limits = re.search(r"public void setSteps\(int value\) \{.*?value >= (\d+) && value <= (\d+)", store, re.S)
    assert limits
    low, high = map(int, limits.groups())
    steps = [int(value) for value in chip_values("stepChips", "data-steps")]
    assert steps and all(low <= value <= high for value in steps)
    text = script()
    for mode in ("turbo", "hybrid", "guided", "full"):
        assert ("'" + mode + "':") in text, mode
    assert "async function applyAccelPreset(mode)" in text
    assert "recommendedStepsForAccel(" in text
    assert "postSettings({ accel: mode, steps: recSteps })" in text
    assert "'/loras/toggle'" in text
    server = SERVER.read_text(encoding="utf-8")
    gen = method_body(server, "private TinyHttp.Answer generateVulkan")
    assert '"hybrid".equals(resolvedAccel)' in gen
    assert '"turbo".equals(resolvedAccel) ? 1.0f : 3.0f' in gen
    assert "isFourStepAccelLoraName" in gen
    assert "hasFourStepAccelLora ? 4 : 8" in gen
    assert '"4step"' in store
    assert "'4step'" in text


def test_the_page_and_the_node_agree_on_the_pixel_budget():
    table = re.search(r"const TIER_PIXELS = \{(.*?)\};", page(), re.S).group(1)
    htp = dict(re.findall(r"'(hd|fhd)': (\d+)", table))
    assert htp == {"hd": "1048576", "fhd": "2073600"}
    store = STORE.read_text(encoding="utf-8")
    assert "1048576L" in store
    assert "2073600L" in store

    vk_table_source = re.search(r"const VK_TIER_HW_CAP = \{(.*?)\};", page(), re.S).group(1)
    vk_table = {k: int(v) for k, v in re.findall(r"'([^']+)': (\d+)", vk_table_source)}
    assert vk_table == {"512": 1024, "768": 2304, "1024": 4096, "fhd": 8192, "2k": 12288}
    vk_store = VK_STORE.read_text(encoding="utf-8")
    body = method_body(vk_store, "public int tierHwCap")
    values = [int(v) for v in re.findall(r"return (\d+);", body)]
    pairs = {k: int(v) for k, v in re.findall(r'if \("([^"]+)"\.equals\(t\)\) \{\s*return (\d+);', body)}
    assert vk_table["512"] == values[-1]
    assert {k: v for k, v in vk_table.items() if k != "512"} == pairs
    text = script()
    assert "VK_TIER_HW_CAP[tier]" in text
    assert "Math.round(Math.sqrt(target * rw / rh) / 16) * 16" in text
    assert "while ((w / 16) * (h / 16) > cap)" in text


def test_a_tier_only_settings_patch_reaches_the_vulkan_store():
    server = SERVER.read_text(encoding="utf-8")
    body = method_body(server, "private TinyHttp.Answer updateSettings")
    gate = re.search(r"if \(patch != null && \(patch\.has\(\"quant\"\).*?\)\s*\{", body, re.S).group(0)
    assert 'patch.has("tier")' in gate
    assert 'vkPatch.put("tier"' in body
    assert '"2k".equals(patch.optString("tier"))' in body


def test_progress_reports_the_tier_of_the_effective_engine():
    server = SERVER.read_text(encoding="utf-8")
    helper = method_body(server, "private String effectiveTier()")
    assert "vkStore.currentTier()" in helper
    assert "store.tier()" in helper
    prog = method_body(server, "private String progress()")
    assert "effectiveTier()" in prog
    assert "effectiveTier()" in method_body(server, "private String settingsJson()")
    for fn in ("private TinyHttp.Answer handleHealth()", "private String settingsJson()", "private String progress()"):
        body = method_body(server, fn)
        assert "vkPrepActive" in body, fn
        assert "NodeService.downloading || vkJobActive.get()" not in body, fn
        assert "vkJobActive.get() ? vkDetail" not in body, fn
        assert "vkJobActive.get() ? vkPercent" not in body, fn
    gen = method_body(server, "private TinyHttp.Answer generateVulkan")
    for token in ("startedAt = System.currentTimeMillis()", "activeSteps = job.steps", "activeWidth = job.width", "activeHeight = job.height", "unetDone = 0", "avgStepSec = 0.0", "vkUsingFastDit", "currentRssKb = initRss", "peakRssKb"):
        assert token in gen, token
    run_vk = method_body(server, "private VkPipeline.Result runVkJob")
    assert "parseVkDenoiseStep(dt)" in run_vk
    assert 'else if ("vae".equals(ph) || "done".equals(ph))' in run_vk
    assert "unetDone = job.steps;" in run_vk
    assert '\\"active_component\\"' in prog
    assert "activeComponentFor(" in prog
    comp = method_body(server, "private String activeComponentFor")
    for label in ("CPU · 词元化", "CPU · 编译加速缓存", "Vulkan GPU · 文本编码", "Hexagon NPU · 文本编码", "NNAPI NPU · Fast DiT", "Vulkan GPU · DiT", "Hexagon NPU · DiT", "Vulkan GPU · VAE 解码", "QNN NPU · VAE 解码"):
        assert label in comp, label
    text = script()
    assert "data.downloading === true && !data.running && !inFlightGenerate" in text
    assert "currentState.downloading === true && !currentState.running && !inFlightGenerate" in text
    assert "liveProgress.startedAt" in text
    assert "data.vk_percent" in text
    assert "data.active_component" in text
    assert "\\u6b63\\u5728\\u6e32\\u67d3\\uff08" in text
    for phase in ("starting", "repack", "lora_merge", "tokenize", "text_encoder", "dit_load", "denoise", "vae", "done"):
        assert ("'" + phase + "':") in text, phase


def test_an_unknown_tier_is_rejected_instead_of_becoming_512():
    server = SERVER.read_text(encoding="utf-8")
    update = method_body(server, "private TinyHttp.Answer updateSettings")
    assert 'isKnownTier(patch.optString("tier"))' in update
    assert 'isKnownTier(patch.optString("vk_tier"))' in update
    assert "未知的像素档位" in update
    generate = method_body(server, "private TinyHttp.Answer generateVulkan")
    assert "isKnownTier(reqTier)" in generate
    assert "未知的像素档位" in generate


def test_the_tier_chips_are_scoped_by_the_effective_engine():
    text = script()
    assert "const engine = btn.getAttribute('data-engine');" in text
    assert "containerId === 'tierChips' && engine && engine !== eng" in text
    assert "const tierValue = (effEng === 'vulkan' && data.vk && data.vk.tier) ? data.vk.tier : data.tier;" in text
