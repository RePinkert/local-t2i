import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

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


def contains(text, wanted):
    if wanted in text:
        return True
    return "".join("\\u%04x" % ord(ch) if ord(ch) > 127 else ch for ch in wanted) in text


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


COMPOSER_OPEN = '<div class="card composer">'
STAGE_CARD_OPEN = '<div class="card stage-card">'
GEAR_DRAWER_OPEN = '<details class="card drawer" id="settingsPanel">'
ADVANCED_DRAWER_OPEN = '<details class="card drawer" id="advancedGroup">'


def composer_block():
    text = page()
    return text[text.index(COMPOSER_OPEN):text.index(GEAR_DRAWER_OPEN)]


def stage_card_block():
    text = page()
    return text[text.index(STAGE_CARD_OPEN):text.index(COMPOSER_OPEN)]


def gear_drawer_block():
    text = page()
    return text[text.index(GEAR_DRAWER_OPEN):text.index(ADVANCED_DRAWER_OPEN)]


def advanced_drawer_block():
    text = page()
    return text[text.index(ADVANCED_DRAWER_OPEN):text.index('<section class="gallery-pane"')]


def css_rule(text, selector):
    match = re.search(re.escape(selector) + r"\s*\{([^}]*)\}", text)
    assert match, selector
    return match.group(1)


def css_rules(text, selector):
    return re.findall(re.escape(selector) + r"\s*\{([^}]*)\}", text)


def small_screen_css():
    text = page()
    marker = "@media (max-width: 759px)"
    blocks = []
    start = 0
    while True:
        idx = text.find(marker, start)
        if idx < 0:
            break
        brace = text.index("{", idx)
        depth = 0
        for i in range(brace, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    blocks.append(text[brace + 1:i])
                    start = i
                    break
    assert blocks
    return "\n".join(blocks)


def media_blocks(marker):
    text = page()
    blocks = []
    start = 0
    while True:
        idx = text.find(marker, start)
        if idx < 0:
            break
        brace = text.index("{", idx)
        depth = 0
        for i in range(brace, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    blocks.append(text[brace + 1:i])
                    start = i
                    break
        else:
            raise AssertionError("unterminated " + marker)
    assert blocks, marker
    return "\n".join(blocks)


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
    assert "accel: stagedPreset ? 'staged' : (currentState.accel || 'full')" in body
    assert "base_steps: stagedPreset ? stagedPreset.baseSteps : undefined" in body
    assert "tail_steps: stagedPreset ? stagedPreset.tailSteps : undefined" in body
    assert "base_cfg: stagedPreset ? stagedPreset.baseCfg : undefined" in body
    assert "tail_cfg: stagedPreset ? stagedPreset.tailCfg : undefined" in body
    assert "cfg: stagedPreset ? stagedPreset.stagedCfg : (plainPreset ? plainPreset.cfg : undefined)" in body
    assert "use_loras: stagedPreset ? stagedPreset.stagedUseLoras : (plainPreset ? plainPreset.useLoras : undefined)" in body
    assert "const stagedPreset = stagedPresetForState(currentState, steps);" in text
    assert "const plainPreset = stagedPreset ? null : presetRequestForState(currentState, steps);" in text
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
        assert ("id: '" + mode + "'") in text, mode
    assert "async function applyQualityPreset(id)" in text
    assert "function passCountFor(" in text
    assert "postSettings({ accel: plan.accel, steps: plan.steps })" in text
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
    for label in ("CPU · 词元化", "正在准备加速缓存", "Vulkan GPU · 文本编码", "Hexagon NPU · 文本编码", "NPU Fast DiT · 去噪", "Vulkan GPU · DiT", "Hexagon NPU · DiT", "Vulkan GPU · VAE 解码", "QNN NPU · VAE 解码"):
        assert label in comp, label
    assert "NNAPI NPU" not in comp
    assert "Vulkan GPU · Fast DiT" not in comp
    assert "编译加速缓存" not in comp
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


def pure_gear_block():
    text = script()
    match = re.search(r"(const STEP_CHOICES = .*?)\nconst TIER_PIXELS = \{", text, re.S)
    assert match
    block = match.group(1)
    assert "currentState" not in block
    assert "document." not in block
    return block


def run_gear_js(tmp_path, body):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is required to evaluate the gear logic")
    harness = tmp_path / "gear_probe.js"
    harness.write_text(pure_gear_block() + "\n" + body, encoding="utf-8")
    proc = subprocess.run([node, str(harness)], capture_output=True, text=True, encoding="utf-8")
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip())


def function_source(text, name):
    start = text.index(name)
    brace = text.index("{", start)
    return text[start:brace + 1] + method_body(text, name) + "}"


def run_js(tmp_path, source, body):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is required to evaluate the page logic")
    harness = tmp_path / "page_probe.js"
    harness.write_text(source + "\n" + body, encoding="utf-8")
    proc = subprocess.run([node, str(harness)], capture_output=True, text=True, encoding="utf-8")
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip())


def test_the_quality_gears_are_one_preset_table_in_the_composer():
    text = page()
    composer = composer_block()
    stage_card = stage_card_block()
    gear_drawer = gear_drawer_block()
    advanced = advanced_drawer_block()
    order = ['id="prompt"', 'id="gearChips"', 'id="stepChips"', 'id="accelChips"', 'id="tierChips"', 'id="countControl"', 'id="drawCountRange"', 'id="drawCountInput"', 'id="accelHint"', 'id="specHint"', 'id="go"']
    positions = [composer.index(token) for token in order]
    assert positions == sorted(positions)
    drawer_order = ['id="checkpointGroup"', 'id="loraGroup"', 'id="seedGroup"']
    drawer_positions = [gear_drawer.index(token) for token in drawer_order]
    assert drawer_positions == sorted(drawer_positions)
    for token in ('id="gearChips"', 'id="accelChips"', 'id="customGearGroup"', 'id="stepChips"', 'id="tierChips"', 'id="countControl"', 'id="accelHint"'):
        assert token in composer, token
    for token in ('id="gearChips"', 'id="accelChips"', 'id="customGearGroup"', 'id="stepChips"', 'id="aspectChips"'):
        assert token not in gear_drawer, token
    for token in ('id="checkpointGroup"', 'id="loraGroup"', 'id="seedGroup"'):
        assert token not in composer, token
    assert 'id="aspectChips"' in stage_card
    assert 'id="aspectChips"' not in composer
    assert 'id="engineChips"' in advanced
    assert 'id="backendChips"' in advanced
    assert text.count('id="accelChips"') == 1
    assert text.count('id="stepChips"') == 1
    assert text.count('id="gearChips"') == 1
    s = script()
    table = re.search(r"const QUALITY_PRESETS = \[(.*?)\n\];", s, re.S)
    assert table
    block = table.group(1)
    for mode in ("turbo", "hybrid", "guided", "full"):
        assert ("id: '" + mode + "'") in block
    for field in ("name:", "shortName:", "accel:", "steps:", "fourStepLora:", "desc:", "passNote:", "note:", "refFhd:"):
        assert block.count(field) >= 4, field
    assert "const CUSTOM_GEAR = {" in s
    assert "desc: '手动选择引导方式与采样步数'" in s
    assert "const STEP_CHOICES = [4, 8, 12, 16, 25];" in s


def test_the_gear_buttons_are_rendered_from_the_table_and_locked_during_runs():
    s = script()
    assert "function buildGearChips()" in s
    assert "for (let i = 0; i < QUALITY_PRESETS.length; i++) { addGear(QUALITY_PRESETS[i]); }" in s
    assert "addGear(CUSTOM_GEAR);" in s
    assert "btn.setAttribute('data-gear', gear.id);" in s
    assert "function renderGear()" in s
    assert "renderGear();" in s
    assert s.rfind("renderGear();") < s.rfind("showRatioPreview(true);")
    groups = re.search(r"const groups = \[(.*?)\];", s, re.S).group(1)
    for container in ("gearChips", "accelChips", "stepChips"):
        assert ("'" + container + "'") in groups


def test_custom_mode_starts_from_current_state_and_shows_manual_controls():
    s = script()
    assert "if (customGearGroup) { customGearGroup.hidden = active !== 'custom' || !settingsSeen; }" in s
    assert "let settingsSeen = false;" in s
    assert "settingsSeen = true;" in s
    assert "if (accelHint && settingsSeen) {" in s
    assert "function chooseCustomGear()" in s
    assert "customGearLocked = true;" in s
    assert "if (gearSignature(currentState) !== before) { customGearLocked = false; }" in s
    assert "if (gearSignature(currentState) !== beforeGear) { customGearLocked = false; }" in s
    assert "function resolveGearId(inferred, customLocked)" in s
    assert "choose('accel', btn.getAttribute('data-accel'), 'accelChips', 'data-accel');" in s
    assert "document.getElementById('gearChips').addEventListener('click'" in s
    assert "document.getElementById('stepChips').addEventListener('click'" in s
    assert "setActive('gearChips', 'data-gear', active);" in s
    assert "setActive('accelChips', 'data-accel', currentState.accel || 'full');" in s
    assert "setActive('stepChips', 'data-steps', steps);" in s
    assert "async function toggleLoraEnabled(name, enabled)" in s
    assert "activeNamesFrom(data).indexOf(name) >= 0" in s
    composer = composer_block()
    assert 'id="accelChips"' in composer
    assert 'id="customGearGroup"' in composer
    assert 'id="gearChips"' in composer
    custom_inner = re.search(r'<div class="group" id="customGearGroup" hidden>(.*?)</div>', page(), re.S).group(1)
    assert 'id="customGearNote"' in custom_inner
    for token in ('id="accelChips"', 'id="stepChips"', 'id="loraChips"'):
        assert token not in custom_inner, token
    assert contains(custom_inner, "自定义")
    assert contains(custom_inner, "自定义模式：可手调步数、引导方式与 LoRA；参数与某档一致时会自动选中该档。")
    apply = method_body(s, "function applySettings(data, meta)")
    assert "renderLoras(data);" in apply
    assert "renderGear();" in apply


def test_the_gear_summary_is_generated_from_state_without_static_linkage_text():
    s = script()
    for banned in ("ACCEL_HINTS", "recommendedStepsForAccel", "applyAccelPreset", "已联动", "自动联动加速 LoRA 与 4"):
        assert banned not in page(), banned
    assert "function gearSummaryFor(state, activeId, engine)" in s
    assert "function inferGearId(state)" in s
    assert "function accelLoraStatusText(state)" in s
    assert "FHD 实测参考" in s
    spec = re.search(r"specHint\.textContent = [^\n]+;", s).group(0)
    assert "pass" in spec
    assert "eta_seconds" not in spec
    assert "etaTag" not in s
    assert "未检测到 4 步加速 LoRA" in s
    assert "建议关闭或切换" in s
    assert "totalPasses" in s
    small = small_screen_css()
    hint_css = css_rule(small, "#accelHint")
    assert "-webkit-line-clamp: 2" in hint_css
    assert "white-space: normal" in hint_css
    assert "line-height: var(--leading-tight)" in hint_css
    assert "overflow: hidden" in hint_css
    assert "white-space: nowrap" not in hint_css and "text-overflow: ellipsis" not in hint_css


def test_pass_counts_follow_the_pipeline_rules(tmp_path):
    result = run_gear_js(tmp_path, """
const out = {};
function probe(engine) {
  return {
    turbo4: passCountFor('turbo', 4, { engine: engine, loraOverlay: true, fastDit: true }),
    turbo8_plain: passCountFor('turbo', 8, { engine: engine, loraOverlay: false, fastDit: true }),
    turbo8_overlay: passCountFor('turbo', 8, { engine: engine, loraOverlay: true, fastDit: true }),
    turbo8_no_fast: passCountFor('turbo', 8, { engine: engine, loraOverlay: true, fastDit: false }),
    hybrid4: passCountFor('hybrid', 4, { engine: engine, loraOverlay: true }),
    hybrid8: passCountFor('hybrid', 8, { engine: engine, loraOverlay: true }),
    hybrid12: passCountFor('hybrid', 12, { engine: engine, loraOverlay: true }),
    guided12: passCountFor('guided', 12, { engine: engine }),
    guided4: passCountFor('guided', 4, { engine: engine }),
    guided16: passCountFor('guided', 16, { engine: engine }),
    full25: passCountFor('full', 25, { engine: engine }),
    full12: passCountFor('full', 12, { engine: engine }),
    guided_cfg1: passCountFor('guided', 12, { engine: engine, cfg: 1.0 }),
    full_cfg1: passCountFor('full', 25, { engine: engine, cfg: 1.0 }),
        presets: QUALITY_PRESETS.map(function (p) { return presetPassCountFor(p, engine); })
  };
}
out.vk = probe('vulkan');
out.npu = probe('htp');
out.ids = QUALITY_PRESETS.map(function (p) { return p.id; });
out.names = QUALITY_PRESETS.map(function (p) { return p.name; });
console.log(JSON.stringify(out));
""")
    vk = result["vk"]
    assert vk["turbo4"] == 4
    assert vk["turbo8_plain"] == 8
    assert vk["turbo8_overlay"] == 5
    assert vk["turbo8_no_fast"] == 8
    assert vk["hybrid4"] == 6
    assert vk["hybrid8"] == 11
    assert vk["hybrid12"] == 16
    assert vk["guided12"] == 20
    assert vk["guided4"] == 7
    assert vk["guided16"] == 26
    assert vk["full25"] == 50
    assert vk["full12"] == 24
    assert vk["guided_cfg1"] == 12
    assert vk["full_cfg1"] == 25
    assert vk["presets"] == [4, 12, 16, 50]
    npu = result["npu"]
    assert npu["turbo4"] == 4
    assert npu["turbo8_plain"] == 8
    assert npu["turbo8_overlay"] == 8
    assert npu["turbo8_no_fast"] == 8
    assert npu["hybrid4"] == 8
    assert npu["hybrid8"] == 12
    assert npu["hybrid12"] == 17
    assert npu["guided12"] == 17
    assert npu["guided4"] == 8
    assert npu["guided16"] == 23
    assert npu["full25"] == 50
    assert npu["full12"] == 24
    assert npu["guided_cfg1"] == 17
    assert npu["full_cfg1"] == 50
    assert npu["presets"] == [4, 12, 17, 50]
    assert result["ids"] == ["turbo", "hybrid", "guided", "full"]
    assert result["names"] == ["极速", "均衡（4+4）", "高画质（4+8）", "无偏"]


def test_gear_state_inference_matches_presets_or_falls_back_to_custom(tmp_path):
    result = run_gear_js(tmp_path, """
const four = { name: 'moss_image_sft_4step_v2.0_rank1', ok: true };
const legacy = { name: 'moss_image_sft_8step_v1.0_rank1', ok: true };
const style = { name: 'watercolor_style', ok: true };
function st(accel, steps, active, loras) {
  return { accel: accel, steps: steps, active_loras: active.map(function (n) { return { name: n }; }), loras: loras || [] };
}
const out = {
  turbo: inferGearId(st('turbo', 4, ['moss_image_sft_4step_v2.0_rank1'], [four])),
  turbo_style: inferGearId(st('turbo', 4, ['moss_image_sft_4step_v2.0_rank1', 'watercolor_style'], [four, style])),
      hybrid: inferGearId(st('hybrid', 8, ['moss_image_sft_4step_v2.0_rank1'], [four])),
      guided: inferGearId(st('guided', 12, ['moss_image_sft_4step_v2.0_rank1'], [four])),
  full: inferGearId(st('full', 25, [], [four])),
  old_persist: inferGearId(st('turbo', 8, ['moss_image_sft_4step_v2.0_rank1'], [four])),
  lora_off: inferGearId(st('turbo', 4, [], [four])),
  fallback_only_legacy: inferGearId(st('turbo', 8, [], [legacy])),
  fallback_no_lora: inferGearId(st('turbo', 8, [], [])),
  legacy_active: inferGearId(st('turbo', 4, ['moss_image_sft_8step_v1.0_rank1'], [four, legacy])),
      style_lora_is_not_an_accel_lora: inferGearId(st('guided', 12, ['watercolor_style', 'my_turbo_style'], [four, style])),
      guided_with_lora: inferGearId(st('guided', 12, ['moss_image_sft_4step_v2.0_rank1'], [four])),
      custom_mismatch: inferGearId(st('hybrid', 12, ['moss_image_sft_4step_v2.0_rank1'], [four])),
  locked: resolveGearId('turbo', true),
  unlocked: resolveGearId('turbo', false),
  custom_wins: resolveGearId('custom', true),
  sig_style_same: gearSignature(st('turbo', 4, ['moss_image_sft_4step_v2.0_rank1'], [four])) === gearSignature(st('turbo', 4, ['moss_image_sft_4step_v2.0_rank1', 'watercolor_style'], [four, style])),
  sig_step_diff: gearSignature(st('turbo', 4, [], [])) !== gearSignature(st('turbo', 8, [], []))
};
console.log(JSON.stringify(out));
""")
    assert result == {
        "turbo": "turbo",
        "turbo_style": "turbo",
        "hybrid": "hybrid",
        "guided": "guided",
        "full": "full",
        "old_persist": "custom",
        "lora_off": "custom",
        "fallback_only_legacy": "turbo",
        "fallback_no_lora": "turbo",
        "legacy_active": "custom",
        "style_lora_is_not_an_accel_lora": "custom",
        "guided_with_lora": "guided",
        "custom_mismatch": "custom",
        "locked": "custom",
        "unlocked": "turbo",
        "custom_wins": "custom",
        "sig_style_same": True,
        "sig_step_diff": True,
    }


def test_a_preset_never_auto_enables_the_old_eight_step_lora(tmp_path):
    s = script()
    assert "moss_accel_default" not in s
    assert "function planPresetApplication(state, id)" in s
    assert "function pickFourStepLora(state)" in s
    result = run_gear_js(tmp_path, """
const four = { name: 'moss_image_sft_4step_v2.0_rank1', ok: true };
const legacy = { name: 'moss_image_sft_8step_v1.0_rank1', ok: true };
const style = { name: 'watercolor_style', ok: true };
function st(accel, steps, active, loras) {
  return { accel: accel, steps: steps, active_loras: active.map(function (n) { return { name: n }; }), loras: loras || [] };
}
function p(state, id) {
  const r = planPresetApplication(state, id);
  return { accel: r.accel, steps: r.steps, four: r.fourStepLora, fallback: r.fallback, on: r.togglesOn, off: r.togglesOff };
}
const out = {
  only_legacy: p(st('full', 25, [], [legacy]), 'turbo'),
  active_legacy_no_four: p(st('full', 25, ['moss_image_sft_8step_v1.0_rank1'], [legacy]), 'hybrid'),
  active_legacy_with_four: p(st('full', 25, ['moss_image_sft_8step_v1.0_rank1'], [legacy, four]), 'turbo'),
  four_inactive: p(st('full', 25, [], [four, style]), 'hybrid'),
  four_active: p(st('turbo', 4, ['moss_image_sft_4step_v2.0_rank1'], [four]), 'turbo'),
  guided: p(st('turbo', 4, ['moss_image_sft_4step_v2.0_rank1', 'moss_image_sft_8step_v1.0_rank1', 'watercolor_style'], [four, legacy, style]), 'guided'),
  full: p(st('turbo', 4, ['moss_image_sft_4step_v2.0_rank1'], [four]), 'full'),
  style_only: p(st('full', 25, ['watercolor_style'], [four, style]), 'guided'),
  style_named_turbo: p(st('full', 25, ['my_turbo_style'], [four, style]), 'guided')
};
console.log(JSON.stringify(out));
""")
    assert result["only_legacy"] == {"accel": "turbo", "steps": 8, "four": "", "fallback": True, "on": [], "off": []}
    assert result["active_legacy_no_four"] == {"accel": "hybrid", "steps": 8, "four": "", "fallback": True, "on": [], "off": ["moss_image_sft_8step_v1.0_rank1"]}
    assert result["active_legacy_with_four"] == {"accel": "turbo", "steps": 4, "four": "moss_image_sft_4step_v2.0_rank1", "fallback": False, "on": ["moss_image_sft_4step_v2.0_rank1"], "off": ["moss_image_sft_8step_v1.0_rank1"]}
    assert result["four_inactive"] == {"accel": "hybrid", "steps": 8, "four": "moss_image_sft_4step_v2.0_rank1", "fallback": False, "on": ["moss_image_sft_4step_v2.0_rank1"], "off": []}
    assert result["four_active"] == {"accel": "turbo", "steps": 4, "four": "moss_image_sft_4step_v2.0_rank1", "fallback": False, "on": [], "off": []}
    assert result["guided"] == {"accel": "guided", "steps": 12, "four": "moss_image_sft_4step_v2.0_rank1", "fallback": False, "on": [], "off": ["moss_image_sft_8step_v1.0_rank1"]}
    assert result["full"] == {"accel": "full", "steps": 25, "four": "", "fallback": False, "on": [], "off": ["moss_image_sft_4step_v2.0_rank1"]}
    assert result["style_only"] == {"accel": "guided", "steps": 12, "four": "moss_image_sft_4step_v2.0_rank1", "fallback": False, "on": ["moss_image_sft_4step_v2.0_rank1"], "off": []}
    assert result["style_named_turbo"] == {"accel": "guided", "steps": 12, "four": "moss_image_sft_4step_v2.0_rank1", "fallback": False, "on": ["moss_image_sft_4step_v2.0_rank1"], "off": []}
    for item in result.values():
        assert "moss_image_sft_8step_v1.0_rank1" not in item["on"]


def test_the_gear_summary_is_dynamic_honest_and_warns_about_legacy_lora(tmp_path):
    result = run_gear_js(tmp_path, """
const four = { name: 'moss_image_sft_4step_v2.0_rank1', ok: true };
const legacy = { name: 'moss_image_sft_8step_v1.0_rank1', ok: true };
function st(accel, steps, active, loras) {
  return { accel: accel, steps: steps, active_loras: active.map(function (n) { return { name: n }; }), loras: loras || [] };
}
function probe(engine) {
  return {
    turbo: gearSummaryFor(st('turbo', 4, ['moss_image_sft_4step_v2.0_rank1'], [four]), 'turbo', engine),
    hybrid: gearSummaryFor(st('hybrid', 8, ['moss_image_sft_4step_v2.0_rank1'], [four]), 'hybrid', engine),
    guided: gearSummaryFor(st('guided', 12, ['moss_image_sft_4step_v2.0_rank1'], [four]), 'guided', engine),
    full: gearSummaryFor(st('full', 25, [], [four]), 'full', engine),
    fallback: gearSummaryFor(st('turbo', 8, [], [legacy]), 'turbo', engine),
    legacy_active: gearSummaryFor(st('turbo', 8, ['moss_image_sft_8step_v1.0_rank1'], [legacy, four]), 'custom', engine),
    custom: gearSummaryFor(st('hybrid', 8, ['moss_image_sft_4step_v2.0_rank1'], [four]), 'custom', engine)
  };
}
const out = {
  vk: probe('vulkan'),
  npu: probe('htp'),
  ref11: fhdReferenceForPasses(11),
  qaCustomFull: gearSummaryFor(st('full', 25, ['moss_image_sft_4step_v2.0_rank1'], [four]), 'custom', 'vulkan'),
  guideFullVk: guideLabelFor('full', 25, 'vulkan'),
  guideHybridVk: guideLabelFor('hybrid', 8, 'vulkan')
};
console.log(JSON.stringify(out));
""")
    assert result["ref11"] == "约 15.1–19.3 分钟（按 pass 折算）"
    vk = result["vk"]
    npu = result["npu"]
    turbo = vk["turbo"]
    for token in ("当前：极速", "4 步", "约 4 pass", "单路 CFG 1.0", "加速 LoRA 已启用（4 步）", "FHD 实测参考 约 5.5–7 分钟", "640 约 50–85 秒（实测 80.6 秒）"):
        assert token in turbo, token
    assert "已联动" not in turbo
    assert "旧 8 步" not in turbo
    hybrid = vk["hybrid"]
    for token in ("当前：均衡（4+4）", "8 步", "约 12 pass", "staged base 4/tail 4 · CFG 2.5/1.0", "加速 LoRA 已启用（4 步）", "FHD 实测参考 约 20.1 分钟（实测 1204.1 秒）", "640 约 3.6 分钟（实测 215.9 秒）"):
        assert token in hybrid, token
    guided = vk["guided"]
    for token in ("当前：高画质（4+8）", "12 步", "约 16 pass", "staged base 4/tail 8 · CFG 2.5/1.0", "加速 LoRA 已启用（4 步）", "FHD 实测参考 约 26.4 分钟（实测 1583.5 秒）", "640 约 4.6 分钟（实测 275.0 秒）"):
        assert token in guided, token
    full = vk["full"]
    for token in ("当前：无偏", "25 步", "约 50 pass", "无 LoRA 权重影响 · base 25 步 CFG 2.5", "加速 LoRA 未启用", "FHD 实测参考 预计约 70–75 分钟（未实测）", "640 约 14.0 分钟（实测 838.6 秒）"):
        assert token in full, token
    assert "无加速 LoRA" not in full and "staged" not in full
    assert full.count("base 25") == 1
    assert full.index("无 LoRA 权重影响") < full.index("FHD 实测参考")
    assert hybrid.index("staged base ") < hybrid.index("FHD 实测参考")
    assert guided.index("staged base ") < guided.index("FHD 实测参考")
    assert "前 4 步 base CFG2.5、后 4 步 LoRA CFG1" not in hybrid
    assert "staged base" not in turbo
    qa = result["qaCustomFull"]
    for token in ("当前：自定义", "25 步", "约 50 pass", "全程双路 CFG 3.0", "加速 LoRA 已启用（4 步）"):
        assert token in qa, token
    for banned in ("无加速 LoRA 权重影响", "无 LoRA 权重影响", "staged base", "无加速"):
        assert banned not in qa, (banned, qa)
    assert result["guideFullVk"] == "全程双路 CFG 3.0"
    assert "LoRA CFG1" not in result["guideHybridVk"] and "无加速 LoRA" not in result["guideHybridVk"]
    fallback = vk["fallback"]
    for token in ("当前：极速", "8 步", "约 8 pass", "加速 LoRA 未安装（仅有旧 8 步，不会自动启用）", "FHD 实测参考 约 11–14 分钟（按 pass 折算）", "未检测到 4 步加速 LoRA", "已按 8 步回退", "不会自动启用旧 8 步 LoRA"):
        assert token in fallback, token
    legacy = vk["legacy_active"]
    for token in ("当前：自定义", "8 步", "约 5 pass", "加速 LoRA 已启用（旧 8 步，建议关闭或切换）", "FHD 实测参考 约 6.9–8.8 分钟（按 pass 折算）"):
        assert token in legacy, token
    custom = vk["custom"]
    for token in ("当前：自定义", "8 步", "约 12 pass", "前 3 步双路 CFG、后 5 步单路", "加速 LoRA 已启用（4 步）", "约 20.1 分钟（实测 1204.1 秒）"):
        assert token in custom, token
    assert "staged" not in custom and "LoRA CFG1" not in custom
    for token in ("当前：极速", "4 步", "约 4 pass", "单路 CFG 1.0", "加速 LoRA 已启用（4 步）", "FHD 实测参考 约 5.5–7 分钟（按 pass 折算）"):
        assert token in npu["turbo"], token
    assert "640 约 50–85 秒" not in npu["turbo"]
    for token in ("当前：均衡（4+4）", "8 步", "约 12 pass", "前 4 步双路 CFG、后 4 步单路", "加速 LoRA 已启用（4 步）", "FHD 实测参考 约 16.5–21 分钟（按 pass 折算）"):
        assert token in npu["hybrid"], token
    for token in ("当前：高画质（4+8）", "12 步", "约 17 pass", "前 5 步双路 CFG、后 7 步单路", "加速 LoRA 已启用（4 步）", "FHD 实测参考 约 23.4–29.8 分钟（按 pass 折算）"):
        assert token in npu["guided"], token
    for token in ("当前：无偏", "25 步", "约 50 pass", "全程双路 CFG 3.0", "加速 LoRA 未启用", "FHD 实测参考 约 68.8–87.5 分钟（按 pass 折算）"):
        assert token in npu["full"], token
    for token in ("当前：极速", "8 步", "约 8 pass", "未检测到 4 步加速 LoRA", "已按 8 步回退"):
        assert token in npu["fallback"], token


def test_the_composer_keeps_the_basic_controls_in_one_fixed_order():
    composer = composer_block()
    order = ['id="prompt"', 'id="gearChips"', 'id="stepChips"', 'id="accelChips"', 'id="tierChips"', 'id="drawCountRange"', 'id="drawCountInput"', 'id="accelHint"', 'id="specHint"', 'id="notice"', 'id="go"', 'id="again"', 'id="settingsNote"']
    positions = [composer.index(token) for token in order]
    assert positions == sorted(positions)
    assert 'id="aspectChips"' not in composer
    assert 'id="aspectChips"' in stage_card_block()
    actions_inner = composer[composer.index('<div class="actions">'):composer.index('</div>', composer.index('<div class="actions">'))]
    for token in ('id="notice"', 'id="specHint"', 'id="accelHint"'):
        assert token not in actions_inner, token
    assert composer.index('<div class="actions">') < composer.index('id="settingsNote"')


def test_the_step_chips_sit_outside_the_custom_gear_group():
    text = page()
    assert re.search(r'<div class="group" id="customGearGroup" hidden>', text)
    custom = text[text.index('id="customGearGroup"'):text.index('id="customGearNote"')]
    assert 'id="accelChips"' not in custom
    assert 'id="stepChips"' not in custom
    assert 'id="stepChips"' in composer_block()
    assert 'id="accelChips"' in composer_block()
    assert 'id="stepChips"' not in gear_drawer_block()
    assert 'id="accelChips"' not in gear_drawer_block()


def test_the_advanced_drawers_are_collapsed_details_after_the_composer():
    text = page()
    assert text.index(COMPOSER_OPEN) < text.index(GEAR_DRAWER_OPEN) < text.index(ADVANCED_DRAWER_OPEN)
    for opening in (GEAR_DRAWER_OPEN, ADVANCED_DRAWER_OPEN):
        tag = re.search(r'<details[^>]*id="%s"[^>]*>' % re.search(r'id="([^"]+)"', opening).group(1), text).group(0)
        assert "open" not in tag, tag
        assert tag == opening, tag
    start = text.index(ADVANCED_DRAWER_OPEN)
    end = text.index("</details>", start) + len("</details>")
    tail = text[end:text.index("</section>", end)]
    assert tail.strip() == "</div>", tail
    assert "创作进阶" in gear_drawer_block()
    assert "更多连接与设备" in advanced_drawer_block()
    assert 'id="backendChips"' in advanced_drawer_block()
    assert re.search(r'<div class="group" hidden>\s*<div class="chips" id="backendChips">', advanced_drawer_block())


def test_the_action_bar_is_fixed_to_the_bottom_of_a_small_screen():
    css = small_screen_css()
    actions = css_rule(css, ".composer .actions")
    assert "position: fixed" in actions
    assert "bottom: 0" in actions
    assert "left: 0" in actions
    assert "right: 0" in actions
    assert "flex-wrap: nowrap" in actions
    assert "flex-wrap: wrap" not in actions
    assert "padding: var(--space-1) var(--space-3);" in actions
    assert "gap: var(--space-2);" in actions
    assert "min-height: var(--space-7)" in css_rule(css, ".composer .actions button")
    viewport = css_rule(css, ".viewport")
    assert re.search(r"padding-bottom:\s*var\(--space-\d+\);", viewport)
    value = re.search(r"padding-bottom:\s*var\(--space-(\d+)\);", viewport).group(1)
    declared = dict((name, int(px)) for name, px in re.findall(r"--space-(\d+): (\d+)px;", page()))
    assert value == "8"
    assert 56 <= declared[value] <= 64


def test_the_stage_card_follows_the_composer_on_a_small_screen():
    text = page()
    assert text.index('<div class="stage-col">') < text.index('<div class="controls-col">')
    css = small_screen_css()
    for selector, order in ((".stage-col", 1), (".card.composer", 2), ("#settingsPanel", 3), ("#advancedGroup", 4)):
        bodies = css_rules(css, selector)
        assert any(re.search(r"order:\s*%d;" % order, body) for body in bodies), selector
    assert any("display: contents" in body for body in css_rules(css, ".controls-col"))
    desktop = media_blocks("@media (min-width: 760px)")
    assert any("display: grid" in body for body in css_rules(desktop, ".studio"))
    assert any("grid-template-columns" in body for body in css_rules(desktop, ".studio"))
    assert any("overflow: hidden" in body for body in css_rules(desktop, ".viewport"))
    assert any("overflow-y: auto" in body for body in css_rules(desktop, ".controls-col"))


def test_the_small_screen_tap_targets_are_at_least_forty_four_pixels():
    css = small_screen_css()
    assert any("min-height: var(--space-7)" in body for body in css_rules(css, ".chip"))
    summary = css_rule(page(), "details.card > summary")
    assert "min-height: var(--space-7)" in summary
    declared = dict((name, int(px)) for name, px in re.findall(r"--space-(\d+): (\d+)px;", page()))
    assert declared["7"] >= 44


def test_a_run_scrolls_the_stage_card_into_view_on_a_small_screen():
    s = script()
    assert "function revealStageCard()" in s
    assert "stageCard.scrollIntoView" in s
    assert "matchMedia('(max-width: 759px)')" in s
    assert "revealStageCard();" in s
    assert "revealStageCard();" in method_body(s, "async function run()")


def test_a_running_job_also_locks_the_lora_checkpoint_and_import_controls():
    s = script()
    groups = re.search(r"const groups = \[(.*?)\];", s, re.S).group(1)
    for container in ("loraChips", "checkpointChips"):
        assert ("'" + container + "'") in groups
    assert "const LOCKED_BUTTONS" in s
    for button in ("importLoraBtn", "importModelBtn", "scanFolderBtn"):
        assert ("'" + button + "'") in s
    assert s.count("setChoicesLocked(choicesLocked);") >= 2


def unescape(text):
    return text.encode("utf-8").decode("unicode_escape")


def test_the_hidden_global_lora_strength_row_is_gone():
    text = page()
    for dead in ("loraStrengthRow", "loraStrength", "loraStrengthVal", "editLoraTriggerBtn", "disableLoraBtn", "deleteLoraBtn"):
        assert dead not in text, dead
    assert "postSettings({ lora_strength" not in script()
    assert "'/loras/toggle'" in script()
    assert "'/loras/delete'" in script()


def test_the_small_screen_stylesheet_block_exists_once():
    text = page()
    assert text.count("@media (max-width: 759px)") == 1
    css = small_screen_css()
    for selector in (".studio", ".stage-card", ".composer .actions"):
        assert css_rules(css, selector), selector


def test_every_post_request_carries_the_session_token():
    s = script()
    posts = [m.start() for m in re.finditer(r"method: 'POST'", s)]
    assert len(posts) >= 12
    for at in posts:
        window = s[at:at + 240]
        assert "authHeaders(" in window, s[max(0, at - 160):at + 80]
    assert s.count("fetch('/dismiss-job', { method: 'POST', headers: authHeaders(false) })") == 2
    assert "fetch('/health')" in s


def test_deleting_a_model_sends_the_id_the_engine_expects():
    s = script()
    block = method_body(s, "if (deleteModelBtn) {")
    assert "const isVk = currentState.effective_engine === 'vulkan';" in block
    assert "const vkId = currentState.vk && currentState.vk.active_checkpoint ? currentState.vk.active_checkpoint : '';" in block
    assert "JSON.stringify(isVk ? { id: vkId } : { name: name })" in block
    assert "await fetchSettings();" in block


def test_the_import_confirmation_reads_the_body_of_the_answer():
    s = script()
    block = method_body(s, "if (modelWarnConfirmBtn) {")
    assert "if (!answer.ok) {" in block
    assert "if (!body || body.ok === false) {" in block
    assert "body.error" in block


def test_the_choice_keys_cover_every_choice_the_page_offers():
    s = script()
    keys = set(re.findall(r"'([^']+)'", re.search(r"const CHOICE_KEYS = \[(.*?)\];", s, re.S).group(1)))
    labels = set(re.findall(r"(\w+):", re.search(r"const CHOICE_LABELS = \{(.*?)\};", s, re.S).group(1)))
    for key in ("quant", "auto_quant", "vk_tier", "active_checkpoint"):
        assert key in keys, key
    assert labels <= keys, sorted(labels - keys)


def test_every_pass_count_call_site_names_the_engine():
    s = script()
    calls = [m.start() for m in re.finditer(r"(?<!function )passCountFor\(", s)]
    assert len(calls) == 6
    for at in calls:
        assert "engine:" in s[at:at + 200], s[at:at + 120]


def test_the_npu_pass_count_mirrors_the_npu_plan():
    plan = (ROOT / "src" / "apk" / "node" / "com" / "at2i" / "node" / "NpuPlan.java").read_text(encoding="utf-8")
    forwards = method_body(plan, "public static int forwards")
    assert '"turbo".equals(accel)' in forwards
    assert "guided * 2 + (steps - guided)" in forwards
    guided = method_body(plan, "public static int guidedSteps")
    assert '"full".equals(accel) || steps < 8' in guided
    assert "Math.max(1, (int) Math.round(steps * 7.0 / 16.0))" in guided
    s = script()
    assert "function npuGuidedSteps(accel, steps)" in s
    assert "if (accel === 'full' || n < 8) { return n; }" in s
    assert "return Math.max(1, Math.round(n * 7 / 16));" in s
    assert "return guided * 2 + (n - guided);" in s


def test_the_vulkan_pass_count_mirrors_the_pipeline():
    pipeline = (ROOT / "src" / "apk" / "node" / "com" / "at2i" / "node" / "vk" / "VkPipeline.java").read_text(encoding="utf-8")
    step_cfg = method_body(pipeline, "private static boolean isStepCfg")
    assert "Math.max(1, (int) Math.ceil(numSteps * 0.6))" in step_cfg
    assert "Math.max(1, Math.min(numSteps - 1, (numSteps + 2) / 3))" in step_cfg
    reuse = method_body(pipeline, "private static boolean isReuseStep")
    assert '"turbo".equals(accel) && useFastDit && useLoraOverlay && !stepCfg && numSteps == 8' in reuse
    assert "(si == 3 || si == 5 || si == 7)" in reuse
    s = script()
    assert "if (accel === 'guided') { return n + Math.ceil(n * 0.6); }" in s
    assert "Math.max(1, Math.min(n - 1, Math.floor((n + 2) / 3)))" in s
    assert "if (accel === 'turbo' && n === 8 && hasOverlay && fastDit) { return 5; }" in s


def test_the_recovery_button_restores_the_prompt_without_changing_settings(tmp_path):
    text = page()
    s = script()
    assert "恢复提示词（保留当前设置）" in text
    assert "切回 1K 引导区间并恢复提示词" not in text
    assert "可一键切回 1K 引导区间重试" not in text
    block = method_body(s, "recoverSafeBtn.addEventListener('click', async function ()")
    assert "if (job && job.prompt) { box.value = job.prompt; }" in block
    assert "postSettings(" not in block
    assert "fullPreset" not in block
    assert "\\u5f53\\u524d\\u8bbe\\u7f6e\\u4fdd\\u6301\\u4e0d\\u53d8" in block
    assert "syncBannerState();" in block
    dismiss = method_body(s, "dismissRecoveryBtn.addEventListener('click', async function ()")
    assert "recoveryCard.hidden = true;" in dismiss and "syncBannerState();" in dismiss
    assert "fetch('/dismiss-job', { method: 'POST', headers: authHeaders(false) })" in dismiss

    render = method_body(s, "function renderRecoveryCard(job)")
    assert "job.note" not in render
    assert contains(render, "当前设置不变") and contains(render, "只恢复提示词")
    assert ".slice(0, 24)" in render
    assert "job.status === 'oom_guard'" in render
    assert "recoveryCard.hidden = false;" in render and "recoveryCard.hidden = true;" in render
    assert "syncBannerState();" in render and render.rindex("syncBannerState();") > render.rindex("recoveryCard.hidden")

    sync_fn = method_body(s, "function syncBannerState()")
    assert "document.body.classList.toggle('has-banner'" in sync_fn
    for token in ("!!(recoveryCard && !recoveryCard.hidden)", "!!(setupCard && !setupCard.hidden)", "!!(prepStrip && !prepStrip.hidden)"):
        assert token in sync_fn
    apply_fn = method_body(s, "function applySettings(data, meta)")
    assert apply_fn.rindex("syncBannerState();") > apply_fn.rindex("setupCard.hidden")

    small = small_screen_css()
    assert "padding: var(--space-2) var(--space-3)" in css_rule(small, ".recovery") and "gap: var(--space-1)" in css_rule(small, ".recovery")
    desc_css = css_rule(small, ".recovery .setup-desc")
    assert "-webkit-line-clamp: 2" in desc_css and "overflow: hidden" in desc_css
    assert "flex-wrap: nowrap" in css_rule(small, ".recovery .row")
    assert "min-height: var(--space-7)" in css_rule(small, ".recovery .row button")
    assert "padding: var(--space-1) var(--space-3) 0" in css_rule(small, ".banners")
    banner_box = css_rule(small, "body.has-banner .stage-box")
    assert "height: 11vh" in banner_box and "min-height: 84px" in banner_box
    assert "display: none" in css_rule(small, "body.has-banner .ratio-dims")
    assert "gap: var(--space-1)" in css_rule(small, "body.has-banner .card.stage-card, body.has-banner .card.composer")

    source = "\n".join([
        "const document = { body: { classes: {}, classList: { toggle: function (cls, on) { document.body.classes[cls] = !!on; } } } };",
        "let recoveryCard = { hidden: true }, recoveryTitle = { textContent: '' }, recoveryDesc = { textContent: '' }, setupCard = { hidden: true }, prepStrip = { hidden: true };",
        function_source(s, "function syncBannerState()"),
        function_source(s, "function renderRecoveryCard(job)"),
    ])
    res = run_js(tmp_path, source, """
const prompt = 'an orange tabby cat sitting on a sunlit windowsill, cinematic';
renderRecoveryCard({ status: 'interrupted', note: '上次渲染因进程中断或设备重启未完成，可一键切回 1K 引导区间重试', prompt: prompt });
const interrupted = { hidden: recoveryCard.hidden, title: recoveryTitle.textContent, desc: recoveryDesc.textContent, hasBanner: document.body.classes['has-banner'] };
renderRecoveryCard({ status: 'oom_guard', note: 'stale note', prompt: '' });
const oom = { title: recoveryTitle.textContent, desc: recoveryDesc.textContent, hasBanner: document.body.classes['has-banner'] };
renderRecoveryCard(null);
const cleared = { hidden: recoveryCard.hidden, hasBanner: document.body.classes['has-banner'] };
setupCard.hidden = false; syncBannerState();
const setupOn = document.body.classes['has-banner'];
setupCard.hidden = true; prepStrip.hidden = false; syncBannerState();
const prepOn = document.body.classes['has-banner'];
prepStrip.hidden = true; syncBannerState();
const allOff = document.body.classes['has-banner'];
recoveryCard = null; setupCard = null; prepStrip = null; syncBannerState();
const nullSafe = document.body.classes['has-banner'];
console.log(JSON.stringify({ interrupted: interrupted, oom: oom, cleared: cleared, setupOn: setupOn, prepOn: prepOn, allOff: allOff, nullSafe: nullSafe }));
""")
    assert res["interrupted"]["hidden"] is False and res["interrupted"]["hasBanner"] is True
    assert res["interrupted"]["title"] == "检测到上次渲染意外中断"
    desc = res["interrupted"]["desc"]
    assert desc.startswith("上次渲染未完成，点下方按钮只恢复提示词，当前设置不变")
    assert ("an orange tabby cat sitting on a sunlit windowsill, cinematic"[:24] + "…") in desc
    assert "切回" not in desc and "1K 引导区间" not in desc and "an orange tabby cat sitting on a sunlit windowsill, cinematic" not in desc
    assert res["oom"] == {"title": "已触发防崩溃内存保护", "desc": "上次渲染未完成，点下方按钮只恢复提示词，当前设置不变", "hasBanner": True}
    assert res["cleared"] == {"hidden": True, "hasBanner": False}
    assert res["setupOn"] is True and res["prepOn"] is True and res["allOff"] is False and res["nullSafe"] is False


def test_the_cache_actions_report_their_own_numbers():
    text = page()
    s = script()
    assert "cleanupCacheBtn" not in text
    assert 'id="clearRawCacheBtn"' in text
    assert 'id="cleanupQuantBtn"' in text
    block = method_body(s, "async function runCacheAction(path, label)")
    assert "if (!answer.ok) {" in block
    assert "freed_bytes" in block
    assert "runCacheAction('/models/clear-cache'" in s
    assert "runCacheAction('/models/cleanup'" in s


def test_the_save_links_are_plain_downloads():
    s = script()
    assert "save.addEventListener('click'" not in s
    assert "lbSaveLink.addEventListener('click'" not in s
    assert "event.preventDefault()" not in s
    text = page()
    assert contains(text, '<a class="save" id="save" download="at2i.png">保存图片</a>')
    assert contains(text, '<a class="save" id="lbSaveLink" download="at2i.png">保存图片</a>')
    assert "lbSaveLink.href = url;" in s
    assert "lbSaveLink.download = name || 'at2i.png';" in s
    assert "save.href = shot.src;" in s


def test_the_buttons_that_need_the_app_say_so_without_it():
    s = script()
    for button in ("setupImportBtn", "setupScanBtn", "scanFolderBtn"):
        block = re.search(r"if \(%s\) \{(.*?)\n\}\n" % button, s, re.S).group(1)
        assert "else { say(" in block, button
    for button in ("discoverBtn", "connectBtn", "localBtn"):
        block = method_body(s, "%s.addEventListener('click'" % button)
        assert "} else {" in block, button


def test_a_finished_background_job_is_reported_and_loaded():
    s = script()
    block = method_body(s, "async function watchProgress()")
    for status in ("'cancelled'", "'done'", "'failed'", "'oom_guard'", "'cpu_fallback'"):
        assert ("jobStatus === " + status) in block, status
    assert "await loadLatestIntoStage(data.vk_image || '')" in block
    assert "async function loadLatestIntoStage(preferredName)" in s
    stage = method_body(s, "async function loadLatestIntoStage(preferredName)")
    assert "shotActions.hidden = false;" in stage


def test_a_dead_node_is_reported_instead_of_failing_silently():
    s = script()
    assert "function reportNetworkError(what, error)" in s
    calls = re.findall(r"reportNetworkError\('([^']+)', error\)", s)
    assert set(calls) == {"读取节点设置", "读取生成进度"}
    settings = method_body(s, "async function fetchSettings()")
    assert "reportNetworkError(" in settings


def test_the_settings_read_guards_a_missing_vulkan_block():
    s = script()
    assert "if (data.vk && quantChips) {" in s
    assert "const tierValue = (effEng === 'vulkan' && data.vk && data.vk.tier) ? data.vk.tier : data.tier;" in s


def test_the_tier_labels_do_not_claim_a_pixel_count():
    table = re.search(r"const TIER_LABELS = \{(.*?)\};", page(), re.S).group(1)
    assert "MP" not in table
    assert "'1024': '1K'," in table and "'hd': '1K'," in table


def test_the_trigger_modal_does_not_promise_to_skip_the_lora():
    s = script()
    match = re.search(r"loraTriggerCancelBtn\.textContent = isFirstImport \? '([^']*)' : '([^']*)';", s)
    assert match
    assert unescape(match.group(1)) == "留空并保持启用"
    assert unescape(match.group(2)) == "取消"
    desc = re.search(r"loraTriggerDesc\.textContent = isFirstImport\n\s*\? '([^']*)'", s)
    assert desc
    assert "仍会保持启用" in unescape(desc.group(1))


def test_a_failed_preset_lora_toggle_is_reported():
    s = script()
    block = method_body(s, "async function applyQualityPreset(id)")
    assert "toggleLoraEnabled(plan.togglesOff[i], false)" in block
    assert "toggleLoraEnabled(plan.togglesOn[i], true)" in block
    assert block.count("if (!data) {") == 2
    assert "fetch('/loras/toggle'" not in block


def test_the_model_status_line_reads_the_active_loras():
    s = script()
    assert "const activeNames = activeNamesFrom(data);" in s
    assert "const loraNote = data.lora ?" not in s
    assert "const extraS = Number(data.lora_extra_s || currentState.lora_extra_s || Math.round(stepS * steps));" in s
    assert s.count("extraS") >= 4


def test_the_empty_vulkan_checkpoint_list_is_not_a_chip():
    block = method_body(script(), "function renderCheckpoints(data)")
    assert "emptyHint.className = 'hint';" in block
    assert "emptyBtn" not in block


def test_the_default_request_asks_the_node_for_a_random_seed():
    text = script()
    assert "Math.random" not in page()
    body = re.search(r"const request = \{(.*?)\n  \};", text, re.S).group(1)
    assert "seed: -1" in body
    assert "Math.floor" not in body
    assert "n:" not in body


def test_the_seed_shown_comes_from_the_answer_and_is_never_invented():
    s = script()
    block = method_body(s, "function seedFromAnswer(data)")
    assert "data.seed" in block
    assert "data.data[0].seed" in block
    assert "return null;" in block
    assert "Math.random" not in block
    label = method_body(s, "function seedText(seed)")
    assert "typeof seed === 'number' && seed >= 0" in label
    assert contains(label, "种子未知")
    assert "seedText(item.seed)" in s
    assert "seedText(currentItem.seed)" in s


def test_the_album_button_uses_exactly_one_channel():
    s = script()
    block = method_body(s, "async function saveToAlbum(item)")
    assert block.count("window.android.save(") == 1
    assert block.count("fetch('/save'") == 1
    assert block.count("itemBytes(item)") == 1
    guard = "if (window.android && window.android.save) {"
    assert guard in block
    assert block.index("window.android.save(encoded);") < block.index("fetch('/save'")
    bridge = method_body(block, guard)
    assert "await itemBytes(item)" in bridge
    assert "window.android.save(encoded);" in bridge
    assert "return;" in bridge
    assert "fetch(" not in bridge
    head = block[:block.index(guard)]
    assert "fetch('/save'" not in head
    assert "window.android.save(" not in head
    close = block.index("}", block.index(guard) + len(guard) + len(bridge))
    rest = block[close:]
    assert "window.android.save(" not in rest
    assert "fetch('/save'" in rest
    assert "JSON.stringify({ name: item.name })" in rest
    assert "method: 'POST'" in rest
    assert "authHeaders(true)" in rest
    assert "data.ok && data.path" in rest
    assert "JSON.stringify({ name: item.name })" in block
    assert "method: 'POST'" in block
    assert "authHeaders(true)" in block
    assert "data.ok && data.path" in block
    handler = method_body(s, "album.addEventListener('click'")
    assert "await saveToAlbum(currentItem);" in handler
    assert "fetch('/save'" not in handler
    lightbox = method_body(s, "lbAlbumBtn.addEventListener('click'")
    assert "await saveToAlbum(activeLightboxItem);" in lightbox
    assert "fetch('/save'" not in lightbox


def test_a_generation_never_saves_into_the_album_by_itself():
    s = script()
    generate = method_body(s, "async function drawOne(request, dims, steps, slotIndex)")
    assert "/save" not in generate
    assert "saveToAlbum" not in generate
    assert "window.android.save" not in generate
    batch = method_body(s, "async function runBatch(request, dims, steps, count)")
    assert "/save" not in batch
    assert "saveToAlbum" not in batch


def test_the_favorite_toggle_posts_the_name_and_the_boolean():
    s = script()
    block = method_body(s, "async function toggleFavorite(item, want)")
    assert "'/gallery/favorite'" in block
    assert "body: JSON.stringify({ name: item.name, favorite: want })" in block
    assert "method: 'POST'" in block
    assert "authHeaders(true)" in block
    assert "data.item" in block
    assert "item.favorite = updated.favorite === true;" in block
    assert "item.favorite = before;" in block
    assert contains(block, "收藏失败")
    assert "favBtn.addEventListener('click'" in s
    assert "lbFavBtn.addEventListener('click'" in s


def test_the_favorite_library_reads_the_favorite_view():
    s = script()
    block = method_body(s, "async function refreshFavorites()")
    assert "'/gallery?favorite=1'" in block
    assert "favEmpty.hidden = list.length > 0;" in block
    assert "favLoading.hidden = false;" in block
    assert "favRetryBtn.hidden = false;" in block
    assert contains(block, "读取收藏失败")
    card = method_body(s, "function renderFavorites(list)")
    assert contains(card, "复现")
    assert contains(card, "取消收藏")
    assert "openLightbox(url, item.name, item)" in card
    assert "seedText(item.seed)" in card
    assert "favMetaLine(item)" in card


def test_the_fourth_tab_and_its_empty_state_exist():
    text = page()
    assert text.count('data-tab="') == 4
    assert 'data-tab="fav"' in text
    assert 'id="paneFav"' in text
    assert contains(text, "还没有收藏，去创作页出图后点收藏")
    s = script()
    assert "paneFav.hidden = name !== 'fav';" in s
    assert "refreshFavorites();" in s


def test_a_favourited_gallery_thumbnail_carries_a_badge():
    s = script()
    block = method_body(s, "async function refreshStrip()")
    assert "item.favorite === true" in block
    assert contains(block, "已收藏")
    assert "openLightbox(url, item.name, item)" in block


def test_the_composer_offers_a_draw_count_slider_and_number_input():
    text = page()
    composer = composer_block()
    assert "countChips" not in text
    assert 'id="countControl"' in composer
    control = composer[composer.index('id="countControl"'):composer.index('id="accelHint"')]
    assert composer.index('id="tierChips"') < composer.index('id="countControl"') < composer.index('id="accelHint"')
    range_tag = re.search(r'<input[^>]*id="drawCountRange"[^>]*>', control).group(0)
    for attr in ('type="range"', 'min="1"', 'max="8"', 'step="1"', 'value="1"', 'aria-label="一次出图张数滑杆"'):
        assert attr in range_tag, attr
    number_tag = re.search(r'<input[^>]*id="drawCountInput"[^>]*>', control).group(0)
    for attr in ('type="number"', 'min="1"', 'max="8"', 'step="1"', 'value="1"', 'inputmode="numeric"', 'aria-label="一次出图张数"'):
        assert attr in number_tag, attr
    assert 'id="countHint"' in control and "hidden" in control[control.index('id="countHint"'):control.index('</span>', control.index('id="countHint"'))]
    assert contains(control, "已固定种子：同一个种子只会得到同一张图，因此只出 1 张。")
    count_controls_inner = re.search(r'<div class="count-controls">(.*?)</div>', control, re.S).group(1)
    assert 'id="countHint"' not in count_controls_inner
    assert control.index('id="countHint"') > control.index('</div>', control.index('class="count-controls"'))
    assert "height: var(--space-7)" in css_rule(text, ".count-controls")
    assert "grid-column: 1 / -1" in css_rule(text, "#countHint")
    range_css = css_rule(text, "#drawCountRange")
    assert "flex: 1" in range_css and "accent-color: var(--action)" in range_css and "min-height: var(--space-7)" in range_css
    num_css = css_rule(text, "#drawCountInput")
    for token in ("width: 68px", "min-height: var(--space-7)", "font-size: var(--text-base)", "border-radius: var(--radius)", "border: 1px solid var(--border-strong)", "background: var(--surface-sunken)", "color: var(--text-primary)"):
        assert token in num_css, token
    assert 'input[type="number"]' in text
    s = script()
    assert "const MAX_DRAW_COUNT = 8;" in s
    assert "function clampDrawCount(value)" in s
    label = method_body(s, "function goLabel()")
    assert "drawCount > 1" in label and contains(label, "抽 ") and contains(label, "张") and contains(label, "出图")
    assert "4" not in label
    sync = method_body(s, "function syncCountChoice()")
    assert "drawCountRange.value = String(drawCount);" in sync
    assert "drawCountInput.value = String(drawCount);" in sync
    assert "drawCountRange.disabled = choicesLocked || fixed;" in sync
    assert "drawCountInput.disabled = choicesLocked || fixed;" in sync


def test_batch_draws_run_serially_and_are_guarded(tmp_path):
    s = script()
    block = method_body(s, "async function runBatch(request, dims, steps, count)")
    assert "if (batchRunning) { return; }" in block
    assert "batchRunning = true;" in block
    assert "count = clampDrawCount(count || drawCount);" in block
    assert "renderBatchStrip(count);" in block
    assert "for (let i = 0; i < count; i++) {" in block
    assert block.count("await drawOne(") == 1
    assert "await drawOne(request, dims, steps, i)" in block
    assert " n:" not in block
    assert "setSlotState(i, 'failed'" in block
    assert "if (!outcome.ok) { markSlotsCancelled(i + 1); break; }" in block
    assert "if (batchCancel) { markSlotsCancelled(i + 1); break; }" in block
    assert "setChoicesLocked(false);" in block
    assert "syncCountChoice();" in block
    assert "const batchStartedAt = Date.now();" in block
    assert "let succeeded = 0;" in block and "let failed = 0;" in block
    assert "fmtDuration((Date.now() - batchStartedAt) / 1000)" in block
    assert contains(block, "共用时") and contains(block, "本次抽卡完成：成功 ")
    assert "const wasCancelled = batchCancel;" in block
    was_pos = block.index("const wasCancelled = batchCancel;")
    assert was_pos < block.index("batchCancel = false;", was_pos)
    run = method_body(s, "async function run()")
    assert "if (inFlightGenerate || batchRunning) { return; }" in run
    assert "await runBatch(built.request, built.dims, built.steps, drawCount);" in run
    assert "drawCount > 1 && seedCheck.seed < 0" in run
    body = re.search(r"const request = \{(.*?)\n  \};", s, re.S).group(1)
    assert "n:" not in body
    assert "seed: -1" in body

    harness = "\n".join([
        "const MAX_DRAW_COUNT = 8;",
        function_source(s, "function clampDrawCount(value)"),
        function_source(s, "function fmtDuration(totalSec)"),
        "let drawCount = 3, batchRunning = false, batchCancel = false, inFlightGenerate = false, wasRunning = false;",
        "let batchSlots = [];",
        "let nowMs = 1000000;",
        "Date.now = function () { return nowMs; };",
        "const go = { disabled: false }, again = { disabled: false }, cancelBtn = { hidden: true, disabled: false }, meter = { hidden: true };",
        "const said = [];",
        "let cancelledMarks = 0;",
        "function say(t, bad) { said.push({ text: t, bad: !!bad }); }",
        "function setTimeout(fn, ms) { return 1; }",
        "function clearTimeout(id) { }",
        "function setChoicesLocked() { }",
        "function syncCountChoice() { }",
        "function renderSameSeedButton() { }",
        "function revealBatchStrip() { }",
        "function renderBatchStrip(count) { batchSlots = []; for (let i = 0; i < count; i++) { batchSlots.push({ el: { classList: { toggle: function () { } } } }); } }",
        "function setSlotState(i, state, text) { batchSlots[i].state = state; batchSlots[i].text = text; }",
        "function markSlotDone(i, item) { batchSlots[i].done = true; }",
        "function markSlotsCancelled(from) { cancelledMarks++; for (let i = from; i < batchSlots.length; i++) { if (!batchSlots[i].done) { batchSlots[i].state = 'cancelled'; } } }",
        "let scriptPlan = [];",
        "async function drawOne(req, dims, steps, i) { const step = scriptPlan[i]; nowMs += 45000; if (step && step.cancelNow) { batchCancel = true; } return step && step.fail ? { ok: false, error: 'boom' } : { ok: true, item: { seed: 100 + i } }; }",
        function_source(s, "async function runBatch(request, dims, steps, count)"),
    ])
    sim = run_js(tmp_path, harness, """
(async function () {
  const out = {};
  nowMs = 1000000; scriptPlan = [{}, {}, {}]; said.length = 0;
  await runBatch({}, { w: 1, h: 1 }, 4, 3);
  out.ok3 = { lastSay: said[said.length - 1].text, batchRunning: batchRunning, inFlight: inFlightGenerate };
  nowMs = 1000000; scriptPlan = [{}, { fail: true }, {}]; said.length = 0; cancelledMarks = 0;
  await runBatch({}, { w: 1, h: 1 }, 4, 3);
  out.failMid = { lastSay: said[said.length - 1].text, badFlag: said[said.length - 1].bad, slotStates: batchSlots.map(function (s) { return s.state || 'done'; }) };
  nowMs = 1000000; scriptPlan = [{ cancelNow: true }, {}, {}]; said.length = 0;
  await runBatch({}, { w: 1, h: 1 }, 4, 3);
  out.cancelled = { lastSay: said[said.length - 1].text, batchCancelAfter: batchCancel, batchRunning: batchRunning };
  console.log(JSON.stringify(out));
})();
""")
    assert sim["ok3"]["lastSay"] == "本次抽卡完成：成功 3 张，共用时 2 分 15 秒"
    assert sim["ok3"]["batchRunning"] is False and sim["ok3"]["inFlight"] is False
    assert "成功 1 张" in sim["failMid"]["lastSay"] and "失败 1 张" in sim["failMid"]["lastSay"]
    assert "共用时 1 分 30 秒" in sim["failMid"]["lastSay"] and "cancelled" in sim["failMid"]["slotStates"]
    assert "成功 1 张" in sim["cancelled"]["lastSay"] and "已取消剩余" in sim["cancelled"]["lastSay"] and "共用时" in sim["cancelled"]["lastSay"]
    assert sim["cancelled"]["batchCancelAfter"] is False and sim["cancelled"]["batchRunning"] is False


def test_the_four_draws_show_a_strip_with_a_seed_per_slot():
    s = script()
    strip = method_body(s, "function renderBatchStrip(count)")
    assert contains(strip, "等待中")
    assert "batchSlotsEl.innerHTML = '';" in strip
    assert "showSlotInStage(i)" in strip
    done = method_body(s, "function markSlotDone(index, item)")
    assert "seedText(item.seed)" in done
    assert "showItemInStage(slot.item);" in method_body(s, "function showSlotInStage(index)")
    assert contains(method_body(s, "function markSlotsCancelled(from)"), "已取消")
    assert 'id="batchStrip"' in page()
    assert 'id="batchSlots"' in page()


def test_a_reproduce_sends_the_saved_field_subset():
    s = script()
    block = method_body(s, "async function reproduceItem(item)")
    body = re.search(r"const savedBody = \{(.*?)\n  \};", block, re.S).group(1)
    for field in ("prompt:", "seed:", "steps:", "accel:", "width:", "height:", "aspect:", "tier:", "use_loras:"):
        assert field in body, field
    assert "aspect: item.aspect || aspectForSize(Number(item.width), Number(item.height)) || currentState.aspect" in body
    assert "lora:" not in body
    assert "seed: seedKnown ? item.seed : -1" in body
    assert "const seedKnown = typeof item.seed === 'number' && item.seed >= 0;" in block
    assert "seedInput.value = seedKnown ? String(item.seed) : '';" in block
    assert block.count("syncCountChoice();") >= 2
    assert block.index("const seedKnown =") < block.index("seedInput.value = seedKnown") < block.index("await postSettings(patch);")
    assert block.index("await postSettings(patch);") < block.rindex("syncCountChoice();") < block.index("await drawOne(")
    assert "switchTab('create')" in block
    assert "box.value = item.prompt || '';" in block
    assert "await postSettings(patch)" in block
    assert contains(block, "无法保证逐像素复现")
    assert contains(block, "精确复现需要同一组 LoRA")
    sampling = method_body(s, "function itemSamplingFields(item)")
    for field in ("cfg:", "base_steps:", "tail_steps:", "base_cfg:", "tail_cfg:"):
        assert field in sampling, field
    assert "lora:" not in sampling
    assert "Object.assign(savedBody, itemSamplingFields(item));" in block


def test_a_legacy_item_is_never_sent_with_zero_parameters():
    s = script()
    block = method_body(s, "async function reproduceItem(item)")
    body = re.search(r"const savedBody = \{(.*?)\n  \};", block, re.S).group(1)
    assert "steps: Number(item.steps) > 0 ? Number(item.steps) : fallbackSteps" in body
    assert "width: Number(item.width) > 0 ? Number(item.width) : fallbackDims.w" in body
    assert "height: Number(item.height) > 0 ? Number(item.height) : fallbackDims.h" in body
    assert "accel: item.accel ? item.accel :" in body
    assert "tier: item.tier ? item.tier :" in body
    assert "const fallbackDims = computeDims(currentState.aspect, currentState.tier);" in block
    assert "const fallbackSteps = Number(currentState.steps || currentState.stepCount || 16);" in block
    assert "Number(item.steps || 0)" not in body
    assert "Number(item.width || 0)" not in body
    assert "Number(item.height || 0)" not in body
    assert contains(block, "这张图没有记录出图参数")
    assert "runNote = " in block
    draw = method_body(s, "async function drawOne(request, dims, steps, slotIndex)")
    assert "noteTail" in draw
    assert "runNote = '';" in draw


def test_the_batch_strip_never_overflows_a_narrow_phone():
    text = page()
    wide = css_rule(text, ".batch-slots")
    assert "grid-template-columns: repeat(auto-fill, minmax(92px, 1fr));" in wide
    assert "repeat(4," not in wide and "repeat(2," not in wide
    narrow_520 = css_rules(media_blocks("@media (max-width: 520px)"), ".batch-slots")
    assert not narrow_520
    slot = css_rule(text, ".batch-slot")
    assert "min-width: 0" in slot
    state = css_rule(text, ".slot-state")
    assert "min-width: 0" in state
    assert "max-width: 100%" in state
    assert "overflow: hidden" in state
    assert "white-space: normal" in state
    assert "text-overflow: ellipsis" not in state
    assert "nowrap" not in state
    assert "break-all" not in text
    assert "overflow-wrap: normal" in text
    assert "word-break: normal" in text
    s = script()
    assert "function revealBatchStrip()" in s
    assert "batchStrip.scrollIntoView({ block: 'nearest' });" in s
    assert "revealBatchStrip();" in method_body(s, "async function runBatch(request, dims, steps, count)")


def test_the_tier_chips_use_short_labels_and_stay_on_one_row():
    text = page()
    block = re.search(r'id="tierChips"(.*?)</div>', text, re.S).group(1)
    labels = re.findall(r">([^<]+)</button>", block)
    assert labels == ["512 快速", "768 均衡", "1K", "FHD", "2K", "1K", "FHD"]
    for button in re.findall(r"<button[^>]*>", block):
        assert 'data-tier="' in button
        assert 'data-engine="' in button
    table = re.search(r"const TIER_LABELS = \{(.*?)\};", text, re.S).group(1)
    label_map = dict(re.findall(r"'([^']+)': '([^']+)'", table))
    for long_name in ("1K 高清", "FHD 全高清", "2K 超清"):
        assert not contains(text, long_name), long_name
        assert not contains(page(), long_name), long_name
    pairs = re.findall(r'<button[^>]*>([^<]*)</button>', block)
    tags = re.findall(r"<button[^>]*>", block)
    assert len(tags) == len(labels) and len(pairs) == len(labels)
    for tag, inner in zip(tags, labels):
        t = re.search(r'data-tier="([^"]+)"', tag).group(1)
        title = re.search(r'title="([^"]+)"', tag)
        aria = re.search(r'aria-label="([^"]+)"', tag)
        assert contains(label_map[t], inner), (tag, inner, label_map.get(t))
        assert title and aria and title.group(1) == inner and aria.group(1) == inner and contains(label_map[t], title.group(1)), tag
    css = small_screen_css()
    assert "flex-wrap: nowrap" in css_rule(css, "#tierChips")
    assert "var(--space-1)" in css_rule(css, "#tierChips .chip")


def test_the_header_stays_on_one_row_and_names_loras_friendly():
    text = page()
    narrow = media_blocks("@media (max-width: 520px)")
    header_rules = css_rules(narrow, "header")
    assert header_rules
    for body in header_rules:
        assert "flex-wrap: wrap" not in body
    assert "flex: 1 1 auto" in css_rule(text, ".brand")
    assert "flex-shrink: 0" in css_rule(text, "nav.tabbar")
    where = css_rule(text, ".where")
    assert "white-space: nowrap" in where
    assert "overflow: hidden" in where
    assert "text-overflow: ellipsis" in where
    summary = css_rule(text, "details.card > summary")
    assert "flex-wrap: nowrap" in summary
    hint = css_rule(text, "details.card > summary > .hint")
    assert "min-width: 0" in hint
    assert "white-space: nowrap" in hint
    assert "text-overflow: ellipsis" in hint
    s = script()
    top = method_body(s, "function updateTopBar(freeMb, totalMb)")
    assert "loraDisplayName(activeNames[0])" in top
    assert "engineName(currentState.effective_engine)" in top
    assert "currentState.lora ?" not in top
    assert "effective_engine === 'vulkan' ? 'Vulkan GPU'" not in top


def test_the_perf_note_is_generated_from_the_effective_engine():
    s = script()
    assert "function renderPerfNote()" in s
    block = method_body(s, "function renderPerfNote()")
    assert "engineName(currentState.effective_engine)" in block
    assert "Vulkan GPU" in block
    assert contains(block, "NPU")
    assert contains(block, "通用引擎")
    assert "fastDitCapable(currentState)" in block
    assert contains(block, "DiT 去噪由本机 NPU（NPU Fast DiT，MediaTek NNAPI）完成，文本编码与 VAE 由 Vulkan GPU 完成")
    helper = method_body(s, "function engineCoopText(state)")
    assert contains(helper, "DiT 使用 NPU Fast DiT（MediaTek NNAPI），文本编码/VAE 使用 Vulkan GPU")
    assert "renderPerfNote();" in method_body(s, "function applySettings(data, meta)")
    static = re.search(r'id="simpleNote">([^<]*)<', page()).group(1)
    assert "NPU" not in static


def test_an_unavailable_engine_chip_is_disabled_and_offers_an_explicit_opt_back():
    text = page()
    s = script()
    available = method_body(s, "function engineAvailable(state, mode)")
    assert "state.npu_available !== false" in available
    assert "state.vk_ready !== false" in available
    render = method_body(s, "function renderEngineChips()")
    assert "data-unavailable" in render
    assert contains(render, "本机不可用")
    assert "chips[i].disabled = choicesLocked || !ok;" in render
    assert "engineFixRow.hidden = !blocked;" in render
    assert "engineName(currentState.effective_engine)" in render
    assert "const coop = engineCoopText(currentState);" in render
    assert "engineFixText.textContent = '\\u5df2\\u9009\\u7684\\u5f15\\u64ce\\u5728\\u672c\\u673a\\u4e0d\\u53ef\\u7528\\uff0c' + coop" in render
    assert "postSettings(" not in render
    assert 'id="engineAutoBtn"' in text
    assert contains(text, "改回自动适配")
    click = method_body(s, "engineAutoBtn.addEventListener('click'")
    assert "postSettings({ engine_mode: 'auto' })" in click
    handler = method_body(s, "engineChips.addEventListener('click'")
    assert "btn.disabled" in handler
    apply = method_body(s, "function applySettings(data, meta)")
    assert "setActive('engineChips', 'data-engine-mode', data.engine_mode)" in apply
    assert "renderEngineChips();" in apply


def test_the_download_links_are_hidden_inside_the_app():
    s = script()
    bridge = method_body(s, "function inAppBridge()")
    assert "window.android.save" in bridge
    assert "window.android.share" in bridge
    sync = method_body(s, "function syncDownloadLinks()")
    assert "save.hidden = hide;" in sync
    assert "lbSaveLink.hidden = hide;" in sync
    assert s.count("syncDownloadLinks();") >= 4
    assert "syncDownloadLinks();" in method_body(s, "function showItemInStage(item)")
    assert "syncDownloadLinks();" in method_body(s, "function openLightbox(url, name, item)")
    assert "syncDownloadLinks();" in method_body(s, "async function loadLatestIntoStage(preferredName)")
    text = page()
    assert contains(text, '<a class="save" id="save" download="at2i.png">保存图片</a>')
    assert contains(text, '<a class="save" id="lbSaveLink" download="at2i.png">保存图片</a>')
    assert contains(text, "存进相册")


def test_no_internal_engine_token_reaches_the_user(tmp_path):
    s = script()
    table = re.search(r"const ENGINE_LABELS = \{.*?\n\};", s, re.S).group(0)
    source = "\n".join([
        table,
        function_source(s, "function engineLabel(raw)"),
        function_source(s, "function engineName(raw)"),
    ])
    result = run_js(tmp_path, source, """
const out = {};
const raw = ['nnapi_fast_dit', 'htp', 'vulkan', 'qnn', 'npu', 'cpu'];
for (let i = 0; i < raw.length; i++) { out[raw[i]] = engineName(raw[i]); }
out.unknown = engineName('mystery_backend');
out.empty = engineName('');
out.component = engineLabel('Vulkan GPU \u00b7 DiT');
out.rawComponent = engineLabel('nnapi_fast_dit');
console.log(JSON.stringify(out));
""")
    assert result == {
        "nnapi_fast_dit": "NPU Fast DiT",
        "htp": "Hexagon NPU",
        "vulkan": "Vulkan GPU",
        "qnn": "QNN NPU",
        "npu": "Hexagon NPU",
        "cpu": "CPU",
        "unknown": "通用引擎",
        "empty": "通用引擎",
        "component": "Vulkan GPU · DiT",
        "rawComponent": "NPU Fast DiT",
    }
    draw = method_body(s, "async function drawOne(request, dims, steps, slotIndex)")
    assert "engineName(data.backend)" in draw
    assert "engineName(currentState.effective_engine)" in draw
    assert "engineCoopLabel(data, currentState)" in draw
    assert re.search(r"\+ data\.backend", draw) is None
    watch = method_body(s, "async function watchProgress()")
    assert "engineName(data.actual_backend)" in watch
    assert re.search(r"\+ data\.actual_backend", watch) is None
    clock = method_body(s, "function renderProgressClock()")
    assert "engineLabel(comp)" in clock


def test_an_unknown_lora_gets_a_friendly_fallback_name(tmp_path):
    s = script()
    source = "\n".join([
        function_source(s, "function isAccelLoraName(name)"),
        function_source(s, "function loraDisplayName(name)"),
    ])
    result = run_js(tmp_path, source, """
const out = {
  known: loraDisplayName('moss_image_sft_4step_v2.0_rank1'),
  accel: loraDisplayName('moss_accel_default'),
  accelFile: loraDisplayName('moss_accel_default.safetensors'),
  style: loraDisplayName('watercolor_style_v3.safetensors'),
  legacy: loraDisplayName('moss_image_sft_8step_v1.0_rank1'),
  empty: loraDisplayName('')
};
console.log(JSON.stringify(out));
""")
    assert result["known"] == "MOSS 4 步极速 LoRA (v2.0 R1)"
    assert result["accel"] == "加速 LoRA：moss accel default"
    assert result["accelFile"] == "加速 LoRA：moss accel default"
    assert result["style"] == "watercolor style v3"
    assert result["legacy"] == "加速 LoRA：moss image sft 8step v1 0 rank1"
    assert result["empty"] == ""
    for value in result.values():
        assert ".safetensors" not in value
        assert "_" not in value
    top = method_body(s, "function updateTopBar(freeMb, totalMb)")
    assert "loraDisplayName(activeNames[0])" in top
    assert "loraDisplayName(editingTriggerLora)" in method_body(s, "function openLoraTriggerModal(name, currentTrigger, isFirstImport)")


def test_the_setup_card_only_appears_when_the_model_is_missing():
    s = script()
    apply = method_body(s, "function applySettings(data, meta)")
    assert "if (data.ready === true) {" in apply
    assert "setupCard.hidden = true;" in apply
    assert "renderPrepStrip(data);" in apply
    strip = method_body(s, "function renderPrepStrip(data)")
    assert "const show = ready && isPrep;" in strip
    assert "data.ready === undefined ? currentState.ready === true" in strip
    assert "data.downloading === undefined ? currentState.downloading === true" in strip
    assert "engineName(data.effective_engine || currentState.effective_engine)" in strip
    assert contains(strip, "不影响出图")
    assert "download_text" not in strip
    assert "prepareBtn" not in strip
    text = page()
    assert 'id="prepStrip"' in text
    css = css_rule(text, ".prep-strip")
    assert "white-space: nowrap" in css
    assert "text-overflow: ellipsis" in css


def test_the_seed_input_validates_and_pins_one_picture():
    text = page()
    assert contains(text, "随机种子（留空＝随机）")
    assert 'id="seedInput"' in text
    assert 'id="seedError"' in text
    assert 'id="seedGroup"' in gear_drawer_block()
    s = script()
    read = method_body(s, "function readSeedInput()")
    assert "new RegExp('^[0-9]+$')" in read
    assert "value > 2147483647" in read
    assert "ok: false" in read
    assert "seed: -1" in read
    run_block = method_body(s, "async function run()")
    assert "if (!seedCheck.ok) {" in run_block
    assert "showSeedError(seedCheck.error);" in run_block
    assert "built.request.seed = seedCheck.seed;" in run_block
    assert "drawCount > 1 && seedCheck.seed < 0" in run_block
    sync = method_body(s, "function syncCountChoice()")
    assert "drawCount = 1;" in sync
    assert "drawCountRange.disabled = choicesLocked || fixed;" in sync
    assert "drawCountInput.disabled = choicesLocked || fixed;" in sync
    assert "countHint.hidden = !fixed;" in sync
    assert contains(text, "同一个种子只会得到同一张图")
    body = re.search(r"const request = \{(.*?)\n  \};", s, re.S).group(1)
    assert "seed: -1" in body


def test_the_same_seed_button_reruns_the_current_picture():
    text = page()
    assert contains(text, "同种子再出")
    assert 'id="sameSeedBtn"' in text
    s = script()
    render = method_body(s, "function renderSameSeedButton()")
    assert "typeof item.seed === 'number' && item.seed >= 0" in render
    assert "sameSeedBtn.disabled = !known || inFlightGenerate || batchRunning;" in render
    block = method_body(s, "async function rerunWithSameSeed()")
    assert "seed: item.seed," in block
    assert "aspect: item.aspect || aspectForSize(Number(item.width), Number(item.height)) || currentState.aspect" in block
    assert "seedInput.value = String(item.seed);" in block and "syncCountChoice();" in block
    assert block.index("seedInput.value = String(item.seed);") < block.index("await drawOne(body, dims, steps, -1);")
    assert block.index("syncCountChoice();") < block.index("await drawOne(body, dims, steps, -1);")
    assert "await drawOne(body, dims, steps, -1);" in block
    assert "rerunWithSameSeed();" in s


def test_the_album_message_uses_the_backend_answer():
    s = script()
    block = method_body(s, "async function saveToAlbum(item)")
    assert "data.display_name || data.path" in block
    assert "data.already_existed === true" in block
    assert contains(block, "相册里已有这张图：")
    assert contains(block, "未重复保存")
    assert contains(block, "已存进相册：")


def test_the_gallery_hint_tells_the_truth():
    hint = re.search(r'id="galleryCount">([^<]+)<', page()).group(1)
    assert "应用内画廊" in hint
    assert "存进相册" in hint
    assert "系统相册" in hint
    assert "存相册或分享" not in hint


def test_a_section_title_never_shrinks_and_a_long_hint_drops_to_its_own_row():
    text = page()
    title = css_rule(text, ".section-title")
    assert "flex-shrink: 0" in title
    assert "white-space: nowrap" in title
    head = css_rule(text, ".section-head")
    assert "flex-wrap: wrap" in head
    hint = css_rule(text, ".section-head > .hint")
    assert "min-width: 0" in hint
    assert "details.card > summary > .section-title" not in text
    summary = css_rule(text, "details.card > summary")
    assert "flex-wrap: nowrap" in summary
    summary_hint = css_rule(text, "details.card > summary > .hint")
    assert "text-overflow: ellipsis" in summary_hint
    gallery_hint = re.search(r'id="galleryCount">([^<]+)<', text).group(1)
    assert len(gallery_hint) <= 32
    assert contains(text, "图片存在应用内画廊；点缩略图全屏查看，存进相册才写入系统相册")


def test_a_fixed_notice_line_shows_the_latest_message(tmp_path):
    text = page()
    assert '<span class="notice" id="notice" aria-live="polite" hidden></span>' in text
    composer = composer_block()
    assert composer.index('id="specHint"') < composer.index('id="notice"') < composer.index('id="go"')
    actions_inner = composer[composer.index('<div class="actions">'):composer.index('</div>', composer.index('<div class="actions">'))]
    assert 'id="notice"' not in actions_inner
    s = script()
    block = method_body(s, "function say(text, bad)")
    assert "status.textContent = text;" in block
    assert "notice.textContent = text;" in block
    assert "notice.className = bad ? 'notice error' : 'notice';" in block
    assert re.search(r"^\s*notice\.hidden = !text;$", block, re.M)
    small = small_screen_css()
    notice_css = css_rule(small, ".notice")
    assert "position: fixed" in notice_css
    assert "bottom: var(--space-8);" in notice_css
    assert "z-index: 21" in notice_css
    assert "max-height: var(--space-7)" in notice_css
    assert "background: var(--surface-raised)" in notice_css
    assert "box-shadow: var(--shadow-1)" in notice_css
    assert "position: fixed" in css_rule(small, ".composer .actions")
    assert "padding-bottom" in css_rule(small, ".viewport")
    declared = dict((name, int(px)) for name, px in re.findall(r"--space-(\d+): (\d+)px;", text))
    bar_height = declared["7"] + 2 * declared["1"] + 1
    assert bar_height <= 60 and declared["8"] > bar_height
    assert "let noticeTimer = null;" in s
    clear_fn = method_body(s, "function clearNotice()")
    assert "clearTimeout(noticeTimer)" in clear_fn and "notice.hidden = true;" in clear_fn
    assert "bad ? 12000 : 8000" in block and "noticeTimer.unref" in block
    choose_fn = method_body(s, "function choose(key, value, containerId, attr)")
    assert choose_fn.index("clearNotice();") > choose_fn.index("if (choicesLocked) { return; }")
    assert "clearNotice();" in method_body(s, "drawCountRange.addEventListener('input'")
    assert "clearNotice();" in method_body(s, "drawCountInput.addEventListener('input'")
    timers = run_js(tmp_path, "\n".join([
        "const status = { textContent: '', className: '' };",
        "const notice = { textContent: '', className: '', hidden: true };",
        "let noticeTimer = null;",
        "let nextId = 1;",
        "const scheduled = [];",
        "function setTimeout(fn, ms) { const id = nextId++; const handle = { id: id, unrefCalled: false, unref: function () { this.unrefCalled = true; } }; scheduled.push({ id: id, fn: fn, ms: ms, handle: handle, cancelled: false }); return handle; }",
        "function clearTimeout(h) { scheduled.forEach(function (s) { if (s.handle === h) { s.cancelled = true; } }); }",
        function_source(s, "function clearNotice()"),
        function_source(s, "function say(text, bad)"),
    ]), """
say('第一条提示');
const first = { hidden: notice.hidden, ms: scheduled[0].ms, unref: scheduled[0].handle.unrefCalled };
say('第二条错误', true);
const second = { firstCancelled: scheduled[0].cancelled, ms: scheduled[1].ms, hidden: notice.hidden };
scheduled[1].fn();
const afterFire = { hidden: notice.hidden, timerCleared: noticeTimer === null };
say('再来一条');
clearNotice();
console.log(JSON.stringify({ first: first, second: second, afterFire: afterFire, afterClear: { hidden: notice.hidden, timerNull: noticeTimer === null, lastCancelled: scheduled[2].cancelled } }));
""")
    assert timers["first"] == {"hidden": False, "ms": 8000, "unref": True}
    assert timers["second"] == {"firstCancelled": True, "ms": 12000, "hidden": False}
    assert timers["afterFire"] == {"hidden": True, "timerCleared": True}
    assert timers["afterClear"]["hidden"] is True and timers["afterClear"]["timerNull"] is True and timers["afterClear"]["lastCancelled"] is True


def test_the_gallery_filters_and_groups_by_date():
    text = page()
    assert 'id="galleryFilterChips"' in text
    assert chip_values("galleryFilterChips", "data-gallery-filter") == ["all", "fav"]
    s = script()
    assert "function galleryQuery()" in s
    assert "galleryFilter === 'fav' ? '/gallery?favorite=1' : '/gallery'" in s
    strip = method_body(s, "async function refreshStrip()")
    assert "fetch(galleryQuery()" in strip
    assert "galleryGroupLabel(item.created)" in strip
    assert "head.className = 'gallery-head';" in strip
    assert "item.favorite === true" in strip
    assert "openLightbox(url, item.name, item)" in strip
    group = method_body(s, "function galleryGroupLabel(created)")
    for label in ("今天", "昨天", "更早"):
        assert contains(group, label), label
    assert "grid-column: 1 / -1" in css_rule(text, ".gallery-head")
    assert 'id="batchStrip"' in text
    assert 'data-tab="fav"' in text


def test_the_gallery_grid_is_two_columns_on_a_narrow_phone():
    text = page()
    strip_base = css_rule(text, "#strip")
    assert "grid-template-columns: repeat(auto-fill, minmax(160px, 1fr))" in strip_base
    assert "align-items: start" in strip_base
    narrow = css_rule(small_screen_css(), "#strip")
    assert "grid-template-columns: repeat(2, minmax(0, 1fr))" in narrow
    thumb = css_rule(text, "#strip img")
    for forbidden in ("aspect-ratio: 1 / 1", "object-fit: cover"):
        assert forbidden not in thumb
    for wanted in ("width: 100%", "height: auto", "object-fit: contain", "display: block", "border-radius: var(--radius)"):
        assert wanted in thumb, wanted
    assert "grid-column: 1 / -1" in css_rule(text, ".gallery-head")
    assert "grid-template-columns: repeat(auto-fill, minmax(160px, 1fr))" in css_rule(text, ".fav-list")
    fav_img = css_rule(text, ".fav-card img")
    for forbidden in ("aspect-ratio: 1 / 1", "object-fit: cover"):
        assert forbidden not in fav_img
    assert "height: auto" in fav_img and "object-fit: contain" in fav_img
    assert "repeat(auto-fill, minmax(92px, 1fr))" in css_rule(text, ".batch-slots")


def test_a_long_run_asks_for_a_second_tap():
    s = script()
    assert "const LONG_RUN_SECONDS = 1800;" in s
    estimate = method_body(s, "function longRunEstimate(state)")
    assert "state.eta_seconds" in estimate
    assert "estimateRangeSeconds(state)" in estimate
    assert "const count = clampDrawCount(drawCount);" in estimate
    assert "const range = estimateRangeSeconds(state);" in estimate
    assert "Math.max(eta, range.low)" in estimate
    assert "Math.max(eta, range.high)" in estimate
    assert "single.low * count" in estimate
    ranged = method_body(s, "function estimateRangeSeconds(state)")
    assert "passCountFor(" in ranged
    assert "engine:" in ranged
    assert "presetReferenceMinutes(state, engine)" in ranged
    assert "const scale = state.tier === 'fhd' ? 1 : ratio;" in ranged
    assert "lowMin * 60 * scale" in ranged
    preset = method_body(s, "function presetReferenceMinutes(state, engine)")
    assert "preset.refFhdMin" in preset
    assert "preset.refFhdMax" in preset
    needs = method_body(s, "function longRunNeedsConfirm(estimate)")
    assert "(estimate.low + estimate.high) / 2 >= LONG_RUN_SECONDS" in needs
    table = re.search(r"const QUALITY_PRESETS = \[(.*?)\n\];", s, re.S).group(1)
    assert table.count("refFhdMin:") == 4
    assert table.count("refFhdMax:") == 4
    apply = method_body(s, "function applySettings(data, meta)")
    assert "currentState.eta_seconds = keepEta;" in apply
    enter = method_body(s, "function enterLongConfirm(estimate)")
    assert "go.setAttribute('data-confirm', '1');" in enter
    assert contains(enter, "确认出图（")
    assert "drawCount > 1" in enter
    assert contains(enter, "确认抽 ") and contains(enter, "张（共")
    assert contains(enter, "这次抽 ") and contains(enter, "再点一次确认开始")
    assert "setTimeout(cancelLongConfirm, 8000)" in enter
    assert "postSettings(" not in enter
    cancel = method_body(s, "function cancelLongConfirm()")
    assert "go.removeAttribute('data-confirm');" in cancel
    assert "go.textContent = goLabel();" in cancel
    assert "again.hidden = false;" in cancel
    run_block = method_body(s, "async function run()")
    assert "longRunNeedsConfirm(estimate) && !longConfirm" in run_block
    assert "enterLongConfirm(estimate);" in run_block
    assert "cancelLongConfirm();" in run_block
    assert "cancelLongConfirm();" in method_body(s, "async function drawOne(request, dims, steps, slotIndex)")
    assert "cancelLongConfirm();" in method_body(s, "function choose(key, value, containerId, attr)")
    assert "cancelLongConfirm();" in method_body(s, "async function postSettings(patch)")
    assert "cancelLongConfirm();" in method_body(s, "async function applyQualityPreset(id)")
    fmt = method_body(s, "function longRunText(estimate)")
    assert "highMin >= 120" in fmt
    assert "lowH" in fmt and "highH" in fmt


def test_long_run_estimate_takes_the_larger_of_eta_and_the_fhd_reference(tmp_path):
    s = script()
    source = "\n".join([
        "const MAX_DRAW_COUNT = 8;",
        function_source(s, "function clampDrawCount(value)"),
        "let drawCount = 1;",
        "let longConfirm = null;",
        "let longConfirmTimer = null;",
        "const go = { textContent: '', attrs: {}, setAttribute: function (k, v) { this.attrs[k] = String(v); }, removeAttribute: function (k) { delete this.attrs[k]; } };",
        "const again = { hidden: false };",
        "const said = [];",
        "function say(text) { said.push(text); }",
        "function setTimeout(fn, ms) { return 1; }",
        "function clearTimeout(id) { }",
        "function estimateRangeSeconds(state) { return { low: 4200, high: 4500 }; }",
        function_source(s, "function longRunEstimate(state)"),
        function_source(s, "function longRunText(estimate)"),
        function_source(s, "function goLabel()"),
        function_source(s, "function enterLongConfirm(estimate)"),
        function_source(s, "function cancelLongConfirm()"),
    ])
    result = run_js(tmp_path, source, """
const cases = {};
for (const n of [1, 4, 6, 8]) {
  drawCount = n;
  const est = longRunEstimate({ eta_seconds: 1738 });
  const label = goLabel();
  said.length = 0;
  enterLongConfirm(est);
  const confirmText = go.textContent;
  const confirmSay = said[said.length - 1];
  const confirmFlag = go.attrs['data-confirm'];
  cancelLongConfirm();
  cases[String(n)] = {
    est: est, text: longRunText(est), label: label, confirmText: confirmText,
    confirmSay: confirmSay, confirmFlag: confirmFlag, afterCancel: go.textContent,
    againHidden: again.hidden
  };
}
console.log(JSON.stringify(cases));
""")
    for n in (1, 4, 6, 8):
        case = result[str(n)]
        assert case["est"] == {"low": 4200 * n, "high": 4500 * n}
        assert case["afterCancel"] == case["label"]
        assert case["confirmFlag"] == "1"
        assert case["againHidden"] is False
    assert result["1"]["text"] == "约 70–75 分钟"
    assert result["1"]["label"] == "出图"
    assert result["1"]["confirmText"] == "确认出图（约 70–75 分钟）"
    assert result["1"]["confirmSay"] == "这次出图预计 约 70–75 分钟，再点一次确认开始"
    assert result["4"]["text"] == "约 4.7–5 小时"
    assert result["4"]["label"] == "抽 4 张"
    assert result["4"]["confirmText"] == "确认抽 4 张（共约 4.7–5 小时）"
    assert result["4"]["confirmSay"] == "这次抽 4 张预计共 约 4.7–5 小时，再点一次确认开始"
    assert result["6"]["label"] == "抽 6 张"
    assert result["6"]["confirmText"].startswith("确认抽 6 张（共")
    assert result["6"]["confirmSay"].startswith("这次抽 6 张预计共 ")
    assert result["8"]["label"] == "抽 8 张"
    assert result["8"]["confirmText"].startswith("确认抽 8 张（共")


def test_the_same_seed_rerun_posts_the_item_settings_patch():
    s = script()
    block = method_body(s, "async function rerunWithSameSeed()")
    assert "const patch = itemSettingsPatch(item);" in block
    assert "if (Object.keys(patch).length) { await postSettings(patch); }" in block
    assert block.index("await postSettings(patch);") < block.index("await drawOne(body, dims, steps, -1);")
    assert "seed: item.seed," in block
    assert "aspect: item.aspect || aspectForSize(Number(item.width), Number(item.height)) || currentState.aspect" in block
    assert "seedInput.value = String(item.seed);" in block
    assert "syncCountChoice();" in block
    patch = method_body(s, "function itemSettingsPatch(item)")
    assert "patch.steps = Number(item.steps);" in patch
    assert "const accel = legalAccelForItem(item);" in patch
    assert "if (accel) { patch.accel = accel; }" in patch
    assert "patch.tier = item.tier;" in patch
    assert "const aspect = aspectForSize(Number(item.width), Number(item.height), item.tier);" in patch
    assert "if (aspect) { patch.aspect = aspect; }" in patch
    assert "itemSettingsPatch(item)" in method_body(s, "async function reproduceItem(item)")


def test_the_lora_warning_only_fires_for_a_recorded_lora_that_is_off(tmp_path):
    s = script()
    source = "\n".join([
        function_source(s, "function loraNameOf(entry)"),
        function_source(s, "function activeNamesFrom(state)"),
        function_source(s, "function missingLoraNames(saved)"),
        "let currentState = { active_loras: [{ name: 'moss_image_sft_4step_v2.0_rank1' }, { name: 'watercolor_style_v3' }] };",
    ])
    result = run_js(tmp_path, source, """
const out = {};
out.oneOfTwo = missingLoraNames('watercolor_style_v3');
out.noneRecorded = missingLoraNames('');
out.allActive = missingLoraNames('watercolor_style_v3,moss_image_sft_4step_v2.0_rank1');
out.oneMissing = missingLoraNames('watercolor_style_v3,gone_style_v1');
out.allMissing = missingLoraNames('gone_style_v1,gone_style_v2');
out.duplicate = missingLoraNames('gone_style_v1,gone_style_v1');
console.log(JSON.stringify(out));
""")
    assert result == {
        "oneOfTwo": [],
        "noneRecorded": [],
        "allActive": [],
        "oneMissing": ["gone_style_v1"],
        "allMissing": ["gone_style_v1", "gone_style_v2"],
        "duplicate": ["gone_style_v1"],
    }
    block = method_body(s, "async function reproduceItem(item)")
    assert "const missingLoras = missingLoraNames(item.lora);" in block
    assert "missingLoras.map(loraDisplayName).join(" in block
    assert contains(block, "当前未启用")
    assert contains(block, "精确复现需要同一组 LoRA")
    assert "原图使用的 LoRA 与当前不同" not in block
    assert "runNote = honest.join(" in block
    assert "honest.push(" in block


def test_a_legacy_item_sends_no_recorded_looking_sampling_fields(tmp_path):
    s = script()
    source = function_source(s, "function itemSamplingFields(item)")
    result = run_js(tmp_path, source, """
const legacy = { steps: 0, width: 0, height: 0, cfg: 1.0, use_loras: true, base_steps: 0, tail_steps: 0, base_cfg: 0, tail_cfg: 1.0 };
const half = { steps: 8, width: 0, height: 0, cfg: 3.0, base_steps: 2, tail_steps: 2, base_cfg: 2.0, tail_cfg: 1.5 };
const recorded = { steps: 8, width: 1024, height: 1024, cfg: 3.0, base_steps: 2, tail_steps: 2, base_cfg: 2.0, tail_cfg: 1.5 };
console.log(JSON.stringify({
  legacy: itemSamplingFields(legacy),
  half: itemSamplingFields(half),
  recorded: itemSamplingFields(recorded),
}));
""")
    assert result["legacy"] == {}
    assert result["half"] == {}
    assert result["recorded"] == {"cfg": 3.0, "base_steps": 2, "tail_steps": 2, "base_cfg": 2.0, "tail_cfg": 1.5}
    block = method_body(s, "async function reproduceItem(item)")
    body = re.search(r"const savedBody = \{(.*?)\n  \};", block, re.S).group(1)
    for banned in ("cfg:", "base_steps:", "tail_steps:", "base_cfg:", "tail_cfg:"):
        assert banned not in body, banned
    assert "Object.assign(savedBody, itemSamplingFields(item));" in block
    rerun = method_body(s, "async function rerunWithSameSeed()")
    assert "Object.assign(body, itemSamplingFields(item));" in rerun


def test_a_failed_favorite_shows_the_backend_message(tmp_path):
    s = script()
    block = method_body(s, "async function toggleFavorite(item, want)")
    assert "let detail = 'HTTP ' + answer.status;" in block
    assert "const body = await answer.json();" in block
    assert "if (body && body.error) { detail = body.error; }" in block
    assert "throw new Error(detail);" in block
    assert "item.favorite = before;" in block
    stubs = "\n".join([
        "let said = null;",
        "let calls = [];",
        "let currentTab = 'create';",
        "function say(text, bad) { said = { text: text, bad: !!bad }; }",
        "function renderFavButton() { }",
        "function renderLightboxFav() { }",
        "function renderSeedLine() { }",
        "function refreshStrip() { }",
        "function refreshFavorites() { }",
        "function authHeaders(json) { return {}; }",
    ])
    for status, message in ((404, "not found"), (400, "favorite must be a boolean")):
        source = "\n".join([
            stubs,
            "async function fetch(url, options) { calls.push(url); return { ok: false, status: %d, json: async function () { return { error: '%s' }; } }; }" % (status, message),
            function_source(s, "async function toggleFavorite(item, want)"),
        ])
        result = run_js(tmp_path, source, """
(async function () {
  const item = { name: 'at2i-missing.png', favorite: false };
  const answer = await toggleFavorite(item, true);
  console.log(JSON.stringify({ result: answer, favorite: item.favorite, said: said, calls: calls }));
})();
""")
        assert result["result"] is None
        assert result["favorite"] is False
        assert result["said"]["bad"] is True
        assert message in result["said"]["text"]
        assert ("HTTP %d" % status) not in result["said"]["text"]
        assert result["calls"] == ["/gallery/favorite"]


def test_a_legacy_reproduce_checks_the_size_it_actually_asked_for():
    s = script()
    block = method_body(s, "async function reproduceItem(item)")
    assert "await drawOne(savedBody, { w: savedBody.width, h: savedBody.height }, savedBody.steps, -1);" in block
    assert "Number(item.width || 0)" not in block
    assert "Number(item.height || 0)" not in block
    assert "Number(item.steps || 0)" not in block
    draw = method_body(s, "async function drawOne(request, dims, steps, slotIndex)")
    assert "reportSize(Number(data.width || 0), Number(data.height || 0), dims.w, dims.h);" in draw


def test_the_aspect_of_a_picture_survives_the_node_rounding(tmp_path):
    s = script()
    source = "\n".join([
        re.search(r"const TIER_PIXELS = \{.*?\};", s, re.S).group(0),
        re.search(r"const VK_TIER_HW_CAP = \{.*?\};", s, re.S).group(0),
        "let currentState = { effective_engine: 'htp', tier: 'fhd' };",
        function_source(s, "function computeDims(aspect, tier)"),
        function_source(s, "function aspectForSize(w, h, tier)"),
    ])
    result = run_js(tmp_path, source, """
const out = { npu: {}, vulkan: {} };
const aspects = ['1:1', '4:3', '3:4', '16:9', '9:16', '3:2', '2:3'];
for (const tier of ['hd', 'fhd']) {
  for (const aspect of aspects) {
    const dims = computeDims(aspect, tier);
    out.npu[aspect + '@' + tier] = { dims: dims.w + 'x' + dims.h, aspect: aspectForSize(dims.w, dims.h, tier) };
  }
}
currentState.effective_engine = 'vulkan';
for (const tier of ['512', '768', '1024', 'fhd', '2k']) {
  for (const aspect of aspects) {
    const dims = computeDims(aspect, tier);
    out.vulkan[aspect + '@' + tier] = { dims: dims.w + 'x' + dims.h, aspect: aspectForSize(dims.w, dims.h, tier) };
  }
}
out.zero = aspectForSize(0, 0);
out.noTier = aspectForSize(1024, 1024);
out.odd = aspectForSize(2560, 512);
out.plain = aspectForSize(1280, 720, 'fhd');
out.rounded43 = aspectForSize(1664, 1216, 'fhd');
out.rounded32 = aspectForSize(1792, 1152, 'fhd');
console.log(JSON.stringify(out));
""")
    for key, value in result["npu"].items():
        assert value["aspect"] == key.split("@")[0], (key, value)
    for key, value in result["vulkan"].items():
        assert value["aspect"] == key.split("@")[0], (key, value)
    assert result["zero"] == ""
    assert result["noTier"] == "1:1"
    assert result["odd"] == ""
    assert result["plain"] == "16:9"
    assert result["rounded43"] == "4:3"
    assert result["rounded32"] == "3:2"


def test_an_idle_progress_answer_keeps_the_settings_estimate(tmp_path):
    s = script()
    source = "\n".join([
        re.search(r"const PROGRESS_KEYS = \[.*?\];", s, re.S).group(0),
        function_source(s, "function progressPatch(data)"),
    ])
    result = run_js(tmp_path, source, """
console.log(JSON.stringify({
  idle: progressPatch({ running: false, phase: 'idle', done: 0, eta_seconds: 412 }),
  idleZero: progressPatch({ running: false, phase: 'idle', done: 0, eta_seconds: 0 }),
  running: progressPatch({ running: true, phase: 'diffusion', done: 7, eta_seconds: 412 }),
  runningZero: progressPatch({ running: true, phase: 'diffusion', done: 7, eta_seconds: 0 }),
}));
""")
    assert "eta_seconds" not in result["idle"]
    assert "eta_seconds" not in result["idleZero"]
    assert result["running"]["eta_seconds"] == 412
    assert "eta_seconds" not in result["runningZero"]
    apply = method_body(s, "function applyProgress(data)")
    assert "const patch = progressPatch(data);" in apply
    assert "eta_seconds" not in apply
    watch = method_body(s, "async function watchProgress()")
    assert "applyProgress(data);" in watch
    assert "applySettings(" not in watch
    settings = method_body(s, "function applySettings(data, meta)")
    assert "currentState.eta_seconds = keepEta;" in settings


def test_a_progress_answer_cannot_overwrite_the_settings_only_state(tmp_path):
    s = script()
    keys = re.search(r"const PROGRESS_KEYS = \[(.*?)\];", s, re.S).group(1)
    for banned in ("npu_available", "engine_mode", "vk", "lan_enabled", "checkpoints", "loras",
                   "custom_model", "missing", "aspect", "tier", "steps", "accel", "active_loras",
                   "effective_engine", "lora", "lora_strength"):
        assert ("'%s'" % banned) not in keys, banned
    for wanted in ("running", "phase", "done", "width", "height", "elapsed", "step_avg_s", "vk_busy",
                   "vk_percent", "vk_detail", "vk_error", "vk_image", "active_component",
                   "actual_backend", "seed", "last_job", "rss_mb", "peak_rss_mb", "free_mb",
                   "total_mb", "lora_dropped", "lora_notice", "downloading", "download_text",
                   "download_percent"):
        assert ("'%s'" % wanted) in keys, wanted
    source = "\n".join([
        re.search(r"const PROGRESS_KEYS = \[.*?\];", s, re.S).group(0),
        "let inFlightGenerate = false;",
        "let currentState = { aspect: '4:3', tier: 'fhd', steps: 8, stepCount: 8, accel: 'guided',"
        " npu_available: false, engine_mode: 'auto', effective_engine: 'vulkan', vk: { tier: '1024' },"
        " lan_enabled: false, checkpoints: ['a'], loras: ['b'], custom_model: '', missing: 'MOSS',"
        " active_loras: [{ name: 'watercolor_style_v3' }], lora: 'watercolor_style_v3',"
        " lora_strength: 0.85, eta_seconds: 900, ready: true };",
        "function updateTopBar() { }",
        "function renderPrepStrip() { }",
        "function renderRecoveryCard() { }",
        "function ensureDownloadPolling() { }",
        "function renderEngineChips() { }",
        function_source(s, "function progressPatch(data)"),
        function_source(s, "function applyProgress(data)"),
    ])
    result = run_js(tmp_path, source, """
applyProgress({
  running: true, phase: 'diffusion', done: 3, steps: 25, width: 1664, height: 1216, elapsed: 12,
  step_avg_s: 4.2, vk_busy: true, vk_percent: 28, vk_detail: 'DiT 7/25', vk_error: '', vk_image: 'at2i-x.png',
  active_component: 'Vulkan GPU \u00b7 DiT', actual_backend: 'vulkan', seed: 42,
  last_job: { status: 'running' }, rss_mb: 100, peak_rss_mb: 200, free_mb: 1, total_mb: 2,
  lora_dropped: true, lora_notice: 'dropped', downloading: false, download_text: '', download_percent: 0,
  ready: true, eta_seconds: 300,
  aspect: '16:9', tier: '512', accel: 'turbo', active_loras: [{ name: 'other' }], lora: 'other',
  lora_strength: 1.0, npu_available: true, engine_mode: 'htp', vk: { tier: '512' }, lan_enabled: true,
  checkpoints: ['z'], loras: ['z'], custom_model: 'm', missing: '', effective_engine: 'htp'
});
console.log(JSON.stringify(currentState));
""")
    assert result["aspect"] == "4:3"
    assert result["tier"] == "fhd"
    assert result["steps"] == 8
    assert result["accel"] == "guided"
    assert result["npu_available"] is False
    assert result["engine_mode"] == "auto"
    assert result["effective_engine"] == "vulkan"
    assert result["vk"] == {"tier": "1024"}
    assert result["lan_enabled"] is False
    assert result["checkpoints"] == ["a"]
    assert result["loras"] == ["b"]
    assert result["custom_model"] == ""
    assert result["missing"] == "MOSS"
    assert result["active_loras"] == [{"name": "watercolor_style_v3"}]
    assert result["lora"] == "watercolor_style_v3"
    assert result["lora_strength"] == 0.85
    assert result["eta_seconds"] == 300
    assert result["running"] is True
    assert result["phase"] == "diffusion"
    assert result["done"] == 3
    assert result["width"] == 1664
    assert result["height"] == 1216
    assert result["seed"] == 42
    assert result["last_job"] == {"status": "running"}
    assert result["vk_percent"] == 28
    assert result["lora_notice"] == "dropped"
    render = method_body(s, "function renderEngineChips()")
    assert "const known = chipMode === 'auto' || settingsSeen;" in render
    assert "const ok = known && engineAvailable(currentState, chipMode);" in render
    assert contains(render, "待确认")
    assert "engineHint.textContent = !settingsSeen" in render


def test_a_progress_answer_decides_the_fast_dit_pass_saving(tmp_path):
    s = script()
    source = "\n".join([
        re.search(r"const PROGRESS_KEYS = \[.*?\];", s, re.S).group(0),
        "let inFlightGenerate = false;",
        "let currentState = { accel: 'turbo', steps: 8, stepCount: 8, effective_engine: 'vulkan',"
        " active_loras: [{ name: 'moss_image_sft_8step_v1.0_rank1' }],"
        " loras: [{ name: 'moss_image_sft_8step_v1.0_rank1', ok: true }] };",
        "function updateTopBar() { }",
        "function renderPrepStrip() { }",
        "function renderRecoveryCard() { }",
        "function ensureDownloadPolling() { }",
        "function renderEngineChips() { }",
        function_source(s, "function progressPatch(data)"),
        function_source(s, "function applyProgress(data)"),
        pure_gear_block(),
    ])
    result = run_js(tmp_path, source, """
const out = {};
applyProgress({ running: false, fast_dit: false });
out.stateFalse = currentState.fast_dit;
out.withoutFastDit = gearSummaryFor(currentState, 'custom', 'vulkan');
applyProgress({ running: false, fast_dit: true });
out.stateTrue = currentState.fast_dit;
out.withFastDit = gearSummaryFor(currentState, 'custom', 'vulkan');
console.log(JSON.stringify(out));
""")
    assert result["stateFalse"] is False
    assert result["stateTrue"] is True
    assert "8 \u6b65" in result["withoutFastDit"]
    assert "\u7ea6 8 pass" in result["withoutFastDit"]
    assert "\u7ea6 5 pass" not in result["withoutFastDit"]
    assert "\u7ea6 5 pass" in result["withFastDit"]
    assert "\u7ea6 8 pass" not in result["withFastDit"]


def test_an_answer_without_the_fast_dit_field_falls_back_to_the_old_inference(tmp_path):
    s = script()
    source = function_source(s, "function fastDitFromProgress(data)")
    result = run_js(tmp_path, source, """
console.log(JSON.stringify({
  explicitFalse: fastDitFromProgress({ fast_dit: false, active_component: 'NNAPI Fast DiT', actual_backend: 'nnapi_fast_dit' }),
  explicitTrue: fastDitFromProgress({ fast_dit: true, active_component: 'Vulkan GPU DiT', actual_backend: 'vulkan' }),
  component: fastDitFromProgress({ active_component: 'NNAPI Fast DiT' }),
  backend: fastDitFromProgress({ actual_backend: 'nnapi_fast_dit' }),
  plain: fastDitFromProgress({ active_component: 'Vulkan GPU DiT', actual_backend: 'vulkan' }),
  empty: fastDitFromProgress({}),
  missing: fastDitFromProgress(null)
}));
""")
    assert result == {
        "explicitFalse": False,
        "explicitTrue": True,
        "component": True,
        "backend": True,
        "plain": False,
        "empty": False,
        "missing": False,
    }
    watch = method_body(s, "async function watchProgress()")
    assert "const runFastDit = fastDitFromProgress(data);" in watch
    assert "fastDit: runFastDit" in watch


def test_the_fast_dit_flag_is_a_progress_key_that_settings_cannot_overwrite(tmp_path):
    s = script()
    keys = re.search(r"const PROGRESS_KEYS = \[(.*?)\];", s, re.S).group(1)
    assert "'fast_dit'" in keys
    source = "\n".join([
        re.search(r"const PROGRESS_KEYS = \[.*?\];", s, re.S).group(0),
        re.search(r"const CHOICE_KEYS = \[.*?\];", s, re.S).group(0),
        function_source(s, "function withoutChoices(data)"),
        function_source(s, "function fastDitOf(state)"),
        function_source(s, "function progressPatch(data)"),
        function_source(s, "function mergeSettingsState(state, data, stale)"),
    ])
    result = run_js(tmp_path, source, """
const out = {};
out.patchFalse = progressPatch({ running: false, fast_dit: false });
out.patchMissing = progressPatch({ running: false });
const state = { accel: 'turbo', fast_dit: false };
const merged = mergeSettingsState(state, { accel: 'turbo', fast_dit: true, ready: true }, false);
out.merged = { fast_dit: merged.fast_dit, ready: merged.ready, accel: merged.accel };
out.stale = mergeSettingsState({ accel: 'turbo', fast_dit: false }, { accel: 'hybrid', fast_dit: true }, true).fast_dit;
out.unknown = mergeSettingsState({ accel: 'turbo' }, { accel: 'turbo' }, false).fast_dit;
console.log(JSON.stringify(out));
""")
    assert result["patchFalse"]["fast_dit"] is False
    assert "fast_dit" not in result["patchMissing"]
    assert result["merged"] == {"fast_dit": False, "ready": True, "accel": "turbo"}
    assert result["stale"] is False
    assert result["unknown"] is True
    apply = method_body(s, "function applySettings(data, meta)")
    assert "currentState = mergeSettingsState(currentState, data, stale);" in apply


def request_probe_source():
    s = script()
    return "\n".join([
        pure_gear_block(),
        "let customGearLocked = false;",
        "let currentState = {};",
        "function computeDims() { return { w: 1024, h: 1024 }; }",
        function_source(s, "function buildRequest(prompt)"),
    ])


PRESET_REQUEST_PROBE = """
const four = ['moss_image_sft_4step_v2.0_rank1'];
const cases = { turbo: [4, four], hybrid: [8, four], guided: [12, four], full: [25, []] };
function presetState(engine, accel, steps, active) {
  return {
    accel: accel, steps: steps, stepCount: steps, aspect: '1:1', tier: '1024', lora: '',
    effective_engine: engine,
    active_loras: active.map(function (n) { return { name: n }; }),
    loras: [{ name: 'moss_image_sft_4step_v2.0_rank1', ok: true }]
  };
}
const out = { vulkan: {}, npu: {} };
for (const id in cases) {
  currentState = presetState('vulkan', id, cases[id][0], cases[id][1]);
  out.vulkan[id] = buildRequest('a cat').request;
  currentState = presetState('htp', id, cases[id][0], cases[id][1]);
  out.npu[id] = buildRequest('a cat').request;
}
console.log(JSON.stringify(out));
"""


def plain_request_body(accel, steps):
    return {
        "width": 1024,
        "height": 1024,
        "steps": steps,
        "tier": "1024",
        "aspect": "1:1",
        "accel": accel,
        "lora": "",
        "seed": -1,
        "prompt": "a cat",
    }


def test_a_staged_preset_request_carries_the_mapped_sampling_fields(tmp_path):
    result = run_js(tmp_path, request_probe_source(), PRESET_REQUEST_PROBE)
    assert result["vulkan"] == {
        "turbo": dict(plain_request_body("turbo", 4), cfg=1.0, use_loras=True),
        "hybrid": dict(plain_request_body("staged", 8), cfg=2.5, use_loras=True, base_steps=4,
                       tail_steps=4, base_cfg=2.5, tail_cfg=1.0),
        "guided": dict(plain_request_body("staged", 12), cfg=2.5, use_loras=True, base_steps=4,
                       tail_steps=8, base_cfg=2.5, tail_cfg=1.0),
        "full": dict(plain_request_body("staged", 25), cfg=2.5, use_loras=False, base_steps=25,
                     tail_steps=0, base_cfg=2.5, tail_cfg=1.0),
    }
    for preset in ("hybrid", "guided", "full"):
        body = result["vulkan"][preset]
        assert body["accel"] == "staged"
        assert body["cfg"] == 2.5
        assert body["base_cfg"] == 2.5
        assert body["tail_cfg"] == 1.0
        assert body["base_steps"] + body["tail_steps"] == body["steps"]
    assert "base_steps" not in result["vulkan"]["turbo"]
    assert "tail_steps" not in result["vulkan"]["turbo"]
    assert "base_cfg" not in result["vulkan"]["turbo"]
    assert "tail_cfg" not in result["vulkan"]["turbo"]
    assert result["vulkan"]["turbo"]["accel"] == "turbo"


def test_the_npu_path_never_sends_a_staged_field(tmp_path):
    result = run_js(tmp_path, request_probe_source(), PRESET_REQUEST_PROBE)
    assert result["npu"] == {
        "turbo": plain_request_body("turbo", 4),
        "hybrid": plain_request_body("hybrid", 8),
        "guided": plain_request_body("guided", 12),
        "full": plain_request_body("full", 25),
    }
    for body in result["npu"].values():
        for banned in ("base_steps", "tail_steps", "base_cfg", "tail_cfg", "cfg", "use_loras"):
            assert banned not in body, banned
        assert body["accel"] in ("turbo", "hybrid", "guided", "full")
    s = script()
    assert "function stagedRequestAllowed(state)" in s
    assert "return !!state && state.effective_engine === 'vulkan';" in s
    assert "if (!state || state.effective_engine !== 'vulkan') { return null; }" in s


def test_the_settings_patch_never_writes_the_staged_accel(tmp_path):
    s = script()
    for at in [m.start() for m in re.finditer(r"postSettings\(", s)]:
        assert "staged" not in s[at:at + 160], s[at:at + 160]
    apply = method_body(s, "async function applyQualityPreset(id)")
    assert "await postSettings({ accel: plan.accel, steps: plan.steps });" in apply
    plan = method_body(s, "function planPresetApplication(state, id)")
    assert "accel: preset.accel," in plan
    source = "\n".join([
        pure_gear_block(),
        "let currentState = { tier: '1024' };",
        "function computeDims() { return { w: 1024, h: 1024 }; }",
        function_source(s, "function aspectForSize(w, h, tier)"),
        function_source(s, "function itemSettingsPatch(item)"),
    ])
    result = run_js(tmp_path, source, """
const base = { width: 1024, height: 1024, tier: '1024' };
console.log(JSON.stringify({
  stagedHybrid: itemSettingsPatch(Object.assign({ accel: 'staged', steps: 8, base_steps: 4, tail_steps: 4 }, base)),
  stagedGuided: itemSettingsPatch(Object.assign({ accel: 'staged', steps: 12, base_steps: 4, tail_steps: 8 }, base)),
  stagedFull: itemSettingsPatch(Object.assign({ accel: 'staged', steps: 25, base_steps: 25, tail_steps: 0 }, base)),
  unknownStaged: itemSettingsPatch(Object.assign({ accel: 'staged', steps: 6, base_steps: 3, tail_steps: 3 }, base)),
  plain: itemSettingsPatch(Object.assign({ accel: 'guided', steps: 12 }, base)),
  legacy: itemSettingsPatch({ accel: '', steps: 0, width: 0, height: 0, tier: '' })
}));
""")
    assert result["stagedHybrid"]["accel"] == "hybrid"
    assert result["stagedGuided"]["accel"] == "guided"
    assert result["stagedFull"]["accel"] == "full"
    assert "accel" not in result["unknownStaged"]
    assert result["plain"]["accel"] == "guided"
    assert result["legacy"] == {}
    for patch in result.values():
        assert patch.get("accel", "none") in ("turbo", "hybrid", "guided", "full", "none")


def test_a_reproduce_on_the_npu_drops_the_staged_fields(tmp_path):
    result = run_js(tmp_path, pure_gear_block(), """
console.log(JSON.stringify({
  allowedVk: stagedRequestAllowed({ effective_engine: 'vulkan' }),
  allowedNpu: stagedRequestAllowed({ effective_engine: 'htp' }),
  allowedUnknown: stagedRequestAllowed({}),
  staged: degradeStagedBody({ accel: 'staged', steps: 12, base_steps: 4, tail_steps: 8, base_cfg: 2.5, tail_cfg: 1.0 }, 'guided'),
  unknown: degradeStagedBody({ accel: 'staged', steps: 6, base_steps: 3, tail_steps: 3 }, 'full'),
  plain: degradeStagedBody({ accel: 'guided', steps: 12 }, 'guided')
}));
""")
    assert result["allowedVk"] is True
    assert result["allowedNpu"] is False
    assert result["allowedUnknown"] is False
    assert result["staged"] == {"accel": "guided", "steps": 12}
    assert result["unknown"] == {"accel": "full", "steps": 6}
    assert result["plain"] == {"accel": "guided", "steps": 12}
    s = script()
    reproduce = method_body(s, "async function reproduceItem(item)")
    assert "if (!stagedRequestAllowed(currentState)) { degradeStagedBody(savedBody, currentState.accel || 'full'); }" in reproduce
    rerun = method_body(s, "async function rerunWithSameSeed()")
    assert "if (!stagedRequestAllowed(currentState)) { degradeStagedBody(body, currentState.accel || 'full'); }" in rerun


def test_the_preset_table_shows_the_measured_references(tmp_path):
    result = run_gear_js(tmp_path, """
console.log(JSON.stringify(QUALITY_PRESETS.map(function (p) {
  return {
    id: p.id, name: p.name, shortName: p.shortName, accel: p.accel, steps: p.steps, fourStepLora: p.fourStepLora,
    ref640: p.ref640, refFhd: p.refFhd, refFhdMin: p.refFhdMin, refFhdMax: p.refFhdMax
  };
})));
""")
    assert result == [
        {"id": "turbo", "name": "极速", "shortName": "极速", "accel": "turbo", "steps": 4, "fourStepLora": True,
         "ref640": "约 50–85 秒（实测 80.6 秒）", "refFhd": "约 5.5–7 分钟",
         "refFhdMin": 5.5, "refFhdMax": 7},
        {"id": "hybrid", "name": "均衡（4+4）", "shortName": "均衡", "accel": "hybrid", "steps": 8, "fourStepLora": True,
         "ref640": "约 3.6 分钟（实测 215.9 秒）", "refFhd": "约 20.1 分钟（实测 1204.1 秒）",
         "refFhdMin": 20.1, "refFhdMax": 20.1},
        {"id": "guided", "name": "高画质（4+8）", "shortName": "高画质", "accel": "guided", "steps": 12, "fourStepLora": True,
         "ref640": "约 4.6 分钟（实测 275.0 秒）", "refFhd": "约 26.4 分钟（实测 1583.5 秒）",
         "refFhdMin": 26.4, "refFhdMax": 26.4},
        {"id": "full", "name": "无偏", "shortName": "无偏", "accel": "full", "steps": 25, "fourStepLora": False,
         "ref640": "约 14.0 分钟（实测 838.6 秒）", "refFhd": "预计约 70–75 分钟（未实测）",
         "refFhdMin": 70, "refFhdMax": 75},
    ]
    full = result[3]
    assert "未实测" in full["refFhd"]
    assert "预计" in full["refFhd"]
    assert "约 70–75 分钟" in full["refFhd"]
    assert "实测" not in full["refFhd"].replace("未实测", "")
    for entry in result[:3]:
        assert "未实测" not in entry["refFhd"]


def test_the_long_run_confirmation_uses_the_measured_fhd_estimate(tmp_path):
    s = script()
    source = "\n".join([
        pure_gear_block(),
        "const LONG_RUN_SECONDS = 1800;",
        "function computeDims() { return { w: 1920, h: 1080 }; }",
        function_source(s, "function presetReferenceMinutes(state, engine)"),
        function_source(s, "function estimateRangeSeconds(state)"),
        function_source(s, "function longRunNeedsConfirm(estimate)"),
    ])
    result = run_js(tmp_path, source, """
const four = { name: 'moss_image_sft_4step_v2.0_rank1', ok: true };
function state(accel, steps, active) {
  return {
    accel: accel, steps: steps, stepCount: steps, aspect: '16:9', tier: 'fhd',
    effective_engine: 'vulkan', eta_seconds: 0,
    active_loras: active.map(function (n) { return { name: n }; }),
    loras: [four]
  };
}
const out = {};
const full = state('full', 25, []);
out.full = estimateRangeSeconds(full);
out.fullNeeds = longRunNeedsConfirm(out.full);
const hybrid = state('hybrid', 8, ['moss_image_sft_4step_v2.0_rank1']);
out.hybrid = estimateRangeSeconds(hybrid);
out.hybridNeeds = longRunNeedsConfirm(out.hybrid);
const guided = state('guided', 12, ['moss_image_sft_4step_v2.0_rank1']);
out.guided = estimateRangeSeconds(guided);
out.guidedNeeds = longRunNeedsConfirm(out.guided);
const npu = Object.assign(state('full', 25, []), { effective_engine: 'htp' });
out.npu = estimateRangeSeconds(npu);
out.npuNeeds = longRunNeedsConfirm(out.npu);
console.log(JSON.stringify(out));
""")
    assert result["full"] == {"low": 4200, "high": 4500}
    assert result["fullNeeds"] is True
    assert result["hybrid"] == {"low": 1206, "high": 1206}
    assert result["hybridNeeds"] is False
    assert result["guided"] == {"low": 1584, "high": 1584}
    assert result["guidedNeeds"] is False
    assert result["npu"] == {"low": 4125, "high": 5250}
    assert result["npuNeeds"] is True
    assert "const LONG_RUN_SECONDS = 1800;" in s


def test_choice_controls_share_square_radius_and_tall_touch_targets():
    text = page()
    for selector in (".chip", ".tab", ".badge", ".gear-chip"):
        body = css_rule(text, selector)
        assert "border-radius: var(--radius)" in body, selector
        assert "var(--radius-full)" not in body, selector
    small = small_screen_css()
    assert any("min-height: var(--space-7)" in body for body in css_rules(small, ".chip"))
    assert "min-height: var(--space-7)" in css_rule(text, "details.card > summary")
    assert "min-height: var(--space-7)" in css_rule(text, "#drawCountRange")
    assert "min-height: var(--space-7)" in css_rule(text, "#drawCountInput")
    assert "min-height: var(--space-7)" in css_rule(text, ".tab")


def test_draw_count_clamps_and_locks_under_fixed_seed_or_run(tmp_path):
    s = script()
    assert "'countChips'" not in re.search(r"const groups = \[(.*?)\];", s, re.S).group(1)
    source = "\n".join([
        "const MAX_DRAW_COUNT = 8;",
        function_source(s, "function clampDrawCount(value)"),
        "let drawCount = 6;",
        "let choicesLocked = false;",
        "let longConfirm = null;",
        "const seedInput = { value: '' };",
        "const drawCountRange = { value: '1', disabled: false };",
        "const drawCountInput = { value: '1', disabled: false };",
        "const countHint = { hidden: true };",
        "const go = { textContent: '' };",
        function_source(s, "function readSeedInput()"),
        function_source(s, "function goLabel()"),
        function_source(s, "function syncCountChoice()"),
    ])
    result = run_js(tmp_path, source, """
const clamps = [-3, 0, 1, 4, 7, 8, 99, 'abc', NaN, null, undefined, '6'].map(function (v) { return clampDrawCount(v); });
syncCountChoice();
const freeSix = { count: drawCount, range: drawCountRange.value, num: drawCountInput.value, rDis: drawCountRange.disabled, nDis: drawCountInput.disabled, hint: countHint.hidden, label: go.textContent };
seedInput.value = '2024';
syncCountChoice();
const fixedOn = { count: drawCount, range: drawCountRange.value, num: drawCountInput.value, rDis: drawCountRange.disabled, nDis: drawCountInput.disabled, hint: countHint.hidden, label: go.textContent };
seedInput.value = '';
syncCountChoice();
const unfixed = { rDis: drawCountRange.disabled, nDis: drawCountInput.disabled, hint: countHint.hidden };
drawCount = 3;
choicesLocked = true;
syncCountChoice();
const lockedRun = { rDis: drawCountRange.disabled, nDis: drawCountInput.disabled, range: drawCountRange.value, num: drawCountInput.value };
choicesLocked = false;
syncCountChoice();
const unlockedAfterRun = { rDis: drawCountRange.disabled, nDis: drawCountInput.disabled, range: drawCountRange.value, num: drawCountInput.value, label: go.textContent };
console.log(JSON.stringify({ clamps: clamps, freeSix: freeSix, fixedOn: fixedOn, unfixed: unfixed, lockedRun: lockedRun, unlockedAfterRun: unlockedAfterRun }));
""")
    assert result["clamps"] == [1, 1, 1, 4, 7, 8, 8, 1, 1, 1, 1, 6]
    assert result["freeSix"] == {"count": 6, "range": "6", "num": "6", "rDis": False, "nDis": False, "hint": True, "label": "抽 6 张"}
    assert result["fixedOn"] == {"count": 1, "range": "1", "num": "1", "rDis": True, "nDis": True, "hint": False, "label": "出图"}
    assert result["unfixed"] == {"rDis": False, "nDis": False, "hint": True}
    assert result["lockedRun"] == {"rDis": True, "nDis": True, "range": "3", "num": "3"}
    assert result["unlockedAfterRun"] == {"rDis": False, "nDis": False, "range": "3", "num": "3", "label": "抽 3 张"}


def test_aspect_group_sits_under_stage_box_and_frame_follows_display_dims():
    text = page()
    stage_card = stage_card_block()
    order = ['id="stageBox"', 'id="aspectGroup"', 'id="meter"', 'id="shotActions"', 'id="seedLine"', 'id="reproHint"', 'id="batchStrip"', 'id="status"']
    positions = [stage_card.index(token) for token in order]
    assert positions == sorted(positions)
    stage_card_dom = stage_card[:stage_card.index('</section>')] if '</section>' in stage_card else stage_card
    assert stage_card_dom.index('id="stageBox"') < stage_card_dom.index('id="aspectGroup"') < stage_card_dom.index('id="meter"')
    assert 'id="aspectChips"' in stage_card
    assert 'id="aspectChips"' not in composer_block()
    assert "let displayDims = null;" in script()
    s = script()
    fit = method_body(s, "function fitPreviewFrame()")
    assert "runningDims || displayDims || computeDims(currentState.aspect, currentState.tier)" in fit
    assert "stageFrame.style.width" in fit and "stageFrame.style.height" in fit
    show = method_body(s, "function showRatioPreview(resetImage)")
    assert show.index("displayDims = null;") < show.index("computeDims(currentState.aspect, currentState.tier)")
    assert "fitPreviewFrame();" in show
    assert "showRatioPreview(true)" not in show
    item = method_body(s, "function showItemInStage(item)")
    assert "item.width > 0 && item.height > 0" in item
    assert "displayDims = { w: Number(item.width), h: Number(item.height) };" in item
    assert "aspectForSize(w, h)" in item and "ratioDims" in item and "ratioBox" in item
    assert "setActive('aspectChips', 'data-aspect'" in item
    assert "fitPreviewFrame();" in item
    assert "postSettings(" not in item and "fetch(" not in item
    box_css = css_rule(small_screen_css(), ".stage-box")
    min_h = re.search(r"min-height:\s*(\d+)px", box_css)
    assert min_h and int(min_h.group(1)) >= 120
    assert "vh" in box_css
    reveal = method_body(s, "function revealStageCard()")
    assert "matchMedia('(max-width: 759px)')" in reveal and "stageCard.scrollIntoView" in reveal
    assert "'nearest'" in reveal
    assert "white-space: nowrap" in css_rule(text, ".ratio-dims")
    assert 'placeholder="写一句想看什么：黄昏的海边灯塔，电影感逆光"' in text
    assert "flex-shrink: 0" in css_rule(text, ".fav-pane > .card")


def test_gear_linkage_syncs_all_chip_groups_and_manual_edits_clear_presets(tmp_path):
    s = script()
    render = method_body(s, "function renderGear()")
    assert "setActive('gearChips', 'data-gear', active);" in render
    assert "setActive('accelChips', 'data-accel', currentState.accel || 'full');" in render
    assert "setActive('stepChips', 'data-steps', steps);" in render
    apply = method_body(s, "async function applyQualityPreset(id)")
    assert "renderGear();" in apply
    acc_pos = apply.index("currentState.accel = plan.accel;")
    post_pos = apply.index("await postSettings({ accel: plan.accel, steps: plan.steps });")
    assert acc_pos < apply.index("renderGear();", acc_pos) < post_pos < apply.index("renderGear();", post_pos)
    choose = method_body(s, "function choose(key, value, containerId, attr)")
    assert "if (key === 'steps' || key === 'accel') { customGearLocked = false; }" in choose
    lora_click = method_body(s, "document.getElementById('loraChips').addEventListener('click'")
    assert "customGearLocked = false;" in lora_click
    assert "renderGear();" in lora_click
    apply_settings = method_body(s, "function applySettings(data, meta)")
    assert "renderLoras(data);" in apply_settings and "renderGear();" in apply_settings

    source = "\n".join([
        pure_gear_block(),
        "let customGearLocked = false;",
        "let currentState = { effective_engine: 'vulkan' };",
        "const chipStore = {};",
        "function FakeChip(attr, val) { this.attrs = {}; this.attrs[attr] = String(val); this.on = false; this.pressed = 'false'; const self = this; this.classList = { toggle: function (cls, flag) { if (cls === 'active') { self.on = !!flag; } } }; }",
        "FakeChip.prototype.getAttribute = function (k) { return this.attrs[k]; };",
        "FakeChip.prototype.setAttribute = function (k, v) { if (k === 'aria-pressed') { this.pressed = String(v); } this.attrs[k] = String(v); };",
        "function register(container, attr, values) { chipStore['#' + container + ' .chip'] = values.map(function (v) { return new FakeChip(attr, v); }); }",
        "const document = { querySelectorAll: function (sel) { return chipStore[sel] || []; } };",
        "register('gearChips', 'data-gear', ['turbo', 'hybrid', 'guided', 'full', 'custom']);",
        "register('stepChips', 'data-steps', [4, 8, 12, 16, 25]);",
        "register('accelChips', 'data-accel', ['turbo', 'hybrid', 'guided', 'full']);",
        function_source(s, "function setActive(containerId, attr, value)"),
    ])
    result = run_js(tmp_path, source, """
function st(accel, steps, active, loras) {
  return { accel: accel, steps: steps, active_loras: active.map(function (n) { return { name: n }; }), loras: loras || [] };
}
function activeVals(container, attr) {
  return chipStore['#' + container + ' .chip'].filter(function (c) { return c.on; }).map(function (c) { return c.attrs[attr]; });
}
function pressedOk(container) {
  return chipStore['#' + container + ' .chip'].every(function (c) { return c.pressed === (c.on ? 'true' : 'false'); });
}
function paint(state) {
  const inferred = inferGearId(state);
  const activeId = resolveGearId(inferred, false);
  setActive('gearChips', 'data-gear', activeId);
  setActive('stepChips', 'data-steps', state.steps);
  setActive('accelChips', 'data-accel', state.accel);
  return {
    inferred: inferred, activeGear: activeId,
    gearOn: activeVals('gearChips', 'data-gear'),
    stepOn: activeVals('stepChips', 'data-steps'),
    accelOn: activeVals('accelChips', 'data-accel'),
    pressedOk: pressedOk('gearChips') && pressedOk('stepChips') && pressedOk('accelChips'),
    hint: gearSummaryFor(state, activeId, 'vulkan')
  };
}
const four = { name: 'moss_image_sft_4step_v2.0_rank1', ok: true };
const out = { presets: {}, manualStep: null, manualAccel: null };
for (const id of ['turbo', 'hybrid', 'guided', 'full']) {
  const plan = planPresetApplication(st('full', 25, [], [four]), id);
  const cleanActive = [];
  if (!plan.fallback && plan.fourStepLora) { cleanActive.push(plan.fourStepLora); }
  out.presets[id] = paint(st(plan.accel, plan.steps, cleanActive, [four]));
}
out.manualStep = paint(st('hybrid', 16, ['moss_image_sft_4step_v2.0_rank1'], [four]));
out.manualAccel = paint(st('turbo', 8, ['moss_image_sft_4step_v2.0_rank1'], [four]));
console.log(JSON.stringify(out));
""")
    expected = {"turbo": (4, "turbo"), "hybrid": (8, "hybrid"), "guided": (12, "guided"), "full": (25, "full")}
    for gid, (steps, accel) in expected.items():
        p = result["presets"][gid]
        assert p["inferred"] == gid and p["activeGear"] == gid
        assert p["gearOn"] == [gid]
        assert p["stepOn"] == [str(steps)]
        assert p["accelOn"] == [accel]
        assert p["pressedOk"] is True
        if gid in ("hybrid", "guided"):
            assert "staged base" in p["hint"] and "tail" in p["hint"] and "cfg" in p["hint"].lower()
            assert p["hint"].index("staged base ") < p["hint"].index("FHD 实测参考")
    assert "staged base 4/tail 4" in result["presets"]["hybrid"]["hint"]
    assert "staged base 4/tail 8" in result["presets"]["guided"]["hint"]
    assert "无 LoRA 权重影响 · base 25 步 CFG 2.5" in result["presets"]["full"]["hint"]
    assert "staged" not in result["presets"]["full"]["hint"]
    assert result["presets"]["full"]["hint"].count("base 25") == 1
    for key, step_val, accel_val in (("manualStep", 16, "hybrid"), ("manualAccel", 8, "turbo")):
        m = result[key]
        assert m["inferred"] == "custom" and m["activeGear"] == "custom"
        for preset_id in ("turbo", "hybrid", "guided", "full"):
            assert preset_id not in m["gearOn"]
        assert m["stepOn"] == [str(step_val)]
        assert m["accelOn"] == [accel_val]
        assert m["pressedOk"] is True


def test_tap_highlight_focus_and_blur_leave_no_click_residue(tmp_path):
    text = page()
    assert "* { -webkit-tap-highlight-color: transparent; }" in text
    style = text[text.index("<style>") + len("<style>"):text.index("</style>")]
    focus_rules = [(m.group(1), m.group(2)) for m in re.finditer(r"([^{}]+)\{([^}]*)\}", style) if ":focus" in m.group(1)]
    assert focus_rules
    non_visible = [(sels, body) for sels, body in focus_rules if ":focus-visible" not in sels]
    assert non_visible
    for sels, body in non_visible:
        assert "outline: none" in body
        assert "2px" not in body
    for selector in ("button:focus", ".chip:focus", ".tab:focus", "a.save:focus", ".batch-slot:focus", "summary:focus"):
        assert any(selector in sels for sels, _ in non_visible), selector
    visible = [body for sels, body in focus_rules if ":focus-visible" in sels]
    assert any("outline: 2px solid var(--border-strong)" in body and "outline-offset: 2px" in body for body in visible)
    s = script()
    close = method_body(s, "function closeLightbox()")
    assert "blurNonInput(document.activeElement);" in close
    assert close.count("blurNonInput(") >= 2
    for name in ("async function refreshStrip()", "function renderFavorites(list)", "function showSlotInStage(index)"):
        block = method_body(s, name)
        assert "blurNonInput(" in block, name
        assert block.index("blurNonInput(") > block.index("showItemInStage(slot.item)" if "showSlotInStage" in name else "openLightbox(url, item.name, item)")
    source = function_source(s, "function blurNonInput(el)")
    result = run_js(tmp_path, source, """
function fake(tag, type) {
  return { tagName: tag, type: type || '', blurred: false, blur: function () { this.blurred = true; } };
}
const els = {
  button: fake('BUTTON'),
  link: fake('A'),
  textarea: fake('TEXTAREA', 'textarea'),
  text: fake('INPUT', 'text'),
  number: fake('INPUT', 'number'),
  range: fake('INPUT', 'range')
};
Object.keys(els).forEach(function (k) { blurNonInput(els[k]); });
blurNonInput(null);
blurNonInput({ tagName: 'DIV' });
const out = {};
Object.keys(els).forEach(function (k) { out[k] = els[k].blurred; });
console.log(JSON.stringify(out));
""")
    assert result == {"button": True, "link": True, "textarea": False, "text": False, "number": False, "range": False}


def test_mixed_ratio_images_are_never_cropped_or_forced_square():
    text = page()
    for selector in ("#strip img", ".fav-card img", ".batch-slot img"):
        rule = css_rule(text, selector)
        assert "aspect-ratio" not in rule, (selector, rule)
        assert "object-fit: cover" not in rule, (selector, rule)
        assert "width: 100%" in rule and "height: auto" in rule and "object-fit: contain" in rule, (selector, rule)
    assert "max-height: 96px" in css_rule(text, ".batch-slot img")
    assert "max-height: 36vh" in css_rule(text, ".fav-card img")
    lb = css_rule(text, ".lightbox-stage img")
    assert "max-width: 100%" in lb and "max-height: 100%" in lb and "object-fit: contain" in lb
    assert "aspect-ratio" not in lb and not re.search(r"(?<!-)width:|(?<!-)height:", lb)
    assert "object-fit: contain" in css_rule(text, ".frame img")
    assert "align-items: start" in css_rule(text, "#strip")
    assert "grid-template-columns: repeat(2, minmax(0, 1fr))" in css_rule(small_screen_css(), "#strip")
    assert "grid-column: 1 / -1" in css_rule(text, ".gallery-head")
    s = script()
    for name in ("async function refreshStrip()", "function renderFavorites(list)", "function markSlotDone(index, item)"):
        body = method_body(s, name)
        assert "item.width > 0 && item.height > 0" in body, name
        assert "style.aspectRatio" in body, name
        assert "'auto'" in body, name


def test_tier_labels_map_consistently_across_views(tmp_path):
    s = script()
    table_text = re.search(r"const TIER_LABELS = \{.*?\};", s, re.S).group(0)
    source = "\n".join([
        table_text,
        "const ACCEL_LABELS = { 'full': '精细画质' };",
        function_source(s, "function favMetaLine(item)"),
    ])
    tiers = ["512", "768", "1024", "hd", "fhd", "2k"]
    result = run_js(tmp_path, source, """
const tiers = ['512', '768', '1024', 'hd', 'fhd', '2k'];
const labels = {};
const lines = {};
for (const t of tiers) {
  labels[t] = TIER_LABELS[t];
  lines[t] = favMetaLine({ tier: t, steps: 8, width: 800, height: 600, accel: 'full' });
}
console.log(JSON.stringify({ labels: labels, lines: lines, table: TIER_LABELS }));
""")
    assert result["labels"] == {
        "512": "512 快速",
        "768": "768 均衡",
        "1024": "1K",
        "hd": "1K",
        "fhd": "FHD",
        "2k": "2K",
    }
    for t in tiers:
        assert result["labels"][t] in result["lines"][t]
        assert "MP" not in result["lines"][t]
    assert result["table"] == result["labels"]
    assert "TIER_LABELS[item.tier] || item.tier" in method_body(s, "function favMetaLine(item)")
    strip = method_body(s, "async function refreshStrip()")
    assert "TIER_LABELS[item.tier] || item.tier" in strip
    show = method_body(s, "function showRatioPreview(resetImage)")
    assert "TIER_LABELS[currentState.tier]" in show
    block = re.search(r'id="tierChips"(.*?)</div>', page(), re.S).group(1)
    assert re.findall(r">([^<]+)</button>", block) == ["512 快速", "768 均衡", "1K", "FHD", "2K", "1K", "FHD"]
    buttons = re.findall(r"<button[^>]*>", block)
    assert len(buttons) == 7
    for tag in buttons:
        t = re.search(r'data-tier="([^"]+)"', tag).group(1)
        title = re.search(r'title="([^"]+)"', tag)
        aria = re.search(r'aria-label="([^"]+)"', tag)
        assert title and aria, tag
        assert title.group(1) == result["labels"][t], tag
        assert aria.group(1) == result["labels"][t], tag


def test_the_fourth_preset_is_unbiased_and_gear_chips_show_short_names(tmp_path):
    text = page()
    assert (chr(0x6781) + chr(0x81f4)) not in text
    s = script()
    result = run_gear_js(tmp_path, """
const full = QUALITY_PRESETS.filter(function (p) { return p.id === 'full'; })[0];
console.log(JSON.stringify({
  names: QUALITY_PRESETS.map(function (p) { return [p.id, p.name, p.shortName]; }),
  customShort: CUSTOM_GEAR.shortName,
  full: { steps: full.steps, baseSteps: full.baseSteps, tailSteps: full.tailSteps, fourStepLora: full.fourStepLora, stagedUseLoras: full.stagedUseLoras, stagedCfg: full.stagedCfg, baseCfg: full.baseCfg, desc: full.desc, note: full.note }
}));
""")
    assert result["names"] == [
        ["turbo", "极速", "极速"],
        ["hybrid", "均衡（4+4）", "均衡"],
        ["guided", "高画质（4+8）", "高画质"],
        ["full", "无偏", "无偏"],
    ]
    assert result["customShort"] == "自定义"
    full = result["full"]
    assert full["steps"] == 25 and full["baseSteps"] == 25 and full["tailSteps"] == 0
    assert full["fourStepLora"] is False and full["stagedUseLoras"] is False
    assert full["stagedCfg"] == 2.5 and full["baseCfg"] == 2.5
    assert "base 25" in full["desc"] and "CFG2.5" in full["desc"] and "无加速 LoRA" in full["desc"]
    assert "use_loras:false" in full["note"] and "不启用加速 LoRA" in full["note"] and "不受 LoRA 权重影响" in full["note"]
    build = method_body(s, "function buildGearChips()")
    assert "gear.shortName || gear.name" in build
    assert "btn.title" in build and "refFhd" in build
