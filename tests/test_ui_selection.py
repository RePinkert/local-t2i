import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "src" / "device" / "index.html"
VENDOR_ANIME = ROOT / "src" / "device" / "vendor" / "anime.min.js"
STORE = ROOT / "src" / "apk" / "node" / "com" / "at2i" / "node" / "ModelStore.java"
SERVER = ROOT / "src" / "apk" / "node" / "com" / "at2i" / "node" / "NodeServer.java"
VK_STORE = ROOT / "src" / "apk" / "node" / "com" / "at2i" / "node" / "vk" / "CompiledStore.java"


def page():
    return PAGE.read_text(encoding="utf-8")


def script():
    text = page()
    start = text.index("<script>")
    return text[start:text.index("</script>", start)]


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


def css_rule(text, selector):
    match = re.search(re.escape(selector) + r"\s*\{([^}]*)\}", text)
    assert match, selector
    return match.group(1)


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


def pure_gear_block():
    text = script()
    match = re.search(r"(const STEP_CHOICES = .*?)\nfunction computeWaterfallLayout", text, re.S)
    assert match
    block = match.group(1)
    assert "currentState" not in block
    assert "document." not in block
    return "const ACCEL_LABELS = { 'turbo': '极速直出', 'hybrid': '分段精修', 'guided': '均衡引导', 'full': '精细画质', 'staged': '分段采样' };\n" + block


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


def run_gear_js(tmp_path, body):
    return run_js(tmp_path, pure_gear_block(), body)


def test_offline_anime_vendor_bundle_is_present_clean_and_guarded():
    assert VENDOR_ANIME.is_file()
    raw = VENDOR_ANIME.read_text(encoding="utf-8")
    assert len(raw) > 10000
    assert "/*" not in raw
    text = page()
    assert '<script src="/vendor/anime.min.js"></script>' in text
    s = script()
    assert "typeof window.anime === 'function'" in s
    assert "prefers-reduced-motion: reduce" in s
    assert "spring(1," in s


def test_motion_helpers_cover_all_four_signature_moments():
    text = page()
    s = script()
    assert 'id="paramDropdown"' in text
    assert 'id="paramDropdownBackdrop"' in text
    assert 'data-dropdown="aspect"' in text
    assert 'data-dropdown="tier"' in text
    assert 'data-dropdown="count"' in text
    assert 'id="paramAdvBtn" data-sheet-section="advanced"' in text
    assert 'id="paramTierIcon"' in text
    assert 'id="paramAspectRect"' in text
    assert "'param-dropdown-code'" in s
    assert "'param-dropdown-check'" in s
    strip_css_start = text.index(".param-strip {")
    strip_css = text[strip_css_start:text.index("}", strip_css_start)]
    assert "display: flex" in strip_css
    assert "window.at2iHandleBack = function" in s
    assert "function computeNodeProgress(" in s
    assert "function renderNodePipeline(" in s
    assert 'id="dockNodes"' in text
    assert 'id="customAccelGuide"' in text
    assert 'class="accel-card-desc"' in text
    assert "nodeInfo.pct + '%'" not in s
    assert "container.clientLeft" in s
    for fn in ("function movePillIndicator(", "function setGeneratingMotion(", "function animateShotReveal(", "function openParamDropdown(", "function closeParamDropdown(", "function openParamSheet(", "function closeParamSheet(", "function layoutWaterfall(", "function openLightbox(", "function closeLightbox("):
        assert fn in s, fn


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


def test_a_tier_only_settings_patch_reaches_the_vulkan_store():
    server = SERVER.read_text(encoding="utf-8")
    body = method_body(server, "private TinyHttp.Answer updateSettings")
    gate = re.search(r"if \(patch != null && \(patch\.has\(\"quant\"\).*?\)\s*\{", body, re.S).group(0)
    assert 'patch.has("tier")' in gate
    assert 'vkPatch.put("tier"' in body
    assert '"2k".equals(patch.optString("tier"))' in body


def test_an_unknown_tier_is_rejected_instead_of_becoming_512():
    server = SERVER.read_text(encoding="utf-8")
    update = method_body(server, "private TinyHttp.Answer updateSettings")
    assert 'isKnownTier(patch.optString("tier"))' in update
    assert 'isKnownTier(patch.optString("vk_tier"))' in update
    generate = method_body(server, "private TinyHttp.Answer generateVulkan")
    assert "isKnownTier(reqTier)" in generate


def test_the_tier_chips_are_scoped_by_the_effective_engine():
    text = script()
    assert "const engine = btn.getAttribute('data-engine');" in text
    assert "containerId === 'tierChips' && engine && engine !== eng" in text
    assert "const tierValue = (effEng === 'vulkan' && data.vk && data.vk.tier) ? data.vk.tier : data.tier;" in text


def test_navigation_has_three_studio_tabs_with_spring_indicator_and_theme_switch():
    text = page()
    nav = re.search(r'<nav class="tabbar"[^>]*>(.*?)</nav>', text, re.S).group(1)
    tabs = re.findall(r'data-tab="([^"]+)"[^>]*>([^<]+)</button>', nav)
    assert tabs == [("create", "创作"), ("gallery", "画廊"), ("perf", "设备")]
    assert 'id="tabIndicator"' in nav
    assert 'id="paneFav"' not in text
    assert chip_values("themeChips", "data-theme-choice") == ["system", "dark", "light"]
    assert ':root[data-theme="dark"]' in text
    assert 'applyThemeChoice(' in script()


def test_create_layout_has_hero_canvas_batch_overlay_three_control_rows_and_bottom_dock():
    text = page()
    stage_box = text[text.index('id="stageBox"'):text.index('id="shotActions"')]
    assert 'id="stageFrame"' in stage_box
    assert 'id="stageAura"' in stage_box
    assert 'id="batchStrip"' in stage_box
    assert 'class="batch-overlay"' in stage_box
    composer = text[text.index('<div class="composer">'):text.index('<section class="gallery-pane"')]
    order = ['id="prompt"', 'id="gearTrack"', 'id="accelHint"', 'id="paramStrip"']
    positions = [composer.index(tok) for tok in order]
    assert positions == sorted(positions)
    for token in ('id="aspectChips"', 'id="tierChips"', 'id="stepChips"', 'id="accelChips"', 'id="checkpointGroup"', 'id="loraGroup"', 'id="seedGroup"'):
        assert token not in composer
        assert token in text[text.index('id="paramSheetBackdrop"'):]
    dock = text[text.index('id="actionDock"'):text.index('id="notice"')]
    for token in ('id="meter"', 'id="bar"', 'id="dockShimmer"', 'id="dockLive"', 'id="meterStep"', 'id="meterEta"', 'id="go"', 'id="cancelBtn"', 'id="again"'):
        assert token in dock
    small = small_screen_css()
    assert "body.has-banner .stage-box" not in text
    stage_css = css_rule(small, ".stage-box")
    min_h = re.search(r"min-height:\s*(\d+)px", stage_css)
    assert min_h and int(min_h.group(1)) >= 260


def test_bottom_sheet_contains_all_parameter_sections_and_aspect_svg_icons():
    text = page()
    sheet = text[text.index('id="paramSheetBackdrop"'):text.index('id="loraTriggerModal"')]
    for sid in ("sheetSectionAspect", "sheetSectionTier", "sheetSectionCount", "customGearGroup", "checkpointGroup", "loraGroup", "seedGroup"):
        assert ('id="' + sid + '"') in sheet, sid
    assert sheet.count('class="aspect-svg"') == 7
    assert 'data-badge="仅加速"' in sheet


def test_no_dock_class_reclaims_bottom_padding_on_non_create_tabs():
    text = page()
    assert "body.no-dock .viewport" in text
    assert "document.body.classList.toggle('no-dock', target !== 'create');" in script()


@pytest.mark.parametrize(
    "preset_id,name,steps,vk_tier,htp_tier,vk_passes,base_steps,tail_steps,use_loras",
    [
        ("turbo", "加速", 4, "1024", "hd", 4, None, None, True),
        ("hybrid", "标准", 8, "768", "hd", 12, 4, 4, True),
        ("guided", "强引导", 12, "768", "hd", 18, 6, 6, True),
        ("full", "原生", 25, "512", "hd", 50, 25, 0, False),
    ],
)
def test_preset_specification_pareto_tier_and_pass_count(
    tmp_path, preset_id, name, steps, vk_tier, htp_tier, vk_passes, base_steps, tail_steps, use_loras
):
    result = run_gear_js(
        tmp_path,
        """
const four = { name: 'moss_image_sft_4step_v2.0_rank1', ok: true };
const p = presetById(%s);
const planVk = planPresetApplication({ effective_engine: 'vulkan', accel: 'full', steps: 25, active_loras: [], loras: [four] }, %s);
const planHtp = planPresetApplication({ effective_engine: 'htp', accel: 'full', steps: 25, active_loras: [], loras: [four] }, %s);
const active = p.fourStepLora ? [{ name: four.name }] : [];
const summary = gearSummaryFor({ effective_engine: 'vulkan', accel: p.accel, steps: p.steps, active_loras: active, loras: [four] }, p.id, 'vulkan');
console.log(JSON.stringify({
  name: p.name, steps: p.steps, baseSteps: p.baseSteps === undefined ? null : p.baseSteps,
  tailSteps: p.tailSteps === undefined ? null : p.tailSteps,
  useLoras: p.stagedUseLoras !== undefined ? p.stagedUseLoras : p.useLoras,
  vkPasses: presetPassCountFor(p, 'vulkan'),
  planVkTier: planVk.tier, planHtpTier: planHtp.tier, summary: summary
}));
""" % (json.dumps(preset_id), json.dumps(preset_id), json.dumps(preset_id)),
    )
    assert result["name"] == name
    assert result["steps"] == steps
    assert result["baseSteps"] == base_steps
    assert result["tailSteps"] == tail_steps
    assert result["useLoras"] is use_loras
    assert result["vkPasses"] == vk_passes
    assert result["planVkTier"] == vk_tier
    assert result["planHtpTier"] == htp_tier
    for banned in ("CFG", "pass", "实测"):
        assert banned not in result["summary"]


@pytest.mark.parametrize(
    "tier,accel,preset_id,engine,expected",
    [
        ("2k", "turbo", "turbo", "vulkan", False),
        ("2k", "hybrid", "hybrid", "vulkan", True),
        ("2k", "guided", "guided", "vulkan", True),
        ("2k", "full", "full", "vulkan", True),
        ("2k", "turbo", "custom", "vulkan", False),
        ("2k", "full", "custom", "vulkan", True),
        ("1024", "hybrid", "hybrid", "vulkan", False),
        ("fhd", "guided", "guided", "vulkan", False),
        ("768", "full", "full", "vulkan", False),
        ("fhd", "full", "full", "htp", False),
    ],
)
def test_two_k_oom_guard_matrix(tmp_path, tier, accel, preset_id, engine, expected):
    result = run_gear_js(
        tmp_path,
        "console.log(JSON.stringify(isTwoKBlocked(%s, %s, %s, %s)));"
        % (json.dumps(tier), json.dumps(accel), json.dumps(preset_id), json.dumps(engine)),
    )
    assert result is expected


@pytest.mark.parametrize(
    "accel,steps,active,loras,expected_id",
    [
        ("turbo", 4, ["moss_image_sft_4step_v2.0_rank1"], ["moss_image_sft_4step_v2.0_rank1"], "turbo"),
        ("hybrid", 8, ["moss_image_sft_4step_v2.0_rank1"], ["moss_image_sft_4step_v2.0_rank1"], "hybrid"),
        ("guided", 12, ["moss_image_sft_4step_v2.0_rank1"], ["moss_image_sft_4step_v2.0_rank1"], "guided"),
        ("full", 25, [], ["moss_image_sft_4step_v2.0_rank1"], "full"),
        ("turbo", 4, ["moss_image_sft_4step_v2.0_rank1", "watercolor_style"], ["moss_image_sft_4step_v2.0_rank1", "watercolor_style"], "turbo"),
        ("turbo", 8, [], [], "turbo"),
        ("turbo", 8, ["moss_image_sft_8step_v1.0_rank1"], ["moss_image_sft_8step_v1.0_rank1"], "custom"),
        ("hybrid", 16, ["moss_image_sft_4step_v2.0_rank1"], ["moss_image_sft_4step_v2.0_rank1"], "custom"),
        ("full", 25, ["moss_image_sft_4step_v2.0_rank1"], ["moss_image_sft_4step_v2.0_rank1"], "custom"),
        ("guided", 12, ["watercolor_style"], ["moss_image_sft_4step_v2.0_rank1", "watercolor_style"], "custom"),
    ],
)
def test_gear_state_inference_cases(tmp_path, accel, steps, active, loras, expected_id):
    result = run_gear_js(
        tmp_path,
        """
const st = {
  accel: %s, steps: %d,
  active_loras: %s.map(function (n) { return { name: n }; }),
  loras: %s.map(function (n) { return { name: n, ok: true }; })
};
console.log(JSON.stringify(inferGearId(st)));
""" % (json.dumps(accel), steps, json.dumps(active), json.dumps(loras)),
    )
    assert result == expected_id


def test_a_preset_never_auto_enables_the_old_eight_step_lora(tmp_path):
    result = run_gear_js(tmp_path, """
const four = { name: 'moss_image_sft_4step_v2.0_rank1', ok: true };
const legacy = { name: 'moss_image_sft_8step_v1.0_rank1', ok: true };
function st(accel, steps, active, loras) {
  return { effective_engine: 'vulkan', accel: accel, steps: steps, active_loras: active.map(function (n) { return { name: n }; }), loras: loras || [] };
}
function p(state, id) {
  const r = planPresetApplication(state, id);
  return { accel: r.accel, steps: r.steps, tier: r.tier, fallback: r.fallback, on: r.togglesOn, off: r.togglesOff };
}
console.log(JSON.stringify({
  only_legacy: p(st('full', 25, [], [legacy]), 'turbo'),
  active_legacy_with_four: p(st('full', 25, [legacy.name], [legacy, four]), 'guided'),
  full: p(st('turbo', 4, [four.name], [four]), 'full')
}));
""")
    assert result["only_legacy"] == {"accel": "turbo", "steps": 8, "tier": "1024", "fallback": True, "on": [], "off": []}
    assert result["active_legacy_with_four"] == {"accel": "guided", "steps": 12, "tier": "768", "fallback": False, "on": ["moss_image_sft_4step_v2.0_rank1"], "off": ["moss_image_sft_8step_v1.0_rank1"]}
    assert result["full"] == {"accel": "full", "steps": 25, "tier": "512", "fallback": False, "on": [], "off": ["moss_image_sft_4step_v2.0_rank1"]}


@pytest.mark.parametrize(
    "width,min_cols,max_cols",
    [
        (360, 2, 2),
        (394, 2, 2),
        (580, 2, 2),
        (760, 3, 4),
        (1024, 3, 5),
        (1280, 4, 5),
    ],
)
def test_waterfall_layout_responsive_columns_and_shortest_placement(tmp_path, width, min_cols, max_cols):
    s = script()
    source = function_source(s, "function computeWaterfallLayout(items, containerWidth, opts)")
    result = run_js(
        tmp_path,
        source,
        """
const items = [
  { width: 768, height: 1360 },
  { width: 1360, height: 768 },
  { width: 1024, height: 1024 },
  { width: 880, height: 1184 },
  { width: 1184, height: 880 },
  { width: 832, height: 1248 }
];
console.log(JSON.stringify(computeWaterfallLayout(items, %d, { gap: 10, padX: 0, padY: 4 })));
""" % width,
    )
    assert min_cols <= result["cols"] <= max_cols
    assert len(result["items"]) == 6
    assert result["totalH"] > 0
    for pos in result["items"]:
        assert pos["left"] >= 0
        assert pos["left"] + pos["w"] <= width + 2
        assert pos["h"] > 0


def test_waterfall_shortest_column_math_places_third_card_under_shorter_column(tmp_path):
    s = script()
    source = function_source(s, "function computeWaterfallLayout(items, containerWidth, opts)")
    result = run_js(tmp_path, source, """
const items = [
  { width: 768, height: 1360 },
  { width: 1360, height: 768 },
  { width: 1024, height: 1024 }
];
console.log(JSON.stringify(computeWaterfallLayout(items, 370, { gap: 10, padX: 0, padY: 4 })));
""")
    assert result["cols"] == 2
    assert result["items"][0]["left"] == 0
    assert result["items"][1]["left"] > 0
    assert result["items"][2]["left"] == result["items"][1]["left"]
    assert result["items"][2]["top"] == result["items"][1]["top"] + result["items"][1]["h"] + 10
    assert "new ResizeObserver(" in s


def test_lightbox_supports_universal_reproduce_and_gallery_delete():
    text = page()
    lb = text[text.index('id="lightbox"'):text.index('<script>')]
    for token in ('id="lbReproBtn"', 'id="lbFavBtn"', 'id="lbAlbumBtn"', 'id="lbShareBtn"', 'id="lbDeleteBtn"', 'id="lbCloseBtn"', 'id="lbCopyPromptBtn"', 'id="lightboxPrompt"', 'id="lightboxMeta"'):
        assert token in lb, token
    prompt_css_start = text.index(".lightbox-prompt {")
    prompt_css = text[prompt_css_start:text.index("}", prompt_css_start)]
    assert "-webkit-line-clamp" not in prompt_css
    assert "overflow-y: auto" in prompt_css
    assert "user-select: text" in prompt_css
    assert "white-space: pre-wrap" in prompt_css
    s = script()
    assert "'/gallery/delete'" in s
    assert "function deleteGalleryItem(item)" in s
    assert "async function copyPromptText(text)" in s
    assert "window.android.copyText" in s
    assert "deleteArmedName" in s
    assert "reproduceItem(activeLightboxItem)" in s


def test_developer_telemetry_replaces_cpu_cores_with_real_npu_breakdown_and_storage(tmp_path):
    text = page()
    assert 'id="cpuCores"' not in text
    assert 'id="perfNpuCard"' not in text
    assert 'id="devBreakdownBar"' in text
    assert 'id="devTeCacheBadge"' in text
    assert 'id="powerTempChart"' in text
    assert 'id="storageCard"' in text
    assert ".sheet-section input[type=\"text\"]" in text
    assert "满电外接供电" in text
    assert 'id="storageCleanupBtn"' in text
    s = script()
    assert "'/dev/runs'" in s
    assert "'/dev/runs/'" in s
    assert "'/storage'" in s
    assert "'/storage/cleanup'" in s
    source = function_source(s, "function aggregateDitBreakdown(trace)")
    result = run_js(tmp_path, source, """
const b = aggregateDitBreakdown({
  phases: {
    te_cache_hit: true,
    w8_switch_ms: 340,
    dit_steps: [
      { cond_chunks: [{ linear_ms: 3000, attn_ms: 2000, attn_softmax_ms: 500, clip_pct: 0.03, nan: 0 }],
        uncond_chunks: [{ linear_ms: 3100, attn_ms: 2100, attn_softmax_ms: 450, clip_pct: 0.05, nan: 0 }] }
    ],
    vae_total_ms: 6000
  },
  summary: { total_ms: 20000, te_ms: 900, dit_ms: 13000, vae_ms: 6000, compute_duty_cycle_pct: 92.5, avg_power_mw: 8100, peak_power_mw: 10200, pixel_healthy: true }
});
console.log(JSON.stringify(b));
""")
    assert result["teCacheHit"] is True
    assert result["npuLinearMs"] == 6100
    assert result["cpuSoftmaxMs"] == 950
    assert result["npuAttnMs"] == 3150
    assert result["w8SwitchMs"] == 340
    assert result["maxClipPct"] == 0.05
    assert result["totalNan"] == 0
    assert result["dutyPct"] == 92.5


def test_developer_breakdown_handles_empty_or_pure_vulkan_trace(tmp_path):
    s = script()
    source = function_source(s, "function aggregateDitBreakdown(trace)")
    result = run_js(tmp_path, source, """
const empty = aggregateDitBreakdown({});
const vk = aggregateDitBreakdown({
  phases: { te_cache_hit: false, dit_steps: [{ cond_chunks: [{ forward_ms: 4200 }] }] },
  summary: { total_ms: 30000, te_ms: 3000, dit_ms: 21000, vae_ms: 6000 }
});
console.log(JSON.stringify({ empty: empty, vk: vk }));
""")
    assert result["empty"]["totalMs"] == 0
    assert result["empty"]["fastChunks"] == 0
    assert result["vk"]["teCacheHit"] is False
    assert result["vk"]["fastChunks"] == 0
    assert result["vk"]["ditMs"] == 21000


@pytest.mark.parametrize(
    "phase,expected",
    [
        ("tokenize", "提示词分词"),
        ("repack", "准备加速缓存"),
        ("lora_merge", "准备加速缓存"),
        ("text_encoder", "文本编码"),
        ("dit_load", "加载模型"),
        ("denoise", "去噪 3/4"),
        ("vae", "VAE 解码"),
    ],
)
def test_progress_stage_formatting_for_every_phase(tmp_path, phase, expected):
    s = script()
    source = function_source(s, "function formatProgressStage(lp)")
    result = run_js(
        tmp_path,
        source,
        "console.log(JSON.stringify(formatProgressStage({ phase: %s, done: 2, totalSteps: 4 })));" % json.dumps(phase),
    )
    assert result == expected


@pytest.mark.parametrize(
    "num_bytes,expected",
    [
        (512, "512 B"),
        (2048, "2 KB"),
        (5 * 1024 * 1024, "5.0 MB"),
        (int(1.85 * 1024**3), "1.85 GB"),
    ],
)
def test_byte_formatter_scales_units_cleanly(tmp_path, num_bytes, expected):
    s = script()
    source = function_source(s, "function fmtBytes(bytes)")
    result = run_js(tmp_path, source, "console.log(JSON.stringify(fmtBytes(%d)));" % num_bytes)
    assert result == expected


def test_a_staged_preset_request_carries_the_mapped_sampling_fields(tmp_path):
    s = script()
    source = "\n".join([
        pure_gear_block(),
        "let customGearLocked = false;",
        "let currentState = {};",
        "function computeDims() { return { w: 1024, h: 1024 }; }",
        function_source(s, "function buildRequest(prompt)"),
    ])
    result = run_js(tmp_path, source, """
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
const out = { vulkan: {}, npu: {}, custom: {} };
for (const id in cases) {
  currentState = presetState('vulkan', id, cases[id][0], cases[id][1]);
  out.vulkan[id] = buildRequest('a cat').request;
  currentState = presetState('htp', id, cases[id][0], cases[id][1]);
  out.npu[id] = buildRequest('a cat').request;
}
customGearLocked = true;
currentState = presetState('vulkan', 'guided', 8, four);
out.custom.guided8 = buildRequest('a cat').request;
currentState = presetState('vulkan', 'hybrid', 12, four);
out.custom.hybrid12 = buildRequest('a cat').request;
currentState = presetState('vulkan', 'full', 16, four);
out.custom.full16 = buildRequest('a cat').request;
currentState = presetState('vulkan', 'guided', 8, []);
out.custom.guided8_nolora = buildRequest('a cat').request;
console.log(JSON.stringify(out));
""")
    assert result["vulkan"]["turbo"]["accel"] == "turbo"
    assert result["vulkan"]["hybrid"]["accel"] == "staged"
    assert result["vulkan"]["hybrid"]["base_steps"] == 4 and result["vulkan"]["hybrid"]["tail_steps"] == 4
    assert result["vulkan"]["guided"]["accel"] == "staged"
    assert result["vulkan"]["guided"]["base_steps"] == 6 and result["vulkan"]["guided"]["tail_steps"] == 6
    assert result["vulkan"]["full"]["accel"] == "staged"
    assert result["vulkan"]["full"]["use_loras"] is False
    assert result["vulkan"]["full"]["base_steps"] == 25 and result["vulkan"]["full"]["tail_steps"] == 0
    assert result["custom"]["guided8"]["accel"] == "staged"
    assert result["custom"]["guided8"]["base_steps"] == 5 and result["custom"]["guided8"]["tail_steps"] == 3
    assert result["custom"]["guided8"]["base_cfg"] == 2.5 and result["custom"]["guided8"]["tail_cfg"] == 1.0
    assert result["custom"]["hybrid12"]["accel"] == "staged"
    assert result["custom"]["hybrid12"]["base_steps"] == 4 and result["custom"]["hybrid12"]["tail_steps"] == 8
    assert result["custom"]["full16"]["accel"] == "staged"
    assert result["custom"]["full16"]["use_loras"] is False
    assert result["custom"]["full16"]["base_steps"] == 16 and result["custom"]["full16"]["tail_steps"] == 0
    assert result["custom"]["guided8_nolora"]["accel"] == "guided"
    assert "base_steps" not in result["custom"]["guided8_nolora"]
    for body in result["npu"].values():
        for banned in ("base_steps", "tail_steps", "base_cfg", "tail_cfg", "cfg", "use_loras"):
            assert banned not in body


def test_the_settings_patch_never_writes_the_staged_accel(tmp_path):
    s = script()
    for at in [m.start() for m in re.finditer(r"postSettings\(", s)]:
        assert "staged" not in s[at:at + 160], s[at:at + 160]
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
  stagedGuided: itemSettingsPatch(Object.assign({ accel: 'staged', steps: 12, base_steps: 6, tail_steps: 6 }, base)),
  stagedFull: itemSettingsPatch(Object.assign({ accel: 'staged', steps: 25, base_steps: 25, tail_steps: 0 }, base))
}));
""")
    assert result["stagedHybrid"]["accel"] == "hybrid"
    assert result["stagedGuided"]["accel"] == "guided"
    assert result["stagedFull"]["accel"] == "full"


def test_a_reproduce_on_the_npu_drops_the_staged_fields(tmp_path):
    result = run_js(tmp_path, pure_gear_block(), """
console.log(JSON.stringify({
  allowedVk: stagedRequestAllowed({ effective_engine: 'vulkan' }),
  allowedNpu: stagedRequestAllowed({ effective_engine: 'htp' }),
  staged: degradeStagedBody({ accel: 'staged', steps: 12, base_steps: 6, tail_steps: 6, base_cfg: 2.5, tail_cfg: 1.0 }, 'guided')
}));
""")
    assert result == {
        "allowedVk": True,
        "allowedNpu": False,
        "staged": {"accel": "guided", "steps": 12},
    }


def test_a_progress_answer_cannot_overwrite_the_settings_only_state(tmp_path):
    s = script()
    source = "\n".join([
        re.search(r"const PROGRESS_KEYS = \[.*?\];", s, re.S).group(0),
        "let inFlightGenerate = false;",
        "let currentState = { aspect: '4:3', tier: 'fhd', steps: 8, stepCount: 8, accel: 'guided', effective_engine: 'vulkan', eta_seconds: 900, ready: true };",
        "function updateTopBar() { }",
        "function renderPrepStrip() { }",
        "function renderRecoveryCard() { }",
        "function ensureDownloadPolling() { }",
        "function renderEngineChips() { }",
        function_source(s, "function progressPatch(data)"),
        function_source(s, "function applyProgress(data)"),
    ])
    result = run_js(tmp_path, source, """
applyProgress({ running: true, phase: 'denoise', done: 3, aspect: '16:9', tier: '512', accel: 'turbo', effective_engine: 'htp', eta_seconds: 300 });
console.log(JSON.stringify(currentState));
""")
    assert result["aspect"] == "4:3"
    assert result["tier"] == "fhd"
    assert result["accel"] == "guided"
    assert result["effective_engine"] == "vulkan"
    assert result["running"] is True
    assert result["eta_seconds"] == 300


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
out.merged = mergeSettingsState({ accel: 'turbo', fast_dit: false }, { accel: 'turbo', fast_dit: true, ready: true }, false);
console.log(JSON.stringify(out));
""")
    assert result["patchFalse"]["fast_dit"] is False
    assert result["merged"]["fast_dit"] is False
    assert result["merged"]["ready"] is True


def test_draw_count_clamps_and_locks_under_fixed_seed_or_run(tmp_path):
    text = page()
    s = script()
    assert "const MAX_DRAW_COUNT = 4;" in s
    assert 'id="drawCountRange" min="1" max="4"' in text
    assert 'id="drawCountInput" min="1" max="4"' in text
    assert "window.at2iConnectResult = function" in s
    assert "window.android.connect(target || 'local')" not in s
    source = "\n".join([
        "const MAX_DRAW_COUNT = 4;",
        function_source(s, "function clampDrawCount(value)"),
        "let drawCount = 3;",
        "let choicesLocked = false;",
        "let longConfirm = null;",
        "const seedInput = { value: '' };",
        "const drawCountRange = { value: '1', disabled: false };",
        "const drawCountInput = { value: '1', disabled: false };",
        "const countHint = { hidden: true };",
        "const go = { textContent: '' };",
        "function syncParamStrip() { }",
        function_source(s, "function readSeedInput()"),
        function_source(s, "function goLabel()"),
        function_source(s, "function syncCountChoice()"),
    ])
    result = run_js(tmp_path, source, """
const clamps = [-3, 0, 1, 3, 4, 8, 99, 'abc'].map(function (v) { return clampDrawCount(v); });
syncCountChoice();
const freeThree = { count: drawCount, label: go.textContent, hint: countHint.hidden };
seedInput.value = '2024';
syncCountChoice();
const fixedOn = { count: drawCount, label: go.textContent, hint: countHint.hidden, rDis: drawCountRange.disabled };
console.log(JSON.stringify({ clamps: clamps, freeThree: freeThree, fixedOn: fixedOn }));
""")
    assert result["clamps"] == [1, 1, 1, 3, 4, 4, 4, 1]
    assert result["freeThree"] == {"count": 3, "label": "抽 3 张", "hint": True}
    assert result["fixedOn"] == {"count": 1, "label": "出图", "hint": False, "rDis": True}


@pytest.mark.parametrize("tier", ["512", "768", "1024", "fhd", "2k"])
@pytest.mark.parametrize("aspect", ["1:1", "4:3", "3:4", "16:9", "9:16", "3:2", "2:3"])
def test_every_vulkan_aspect_and_tier_round_trips_through_aspect_for_size(tmp_path, tier, aspect):
    s = script()
    source = "\n".join([
        re.search(r"const TIER_PIXELS = \{.*?\};", s, re.S).group(0),
        re.search(r"const VK_TIER_HW_CAP = \{.*?\};", s, re.S).group(0),
        "let currentState = { effective_engine: 'vulkan', tier: %s };" % json.dumps(tier),
        function_source(s, "function computeDims(aspect, tier)"),
        function_source(s, "function aspectForSize(w, h, tier)"),
    ])
    result = run_js(
        tmp_path,
        source,
        "const d = computeDims(%s, %s); console.log(JSON.stringify(aspectForSize(d.w, d.h, %s)));"
        % (json.dumps(aspect), json.dumps(tier), json.dumps(tier)),
    )
    assert result == aspect


def test_tap_highlight_focus_and_blur_leave_no_click_residue(tmp_path):
    text = page()
    assert "* { -webkit-tap-highlight-color: transparent; }" in text
    assert "outline: 2px solid var(--border-strong)" in text
    s = script()
    source = function_source(s, "function blurNonInput(el)")
    result = run_js(tmp_path, source, """
function fake(tag, type) { return { tagName: tag, type: type || '', blurred: false, blur: function () { this.blurred = true; } }; }
const els = { button: fake('BUTTON'), textarea: fake('TEXTAREA', 'textarea'), text: fake('INPUT', 'text') };
Object.keys(els).forEach(function (k) { blurNonInput(els[k]); });
console.log(JSON.stringify({ button: els.button.blurred, textarea: els.textarea.blurred, text: els.text.blurred }));
""")
    assert result == {"button": True, "textarea": False, "text": False}


def test_engine_coop_label_reports_fast_dit_vulkan_and_npu(tmp_path):
    s = script()
    source = "\n".join([
        re.search(r"const ENGINE_LABELS = \{.*?\};", s, re.S).group(0),
        function_source(s, "function engineName(raw)"),
        function_source(s, "function fastDitOf(state)"),
        function_source(s, "function fastDitCapable(state)"),
        function_source(s, "function engineCoopLabel(data, state)"),
    ])
    result = run_js(tmp_path, source, """
console.log(JSON.stringify({
  fast: engineCoopLabel({ backend: 'vulkan', fast_dit_ready: true }, { effective_engine: 'vulkan', fast_dit_ready: true }),
  vkOnly: engineCoopLabel({ backend: 'vulkan', fast_dit: false }, { effective_engine: 'vulkan', fast_dit_ready: false }),
  htp: engineCoopLabel({ backend: 'htp' }, { effective_engine: 'htp' })
}));
""")
    assert result == {
        "fast": "NPU Fast DiT + Vulkan GPU",
        "vkOnly": "Vulkan GPU",
        "htp": "Hexagon NPU",
    }
