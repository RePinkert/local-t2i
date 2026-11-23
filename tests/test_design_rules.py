import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "src" / "device" / "index.html"

SPACE_SCALE = {4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 640, 768}
TYPE_SCALE = {12, 14, 16, 18, 20, 24, 30, 36, 48, 60, 72}


def page():
    return PAGE.read_text(encoding="utf-8")


def block(text, selector):
    start = text.index(selector)
    end = text.index("}", start)
    return text[start:end]


def test_the_page_declares_simplified_chinese():
    assert '<html lang="zh-CN">' in page()


def test_the_font_stack_covers_the_chinese_script():
    text = page()
    for family in ("PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC"):
        assert family in text


def test_cjk_line_breaking_keeps_the_prohibition_rules():
    text = page()
    assert "line-break: strict" in text
    assert "overflow-wrap: normal" in text
    assert "word-break: normal" in text
    assert "break-all" not in text


def test_cjk_spacing_is_only_a_progressive_enhancement():
    text = page()
    guarded = "@supports (text-spacing: auto)"
    assert guarded in text
    assert text.count("text-spacing: auto") == 2
    for line in text.splitlines():
        if "text-spacing" in line:
            assert "text-spacing: auto" in line


def test_no_letter_spacing_fakes_cjk_justification():
    assert "letter-spacing" not in page()


def test_body_leading_is_loose_enough_for_chinese():
    text = page()
    assert "--leading-loose: 1.75" in text
    assert "line-height: var(--leading-loose)" in text


def test_the_placeholder_uses_full_width_chinese_punctuation():
    placeholder = re.search(r'placeholder="([^"]+)"', page()).group(1)
    assert "，" in placeholder
    assert "：" in placeholder
    assert "," not in placeholder
    assert ":" not in placeholder


def test_every_font_size_comes_from_the_type_scale():
    sizes = re.findall(r"font-size:\s*([^;]+);", page())
    assert sizes
    for size in sizes:
        assert size.strip().startswith("var(--text-"), size


def test_font_weights_stay_on_the_two_step_scale():
    text = page()
    assert "--weight-normal: 400" in text
    assert "--weight-bold: 600" in text
    for weight in re.findall(r"font-weight:\s*([^;]+);", text):
        assert weight.strip() in ("var(--weight-normal)", "var(--weight-bold)"), weight


def test_every_spacing_value_comes_from_the_spacing_scale():
    for value in re.findall(r"^\s*(?:padding|margin|gap)[^:]*:\s*([^;]+);", page(), re.MULTILINE):
        for part in value.split():
            assert part == "0" or part.startswith("var(--space-"), part


def test_the_declared_scales_match_the_skill_scales():
    text = page()
    for name, value in re.findall(r"--(space-\d+|text-[a-z0-9-]+):\s*(\d+)px;", text):
        assert int(value) in SPACE_SCALE | TYPE_SCALE, (name, value)


def test_shadows_come_from_the_elevation_scale():
    for value in re.findall(r"box-shadow:\s*([^;]+);", page()):
        value = value.strip()
        ok = value == "none" or value.startswith("var(--shadow-") or value.startswith("inset 0 0 0 1px")
        assert ok, value


def test_one_radius_personality_holds_everywhere():
    for value in re.findall(r"border-radius:\s*([^;]+);", page()):
        assert value.strip() in ("var(--radius)", "var(--radius-full)"), value


def test_colors_are_declared_not_computed_at_runtime():
    text = page()
    for banned in ("lighten(", "darken(", "saturate("):
        assert banned not in text
    for hex_color in re.findall(r"#[0-9a-fA-F]{3,8}\b", text):
        assert hex_color.lower() in ("#fff", "#ffffff"), hex_color


def test_every_text_color_comes_from_the_text_roles():
    used = set()
    for value in re.findall(r"^\s*color:\s*([^;]+);", page(), re.MULTILINE):
        used.add(value.strip())
    allowed = {"var(--text-primary)", "var(--text-secondary)", "var(--text-tertiary)",
               "var(--text-disabled)", "var(--action-text)", "var(--action)", "var(--danger)"}
    assert used <= allowed, used - allowed


def test_the_primary_action_is_the_only_solid_button():
    text = page()
    assert text.count('class="primary"') == 1
    assert "color: var(--action-text)" in block(text, "button.primary")


def test_the_dark_mode_block_overrides_roles_only():
    text = page()
    dark = text[text.index("@media (prefers-color-scheme: dark)"):]
    assert "--surface: var(--grey-900)" in dark
    assert "--text-primary: var(--grey-200)" in dark
