import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NODE = ROOT / "src" / "apk" / "node"
JAVA = NODE / "com" / "at2i" / "node"
VK = JAVA / "vk"
PAGE = ROOT / "src" / "device" / "index.html"
JDK = ROOT / "tools" / "apk" / "jdk17"

ASPECTS = ["1:1", "4:3", "3:4", "16:9", "9:16", "3:2", "2:3"]
TIERS = ["512", "768", "1024", "fhd", "2k"]
CAPS = {"512": 1024, "768": 2304, "1024": 4096, "fhd": 8192, "2k": 12288}
EXPECTED_DIMS = {
    "512": {
        "1:1": "512x512",
        "4:3": "576x448",
        "3:4": "448x576",
        "16:9": "672x384",
        "9:16": "384x672",
        "3:2": "624x416",
        "2:3": "416x624",
    },
    "768": {
        "1:1": "768x768",
        "4:3": "864x672",
        "3:4": "672x864",
        "16:9": "1024x576",
        "9:16": "576x1024",
        "3:2": "944x624",
        "2:3": "624x944",
    },
    "1024": {
        "1:1": "1024x1024",
        "4:3": "1184x880",
        "3:4": "880x1184",
        "16:9": "1360x768",
        "9:16": "768x1360",
        "3:2": "1248x832",
        "2:3": "832x1248",
    },
    "fhd": {
        "1:1": "1440x1456",
        "4:3": "1680x1248",
        "3:4": "1248x1680",
        "16:9": "1920x1088",
        "9:16": "1088x1920",
        "3:2": "1760x1184",
        "2:3": "1184x1760",
    },
    "2k": {
        "1:1": "1760x1776",
        "4:3": "2048x1536",
        "3:4": "1536x2048",
        "16:9": "2048x1328",
        "9:16": "1328x2048",
        "3:2": "2048x1456",
        "2:3": "1456x2048",
    },
}


def read(path):
    return path.read_text(encoding="utf-8")


def method_body(text, signature):
    start = text.index(signature)
    brace = text.index("{", start)
    depth = 0
    for i in range(brace, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[brace + 1:i]
    raise AssertionError("unterminated " + signature)


def function_source(text, signature):
    start = text.index(signature)
    brace = text.index("{", start)
    depth = 0
    for i in range(brace, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    raise AssertionError("unterminated " + signature)


def method_full(text, signature):
    start = text.index(signature)
    brace = text.index("{", start)
    depth = 0
    for i in range(brace, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    raise AssertionError("unterminated " + signature)


def independent_dims(aspect, tier):
    rw, rh = (int(part) for part in aspect.split(":"))
    cap = CAPS[tier]
    target = cap * 256
    w = round((target * rw / rh) ** 0.5 / 16) * 16
    h = round((target * rh / rw) ** 0.5 / 16) * 16
    w = max(256, min(2048, w))
    h = max(256, min(2048, h))
    while (w // 16) * (h // 16) > cap:
        if w >= h and w > 256:
            w -= 16
        elif h > 256:
            h -= 16
        else:
            break
    return "%dx%d" % (w, h)


def decode_js_string(value):
    return json.loads('"' + value.replace('"', '\\"') + '"')


def ui_tier_labels():
    source = read(PAGE)
    table = re.search(r"const TIER_LABELS = \{(.*?)\};", source, re.S).group(1)
    return {key: decode_js_string(value) for key, value in re.findall(r"'([^']+)': '([^']*)'", table)}


def test_the_dims_table_is_the_same_everywhere():
    source = read(PAGE)
    table = re.search(r"const VK_TIER_HW_CAP = \{(.*?)\};", source, re.S).group(1)
    caps = {key: int(value) for key, value in re.findall(r"'([^']+)': (\d+)", table)}
    assert caps == CAPS
    for tier in TIERS:
        for aspect in ASPECTS:
            assert independent_dims(aspect, tier) == EXPECTED_DIMS[tier][aspect]
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is required to evaluate the frontend dims formula")
    script = "\n".join(
        [
            re.search(r"const VK_TIER_HW_CAP = \{.*?\};", source, re.S).group(0),
            "let currentState = { effective_engine: 'vulkan', tier: 'fhd' };",
            function_source(source, "function computeDims(aspect, tier)"),
            "const aspects = %s;" % json.dumps(ASPECTS),
            "const tiers = %s;" % json.dumps(TIERS),
            "const out = {};",
            "for (const tier of tiers) {",
            "  out[tier] = {};",
            "  for (const aspect of aspects) {",
            "    const dims = computeDims(aspect, tier);",
            "    out[tier][aspect] = dims.w + 'x' + dims.h;",
            "  }",
            "}",
            "console.log(JSON.stringify(out));",
        ]
    )
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, encoding="utf-8")
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout.strip()) == EXPECTED_DIMS
    assert EXPECTED_DIMS["2k"]["9:16"] == "1328x2048"


def test_java_dimensions_and_labels_match_the_frontend(tmp_path):
    server = read(JAVA / "NodeServer.java")
    compiled = read(VK / "CompiledStore.java")
    dims_body = method_body(server, "private int[] computeVkTierDims(String aspect, String tier)")
    assert "Math.round(Math.sqrt((double) targetPx * rw / rh) / 16.0) * 16" in dims_body
    assert "Math.round(Math.sqrt((double) targetPx * rh / rw) / 16.0) * 16" in dims_body
    assert "while ((w / 16) * (h / 16) > hwCap)" in dims_body
    javac = None
    if JDK.is_dir():
        for child in JDK.iterdir():
            cand = child / "bin" / "javac.exe"
            if cand.is_file():
                javac = cand
                break
    if javac is None:
        pytest.skip("jdk17 javac is not unpacked")
    java = javac.parent / "java.exe"
    harness = (
        "public class TierContractHarness {\n"
        + method_full(compiled, "public static String normalizeTier(String tier)")
        + "\n"
        + method_full(compiled, "public int tierHwCap(String tier)")
        + "\n"
        + method_full(server, "private static String tierLabel(String tier)")
        + "\n"
        + method_full(server, "private int[] computeVkTierDims(String aspect, String tier)").replace(
            "vkStore.tierHwCap(tier)", "tierHwCap(tier)"
        )
        + "\n"
        + "public static void main(String[] args) {\n"
        + "  TierContractHarness h = new TierContractHarness();\n"
        + "  String[] aspects = {%s};\n" % ", ".join('"%s"' % item for item in ASPECTS)
        + "  String[] tiers = {%s};\n" % ", ".join('"%s"' % item for item in TIERS)
        + "  for (int i = 0; i < tiers.length; i++) {\n"
        + "    for (int j = 0; j < aspects.length; j++) {\n"
        + "      int[] d = h.computeVkTierDims(aspects[j], tiers[i]);\n"
        + '      System.out.println("D|" + tiers[i] + "|" + aspects[j] + "=" + d[0] + "x" + d[1]);\n'
        + "    }\n"
        + "  }\n"
        + '  String[] labels = {"512", "768", "1024", "hd", "fhd", "2k"};\n'
        + "  for (int i = 0; i < labels.length; i++) {\n"
        + '    System.out.println("L|" + labels[i] + "=" + tierLabel(labels[i]));\n'
        + "  }\n"
        + "}\n"
        + "}\n"
    )
    work = tmp_path
    source = work / "TierContractHarness.java"
    source.write_text(harness, encoding="utf-8")
    classes = work / "cls"
    classes.mkdir(exist_ok=True)
    compiled_proc = subprocess.run(
        [str(javac), "-encoding", "UTF-8", "-d", str(classes), str(source)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert compiled_proc.returncode == 0, compiled_proc.stderr
    ran = subprocess.run(
        [str(java), "-Dfile.encoding=UTF-8", "-cp", str(classes), "TierContractHarness"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert ran.returncode == 0, ran.stdout + ran.stderr
    dims = {}
    labels = {}
    for line in ran.stdout.strip().splitlines():
        key, value = line.split("=", 1)
        if key.startswith("D|"):
            _, tier, aspect = key.split("|")
            dims.setdefault(tier, {})[aspect] = value
        elif key.startswith("L|"):
            labels[key.split("|", 1)[1]] = value
    assert dims == EXPECTED_DIMS
    ui_labels = ui_tier_labels()
    assert ui_labels == {
        "512": "512 快速",
        "768": "768 均衡",
        "1024": "1K",
        "hd": "1K",
        "fhd": "FHD",
        "2k": "2K",
    }
    for tier in ("512", "768", "1024", "hd", "fhd", "2k"):
        assert labels[tier] == ui_labels[tier]


def test_backend_rejects_unknown_tier_and_aspect_and_exports_labels():
    server = read(JAVA / "NodeServer.java")
    update = method_body(server, "private TinyHttp.Answer updateSettings")
    assert 'isKnownAspect(patch.optString("aspect"))' in update
    assert "未知的画面比例" in update
    assert 'isKnownTier(patch.optString("tier"))' in update
    assert 'isKnownTier(patch.optString("vk_tier"))' in update
    assert "未知的像素档位" in update
    aspect_helper = method_body(server, "private static boolean isKnownAspect(String aspect)")
    assert "ModelStore.ASPECTS" in aspect_helper
    gen = method_body(server, "private TinyHttp.Answer generateVulkan")
    assert 'if (body.has("aspect") && !isKnownAspect(aspect))' in gen
    assert "未知的画面比例" in gen
    assert "isKnownTier(reqTier)" in gen
    assert 'resp.put("aspect", aspect);' in gen
    assert 'resp.put("tier_label", tierLabel(job.tier));' in gen
    assert '\\"tier\\":\\"" + escape(job.tier)' in gen
    assert '\\"aspect\\":\\"" + escape(aspect)' in gen
    npu = method_body(server, "private TinyHttp.Answer generateLocked")
    assert "if (!requestedAspect.isEmpty() && !isKnownAspect(requestedAspect))" in npu
    assert "if (!requestedTier.isEmpty() && !isKnownTier(requestedTier))" in npu
    assert 'resp.put("tier_label", tierLabel(resolvedTier));' in npu
    settings = method_body(server, "private String settingsJson()")
    assert "escape(tierLabel(tier))" in settings
    assert "store.tierLabel()" not in settings
    progress = method_body(server, "private String progress()")
    assert '\\"tier_label\\":' in progress
    assert "tierLabel(tier)" in progress
    gallery = method_body(server, "private JSONObject galleryItem(File png)")
    assert 'item.put("aspect"' in gallery
    assert 'item.put("tier_label"' in gallery
    assert "tierLabel(tier)" in gallery
    meta = method_body(server, "private static JSONObject metadataJson(")
    assert 'meta.put("tier_label"' in meta
    run_vk = method_body(server, "private VkPipeline.Result runVkJob")
    assert 'meta.put("aspect", aspect);' in run_vk
    assert "job.aspect = aspect;" in gen
    pipeline = read(VK / "VkPipeline.java")
    request = method_body(pipeline, "public static final class Request")
    assert 'public String aspect = "1:1";' in request
    assert 'cfgObj.put("aspect", req.aspect);' in pipeline
    assert 'cfgObj.put("tier", tier);' in pipeline
    assert 'cfgObj.put("width", req.width);' in pipeline
    assert 'cfgObj.put("height", req.height);' in pipeline
    for aspect, dims in (("3:4", "1536x2048"), ("9:16", "1328x2048")):
        assert EXPECTED_DIMS["2k"][aspect] == dims


def test_gallery_aspect_falls_back_to_dimensions_when_sidecar_is_legacy():
    server = read(JAVA / "NodeServer.java")
    gallery = method_body(server, "private JSONObject galleryItem(File png)")
    assert 'aspectForDims(item.optInt("width", 0), item.optInt("height", 0), store.aspect())' in gallery
    helper = method_body(server, "private static String aspectForDims(int width, int height, String fallback)")
    assert "ModelStore.ASPECTS" in helper
    assert 'return best;' in helper


def test_serve_py_labels_and_aspect_fallback(tmp_path):
    import importlib.util
    path = ROOT / "src" / "device" / "serve.py"
    spec = importlib.util.spec_from_file_location("at2i_serve_aspect_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.TIER_LABELS == {
        "512": "512 快速",
        "768": "768 均衡",
        "1024": "1K",
        "hd": "1K",
        "fhd": "FHD",
        "2k": "2K",
    }
    meta = module.generation_meta({"tier": "512", "width": 576, "height": 448}, "p", 1, 4, 576, 448, 0, 0)
    assert meta["aspect"] == "4:3"
    assert meta["tier_label"] == "512 快速"
    explicit = module.generation_meta({"tier": "2k", "aspect": "9:16", "width": 1328, "height": 2048}, "p", 1, 4, 1328, 2048, 0, 0)
    assert explicit["aspect"] == "9:16"
    assert explicit["tier_label"] == "2K"
    png = tmp_path / "at2i-old.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\nold")
    sidecar = tmp_path / "at2i-old.png.json"
    sidecar.write_text(json.dumps({"name": png.name, "width": 576, "height": 448, "tier": "512", "steps": 4}), encoding="utf-8")
    item = module.gallery_item(png)
    assert item["aspect"] == "4:3"
    assert item["tier_label"] == "512 快速"
    legacy = tmp_path / "at2i-legacy.png"
    legacy.write_bytes(b"\x89PNG\r\n\x1a\nlegacy")
    legacy_item = module.gallery_item(legacy)
    assert legacy_item["aspect"] == "1:1"
