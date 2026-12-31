import json
import subprocess
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
NODE = ROOT / "src" / "apk" / "node" / "com" / "at2i" / "node"
VK = NODE / "vk"
JDK = ROOT / "tools" / "apk" / "jdk17"
PLATFORM = ROOT / "tools" / "apk" / "platform-35"


def _javac():
    if not JDK.is_dir():
        return None
    for child in JDK.iterdir():
        cand = child / "bin" / "javac.exe"
        if cand.is_file():
            return cand
    return None


def _android_jar():
    if not PLATFORM.is_dir():
        return None
    for child in PLATFORM.iterdir():
        cand = child / "android.jar"
        if cand.is_file():
            return cand
    return None


def test_flux2_vae_tile_stride16_feather_cache_and_parallel_finalize(tmp_path):
    javac = _javac()
    if javac is None:
        pytest.skip("jdk17 not installed")
    java = javac.parent / "java.exe"
    harness = tmp_path / "VaeTileHarness.java"
    harness.write_text(
        "import com.at2i.node.vk.Flux2VaeTile;\n"
        "public class VaeTileHarness {\n"
        "  private static int[] refFinalize(float[] rgbAcc, float[] wAcc, int h, int w) {\n"
        "    int hw = h * w;\n"
        "    int[] out = new int[hw];\n"
        "    for (int i = 0; i < hw; i++) {\n"
        "      float inv = wAcc[i] > 0.0f ? (1.0f / wAcc[i]) : 1.0f;\n"
        "      int r = Flux2VaeTile.clampByte((rgbAcc[i] * inv + 1.0f) * 127.5f);\n"
        "      int g = Flux2VaeTile.clampByte((rgbAcc[hw + i] * inv + 1.0f) * 127.5f);\n"
        "      int b = Flux2VaeTile.clampByte((rgbAcc[2 * hw + i] * inv + 1.0f) * 127.5f);\n"
        "      out[i] = 0xFF000000 | (r << 16) | (g << 8) | b;\n"
        "    }\n"
        "    return out;\n"
        "  }\n"
        "  public static void main(String[] args) {\n"
        "    if (Flux2VaeTile.DEFAULT_TILE_UNP != 32) throw new AssertionError();\n"
        "    if (Flux2VaeTile.DEFAULT_STRIDE_UNP != 16) throw new AssertionError();\n"
        "    if (Flux2VaeTile.DEFAULT_TILE_PX != 256) throw new AssertionError();\n"
        "    if (Flux2VaeTile.DEFAULT_OVERLAP_PX != 128) throw new AssertionError();\n"
        "    if (Flux2VaeTile.overlapPxFor(32, 16) != 128) throw new AssertionError();\n"
        "    int[] ys16 = Flux2VaeTile.computeStarts(240, 32, 16);\n"
        "    int[] xs16 = Flux2VaeTile.computeStarts(136, 32, 16);\n"
        "    int[] ysDef = Flux2VaeTile.computeStarts(240);\n"
        "    int[] xsDef = Flux2VaeTile.computeStarts(136);\n"
        "    System.out.println(\"TILES16=\" + (ys16.length * xs16.length));\n"
        "    System.out.println(\"TILESDEF=\" + (ysDef.length * xsDef.length));\n"
        "    Flux2VaeTile.clearFeatherCache();\n"
        "    float[] w1 = Flux2VaeTile.buildFeatherWeights(256, 128, true, true, true, true);\n"
        "    float[] w2 = Flux2VaeTile.buildFeatherWeights(256, 128, true, true, true, true);\n"
        "    float[] w3 = Flux2VaeTile.buildFeatherWeights(256, 256, 128, 128, 128, 128);\n"
        "    boolean sameRef = (w1 == w2) && (w1 == w3);\n"
        "    for (int yi = 0; yi < ysDef.length; yi++) {\n"
        "      for (int xi = 0; xi < xsDef.length; xi++) {\n"
        "        Flux2VaeTile.buildFeatherWeights(256, 128, yi > 0, yi < ysDef.length - 1, xi > 0, xi < xsDef.length - 1);\n"
        "      }\n"
        "    }\n"
        "    System.out.println(\"CACHE=\" + sameRef + \":\" + Flux2VaeTile.featherCacheSize());\n"
        "    int outH = 512;\n"
        "    int outW = 512;\n"
        "    int hw = outH * outW;\n"
        "    int[] ty = Flux2VaeTile.computeStarts(outH / 8, 32, 16);\n"
        "    int[] tx = Flux2VaeTile.computeStarts(outW / 8, 32, 16);\n"
        "    float[] rgbAcc = new float[3 * hw];\n"
        "    float[] wAcc = new float[hw];\n"
        "    int tilePx = 256;\n"
        "    int tileHw = tilePx * tilePx;\n"
        "    float[] tileChw = new float[3 * tileHw];\n"
        "    for (int yi = 0; yi < ty.length; yi++) {\n"
        "      for (int xi = 0; xi < tx.length; xi++) {\n"
        "        int y0Px = ty[yi] * 8;\n"
        "        int x0Px = tx[xi] * 8;\n"
        "        for (int y = 0; y < tilePx; y++) {\n"
        "          for (int x = 0; x < tilePx; x++) {\n"
        "            int idx = y * tilePx + x;\n"
        "            float fx = (float) (x0Px + x) / (float) (outW - 1);\n"
        "            float fy = (float) (y0Px + y) / (float) (outH - 1);\n"
        "            tileChw[idx] = fx * 2.0f - 1.0f;\n"
        "            tileChw[tileHw + idx] = fy * 2.0f - 1.0f;\n"
        "            tileChw[2 * tileHw + idx] = (fx + fy) - 1.0f;\n"
        "          }\n"
        "        }\n"
        "        float[] wt = Flux2VaeTile.buildFeatherWeights(tilePx, 128, yi > 0, yi < ty.length - 1, xi > 0, xi < tx.length - 1);\n"
        "        Flux2VaeTile.accumulateTile(rgbAcc, wAcc, outH, outW, tileChw, tilePx, y0Px, x0Px, wt);\n"
        "      }\n"
        "    }\n"
        "    int[] got = Flux2VaeTile.finalizeArgb(rgbAcc, wAcc, outH, outW);\n"
        "    int[] ref = refFinalize(rgbAcc, wAcc, outH, outW);\n"
        "    int mismatches = 0;\n"
        "    for (int i = 0; i < hw; i++) {\n"
        "      if (got[i] != ref[i]) mismatches++;\n"
        "    }\n"
        "    int sH = 64;\n"
        "    int sW = 64;\n"
        "    float[] sRgb = new float[3 * sH * sW];\n"
        "    float[] sWAcc = new float[sH * sW];\n"
        "    for (int i = 0; i < sH * sW; i++) {\n"
        "      sWAcc[i] = 1.0f;\n"
        "      sRgb[i] = ((i % sW) / 63.0f) * 2.0f - 1.0f;\n"
        "    }\n"
        "    int[] sGot = Flux2VaeTile.finalizeArgb(sRgb, sWAcc, sH, sW);\n"
        "    int[] sRef = refFinalize(sRgb, sWAcc, sH, sW);\n"
        "    for (int i = 0; i < sH * sW; i++) {\n"
        "      if (sGot[i] != sRef[i]) mismatches++;\n"
        "    }\n"
        "    System.out.println(\"MISMATCH=\" + mismatches);\n"
        "    System.out.println(\"HEALTHY=\" + Flux2VaeTile.checkPixelHealth(got));\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    cls = tmp_path / "cls"
    cls.mkdir()
    subprocess.run(
        [str(javac), "-encoding", "UTF-8", "-d", str(cls), str(VK / "Flux2VaeTile.java"), str(harness)],
        check=True,
    )
    res = subprocess.run(
        [str(java), "-Dfile.encoding=UTF-8", "-cp", str(cls), "VaeTileHarness"],
        check=True,
        capture_output=True,
        text=True,
    )
    lines = dict(line.split("=", 1) for line in res.stdout.strip().splitlines())
    assert lines["TILES16"] == "112"
    assert lines["TILESDEF"] == "112"
    assert lines["CACHE"] == "true:9"
    assert lines["MISMATCH"] == "0"
    assert lines["HEALTHY"] == "true"


def test_picture_check_in_ram_overload(tmp_path):
    javac = _javac()
    android_jar = _android_jar()
    if javac is None or android_jar is None:
        pytest.skip("jdk17 or android.jar not installed")
    java = javac.parent / "java.exe"
    harness = tmp_path / "PicHarness.java"
    harness.write_text(
        "import com.at2i.node.PictureCheck;\n"
        "public class PicHarness {\n"
        "  public static void main(String[] args) {\n"
        "    int w = 256;\n"
        "    int h = 256;\n"
        "    int[] solid = new int[w * h];\n"
        "    for (int i = 0; i < solid.length; i++) solid[i] = 0xFF808080;\n"
        "    int[] rich = new int[w * h];\n"
        "    for (int y = 0; y < h; y++) {\n"
        "      for (int x = 0; x < w; x++) {\n"
        "        int r = x;\n"
        "        int g = y;\n"
        "        int b = (x + y) / 2;\n"
        "        rich[y * w + x] = 0xFF000000 | (r << 16) | (g << 8) | b;\n"
        "      }\n"
        "    }\n"
        "    int[] tiny = new int[32 * 32];\n"
        "    System.out.println(\"SOLID=\" + PictureCheck.looksWrong(solid, w, h));\n"
        "    System.out.println(\"RICH=\" + PictureCheck.looksWrong(rich, w, h));\n"
        "    System.out.println(\"TINY=\" + PictureCheck.looksWrong(tiny, 32, 32));\n"
        "    System.out.println(\"NULL=\" + PictureCheck.looksWrong((int[]) null, w, h));\n"
        "    System.out.println(\"SHORT=\" + PictureCheck.looksWrong(tiny, w, h));\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    cls = tmp_path / "pcls"
    cls.mkdir()
    subprocess.run(
        [
            str(javac),
            "-encoding",
            "UTF-8",
            "-cp",
            str(android_jar),
            "-d",
            str(cls),
            str(NODE / "PictureCheck.java"),
            str(harness),
        ],
        check=True,
    )
    res = subprocess.run(
        [str(java), "-Dfile.encoding=UTF-8", "-cp", f"{cls};{android_jar}", "PicHarness"],
        check=True,
        capture_output=True,
        text=True,
    )
    lines = dict(line.split("=", 1) for line in res.stdout.strip().splitlines())
    assert lines["SOLID"] == "true"
    assert lines["RICH"] == "false"
    assert lines["TINY"] == "false"
    assert lines["NULL"] == "false"
    assert lines["SHORT"] == "false"


def test_lora_manifest_self_hosting_bundling_and_credit():
    manifest = json.loads((ROOT / "models" / "models.manifest.json").read_text(encoding="utf-8"))
    by_id = {entry["id"]: entry for entry in manifest["entries"]}
    assert "moss-image-sft-4step-v2-rank1" in by_id
    lora = by_id["moss-image-sft-4step-v2-rank1"]
    assert lora["role"] == "lora"
    assert lora["type"] == "lora"
    assert lora["file"] == "moss_image_sft_4step_v2.0_rank1.safetensors"
    assert lora["size_bytes"] == 9377240
    assert lora["sha256"] == "766d7696ac7b5c17775c9a82a18b8469521c0da155d31728427faae2aec1fbf8"
    assert lora["url"] == (
        "https://github.com/RePinkert/local-t2i/releases/download/"
        "assets-lora-v1/moss_image_sft_4step_v2.0_rank1.safetensors"
    )
    assert lora["steps"] == 4
    assert lora["rank"] == 1
    assert lora["tensor_count"] == 756
    assert "BakaPotatoLord" in lora["credit"]
    assert "civitai.red/models/3077665" in lora["source_url"]
    assert lora["license"] == "apache-2.0"

    build_ps1 = (ROOT / "scripts" / "build-apk.ps1").read_text(encoding="utf-8")
    assert "models\\models.manifest.json" in build_ps1
    assert "models\\loras" in build_ps1
    assert "bundled_loras.json" in build_ps1
    assert "Join-Path $assets 'loras'" in build_ps1
    assert "bundled lora sha256 mismatch" in build_ps1

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "BakaPotatoLord" in readme
    assert "moss-image-sft-4step-v2-rank1" in readme
    assert len(readme.encode("utf-8")) <= 6144

    for path in (VK / "Flux2VaeTile.java", NODE / "PictureCheck.java"):
        text = path.read_text(encoding="utf-8")
        assert "->" not in text, path.name
        assert ".resolve(" not in text, path.name
    assert "huggingface.co" not in (VK / "Flux2VaeTile.java").read_text(encoding="utf-8")

    proc = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files"],
        capture_output=True,
        text=True,
        check=True,
    )
    tracked = proc.stdout.splitlines()
    assert not any(name.endswith(".safetensors") for name in tracked)
