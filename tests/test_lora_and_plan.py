import json
import struct
import subprocess
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
NODE = ROOT / "src" / "apk" / "node" / "com" / "at2i" / "node"
JDK = ROOT / "tools" / "apk" / "jdk17"


def _javac():
    if not JDK.is_dir():
        return None
    for child in JDK.iterdir():
        cand = child / "bin" / "javac.exe"
        if cand.is_file():
            return cand
    return None


def _write_gguf(path: Path, tensors: list):
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), 0)
    for name, dims in tensors:
        raw = name.encode("utf-8")
        buf += struct.pack("<Q", len(raw)) + raw
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", 12, 0)
    path.write_bytes(bytes(buf))


def _write_safetensors(path: Path, tensors: dict):
    hdr = {}
    offset = 0
    for name, shape in tensors.items():
        hdr[name] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset]}
    raw = json.dumps(hdr).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def test_lora_check_and_npu_plan_behavior(tmp_path):
    javac = _javac()
    if javac is None:
        pytest.skip("jdk17 not installed")
    java = javac.parent / "java.exe"
    base = tmp_path / "base.gguf"
    _write_gguf(
        base,
        [
            ("layers.0.proj.qkv.weight", [3072, 9216]),
            ("layers.0.proj.o.weight", [3072, 3072]),
            ("layers.0.proj.ffn_down.weight", [8192, 3072]),
        ],
    )
    good = tmp_path / "good.safetensors"
    _write_safetensors(
        good,
        {
            "diffusion_model.layers.0.proj.q.lora_down.weight": [64, 3072],
            "diffusion_model.layers.0.proj.q.lora_up.weight": [3072, 64],
            "diffusion_model.layers.0.proj.k.lora_down.weight": [64, 3072],
            "diffusion_model.layers.0.proj.k.lora_up.weight": [3072, 64],
            "diffusion_model.layers.0.proj.v.lora_down.weight": [64, 3072],
            "diffusion_model.layers.0.proj.v.lora_up.weight": [3072, 64],
            "diffusion_model.layers.0.proj.o.lora_down.weight": [64, 3072],
            "diffusion_model.layers.0.proj.o.lora_up.weight": [3072, 64],
            "diffusion_model.layers.0.proj.ffn_down.lora_down.weight": [64, 8192],
            "diffusion_model.layers.0.proj.ffn_down.lora_up.weight": [3072, 64],
        },
    )
    foreign = tmp_path / "foreign.safetensors"
    _write_safetensors(
        foreign,
        {
            "lora_unet_down_blocks_0_attentions_0.lora_down.weight": [32, 320],
            "lora_unet_down_blocks_0_attentions_0.lora_up.weight": [320, 32],
        },
    )
    bad_dim = tmp_path / "bad_dim.safetensors"
    _write_safetensors(
        bad_dim,
        {
            "diffusion_model.layers.0.proj.o.lora_down.weight": [64, 4096],
            "diffusion_model.layers.0.proj.o.lora_up.weight": [3072, 64],
        },
    )
    harness = tmp_path / "Harness.java"
    harness.write_text(
        "import java.io.File;\n"
        "import com.at2i.node.LoraCheck;\n"
        "import com.at2i.node.NpuPlan;\n"
        "public class Harness {\n"
        "  public static void main(String[] a) {\n"
        "    LoraCheck.Verdict g = LoraCheck.check(new File(a[1]), new File(a[0]));\n"
        "    LoraCheck.Verdict f = LoraCheck.check(new File(a[2]), new File(a[0]));\n"
        "    LoraCheck.Verdict b = LoraCheck.check(new File(a[3]), new File(a[0]));\n"
        "    System.out.println(\"GOOD=\" + g.ok + \":\" + g.modules + \":\" + g.rank);\n"
        "    System.out.println(\"FOREIGN=\" + f.ok + \":\" + !f.reason.isEmpty());\n"
        "    System.out.println(\"BADDIM=\" + b.ok + \":\" + !b.reason.isEmpty());\n"
        "    System.out.println(\"SCHED=\" + NpuPlan.guidanceSchedule(\"guided\", 16));\n"
        "    int baseSec = NpuPlan.seconds(\"guided\", 16, 1024, 1024, 40, false);\n"
        "    int loraSec = NpuPlan.seconds(\"guided\", 16, 1024, 1024, 40, true);\n"
        "    System.out.println(\"ETA=\" + baseSec + \":\" + (loraSec - baseSec));\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    cls = tmp_path / "cls"
    cls.mkdir()
    subprocess.run(
        [str(javac), "-encoding", "UTF-8", "-d", str(cls), str(NODE / "LoraCheck.java"), str(NODE / "NpuPlan.java"), str(harness)],
        check=True,
    )
    res = subprocess.run(
        [str(java), "-Dfile.encoding=UTF-8", "-cp", str(cls), "Harness", str(base), str(good), str(foreign), str(bad_dim)],
        check=True,
        capture_output=True,
        text=True,
    )
    lines = dict(line.split("=", 1) for line in res.stdout.strip().splitlines())
    assert lines["GOOD"] == "true:5:64"
    assert lines["FOREIGN"] == "false:true"
    assert lines["BADDIM"] == "false:true"
    assert lines["SCHED"] == "3x7+1x9"
    base_sec, delta_sec = [int(x) for x in lines["ETA"].split(":")]
    assert 370 <= base_sec <= 405
    assert 50 <= delta_sec <= 58


def write_gguf_typed(path, tensors):
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), 0)
    for name, dims, ggml_type in tensors:
        raw = name.encode("utf-8")
        buf += struct.pack("<Q", len(raw)) + raw
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", ggml_type, 0)
    path.write_bytes(bytes(buf))


def test_model_check_distinguishes_w8a16_non_w8a16_and_foreign_gguf(tmp_path):
    javac = _javac()
    if not javac:
        pytest.skip("jdk17 not unpacked")
    java = javac.parent / "java.exe"
    w8 = tmp_path / "moss_w8.gguf"
    write_gguf_typed(
        w8,
        [
            ("diffusion_model.layers.0.attention.qkv.weight", [3072, 9216], 8),
            ("diffusion_model.layers.0.attention.out.weight", [3072, 3072], 8),
            ("diffusion_model.layers.0.feed_forward.w1.weight", [3072, 8192], 8),
        ],
    )
    q4 = tmp_path / "moss_q4k.gguf"
    write_gguf_typed(
        q4,
        [
            ("diffusion_model.layers.0.attention.qkv.weight", [3072, 9216], 12),
            ("diffusion_model.layers.0.attention.out.weight", [3072, 3072], 12),
        ],
    )
    foreign = tmp_path / "other_llm.gguf"
    write_gguf_typed(foreign, [("blk.0.attn_q.weight", [4096, 4096], 8)])
    harness = tmp_path / "ModelHarness.java"
    harness.write_text(
        "import com.at2i.node.ModelCheck;\n"
        "import java.io.File;\n"
        "public class ModelHarness {\n"
        "  public static void main(String[] a) {\n"
        "    ModelCheck.Verdict v1 = ModelCheck.check(new File(a[0]));\n"
        "    ModelCheck.Verdict v2 = ModelCheck.check(new File(a[1]));\n"
        "    ModelCheck.Verdict v3 = ModelCheck.check(new File(a[2]));\n"
        "    System.out.println(\"W8=\" + v1.ok + \":\" + v1.w8a16 + \":\" + v1.quantSummary);\n"
        "    System.out.println(\"Q4=\" + v2.ok + \":\" + v2.w8a16 + \":\" + v2.quantSummary + \":\" + !v2.reason.isEmpty());\n"
        "    System.out.println(\"FOREIGN=\" + v3.ok + \":\" + !v3.reason.isEmpty());\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    cls = tmp_path / "mcls"
    cls.mkdir()
    subprocess.run(
        [str(javac), "-encoding", "UTF-8", "-d", str(cls), str(NODE / "ModelCheck.java"), str(harness)],
        check=True,
    )
    res = subprocess.run(
        [str(java), "-Dfile.encoding=UTF-8", "-cp", str(cls), "ModelHarness", str(w8), str(q4), str(foreign)],
        check=True,
        capture_output=True,
        text=True,
    )
    lines = dict(line.split("=", 1) for line in res.stdout.strip().splitlines())
    assert lines["W8"] == "true:true:W8A16 (Q8_0)"
    assert lines["Q4"] == "true:false:Q4_K:true"
    assert lines["FOREIGN"] == "false:true"
