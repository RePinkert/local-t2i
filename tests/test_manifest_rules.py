import json
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "models" / "models.manifest.json"
GGUF_TYPES = ROOT / "scripts" / "gguf-types.py"


def entries():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))["entries"]


def spec_of(entry):
    return ",".join("%s:%d" % (key, value) for key, value in sorted(entry["tensor_types"].items()))


def write_gguf(path, tensors):
    out = b"GGUF" + struct.pack("<I", 3)
    out += struct.pack("<QQ", len(tensors), 0)
    for name, dims, tensor_type in tensors:
        raw = name.encode("utf-8")
        out += struct.pack("<Q", len(raw)) + raw
        out += struct.pack("<I", len(dims))
        for dim in dims:
            out += struct.pack("<Q", dim)
        out += struct.pack("<I", tensor_type)
        out += struct.pack("<Q", 0)
    path.write_bytes(out)


def run_expect(path, spec):
    return subprocess.run(
        [sys.executable, str(GGUF_TYPES), "--expect", str(path), spec],
        capture_output=True,
        text=True,
    )


def test_every_gguf_entry_records_the_tensor_type_fingerprint():
    seen = 0
    for entry in entries():
        if not entry["file"].endswith(".gguf"):
            continue
        seen += 1
        fingerprint = entry.get("tensor_types")
        assert fingerprint, entry["id"]
        total = sum(fingerprint.values())
        assert total > 0, entry["id"]
        for label, count in fingerprint.items():
            assert label == label.upper(), entry["id"]
            assert isinstance(count, int) and count > 0, entry["id"]
    assert seen >= 2


def test_the_fetch_path_verifies_the_fingerprint_after_the_hash():
    text = (ROOT / "scripts" / "fetch-models.ps1").read_text(encoding="utf-8")
    assert "gguf-types.py" in text
    assert "--expect" in text
    assert "tensor_types" in text


def test_the_fingerprint_checker_accepts_a_matching_histogram(tmp_path):
    target = tmp_path / "tiny.gguf"
    write_gguf(target, [("a", (4,), 1), ("b", (2, 2), 2)])
    proc = run_expect(target, "F16:1,Q4_0:1")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "tensor types ok" in proc.stdout


def test_the_fingerprint_checker_refuses_a_mismatch(tmp_path):
    target = tmp_path / "tiny.gguf"
    write_gguf(target, [("a", (4,), 1)])
    proc = run_expect(target, "F16:1,Q4_0:1")
    assert proc.returncode != 0
    assert "mismatch" in proc.stdout


def test_a_local_gguf_matches_its_recorded_fingerprint():
    present = 0
    checked = 0
    for entry in entries():
        if "tensor_types" not in entry:
            continue
        hits = list((ROOT / "models").rglob(entry["file"]))
        if not hits:
            continue
        present += 1
        proc = run_expect(hits[0], spec_of(entry))
        assert proc.returncode == 0, proc.stdout + proc.stderr
        checked += 1
    assert checked == present


def test_every_lora_entry_has_checksum_size_and_credit():
    import re

    seen = 0
    for entry in entries():
        if entry.get("role") != "lora":
            continue
        seen += 1
        assert entry.get("type") == "lora", entry["id"]
        assert entry["file"].endswith(".safetensors"), entry["id"]
        assert entry["device_file"] == "models/loras/" + entry["file"], entry["id"]
        assert entry["url"].startswith("https://"), entry["id"]
        assert isinstance(entry.get("size_bytes"), int) and entry["size_bytes"] > 0, entry["id"]
        assert re.fullmatch(r"[0-9a-f]{64}", entry.get("sha256", "")), entry["id"]
        assert entry.get("credit"), entry["id"]
        assert entry.get("source_url", "").startswith("https://"), entry["id"]
        assert entry.get("license"), entry["id"]
    assert seen >= 1


def test_a_local_lora_matches_its_recorded_sha256():
    import hashlib

    for entry in entries():
        if entry.get("role") != "lora":
            continue
        local = ROOT / "models" / "loras" / entry["file"]
        if not local.is_file():
            continue
        assert local.stat().st_size == entry["size_bytes"], entry["id"]
        digest = hashlib.sha256(local.read_bytes()).hexdigest()
        assert digest == entry["sha256"], entry["id"]
