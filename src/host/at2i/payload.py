import argparse
import json
import tarfile
from pathlib import Path

from .push import normalize_text

ROOT = Path(__file__).resolve().parents[3]


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "artifacts" / "payload"))
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "models" / "models.manifest.json").read_text(encoding="utf-8"))
    entries = {entry["id"]: entry for entry in manifest["entries"]}
    lines = []
    for entry_id, prefix in (
        ("moss-image-sft-q4-k-gguf", "MODEL"),
        ("qwen3-5-9b-iq2-xxs-gguf", "LLM"),
        ("flux2-vae-small", "VAE"),
        ("moss-image-tokenizer", "TOKENIZER"),
    ):
        entry = entries[entry_id]
        device_file = entry["device_file"]
        lines.append("%s_FILE=%s" % (prefix, device_file.split("/")[-1]))
        lines.append("%s_URL=%s" % (prefix, entry["url"]))
        lines.append("%s_SHA256=%s" % (prefix, entry["sha256"]))
    (out / "weights.env").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for name in ("standalone.sh", "serve.py"):
        (out / name).write_bytes(normalize_text((ROOT / "src" / "device" / name).read_bytes()))
    archive = out / "payload.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        for name in ("standalone.sh", "serve.py", "weights.env"):
            bundle.add(out / name, arcname=name)
    print("payload ready: %s" % out)
    for item in sorted(out.iterdir()):
        print("  %s %d bytes" % (item.name, item.stat().st_size))
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main(sys.argv[1:]))
