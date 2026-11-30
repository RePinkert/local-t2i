from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NODE = ROOT / "src" / "apk" / "node"


def read(name):
    return (NODE / "com" / "at2i" / "node" / name).read_text(encoding="utf-8")


def test_the_cpu_fallback_strips_every_gpu_only_flag():
    server = read("NodeServer.java")
    fallback = server[server.index("falling back to the cpu"):]
    for flag in ("--params-backend", "--max-vram", "--disable-prefetch", "--conv-direct", "--flash-attn", "--lora-apply-mode", "--type"):
        assert '"%s".equals(item)' % flag in fallback, flag


def test_the_gpu_result_passes_three_guards_before_it_is_served():
    server = read("NodeServer.java")
    assert "unetPeak < 2.0 || unetPeak > 20.0" in server
    check = read("PictureCheck.java")
    assert "small / full < 0.6" in check
    assert "seen.size() < 2000" in check
