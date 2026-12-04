from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NODE = ROOT / "src" / "apk" / "node"


def read(name):
    return (NODE / "com" / "at2i" / "node" / name).read_text(encoding="utf-8")


def test_the_lora_retry_stays_on_npu_and_never_falls_back_to_cpu():
    server = read("NodeServer.java")
    assert "retrying on npu without lora" in server
    assert "falling back to the cpu" not in server
    assert "--max-vram" not in server


def test_the_picture_guard_checks_noise_and_color_diversity():
    server = read("NodeServer.java")
    assert "PictureCheck.looksWrong" in server
    check = read("PictureCheck.java")
    assert "small / full < 0.6" in check
    assert "seen.size() < 2000" in check
