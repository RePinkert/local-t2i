import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "host"))


def load():
    path = ROOT / "scripts" / "bench-report.py"
    spec = importlib.util.spec_from_file_location("bench_report", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_log(tmp_path, name, gap):
    lines = [
        "100.0 [I] start",
        "110.0 [E] unet out: min -1 max 1",
        "%.1f [E] unet out: min -1 max 1" % (110.0 + gap),
        "%.1f [E] unet out: min -1 max 1" % (110.0 + 2 * gap),
        "%.1f [E] unet out: min -1 max 1" % (110.0 + 3 * gap),
        "%.1f [I] sampling completed, taking x" % (111.0 + 3 * gap),
        "%.1f [I] generate_image completed in y" % (115.0 + 3 * gap),
    ]
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_analyze_reads_steps_and_wall():
    module = load()
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        run = module.analyze(write_log(Path(tmp), "ts8b-cpu1.log", 35))
    assert run["backend"] == "cpu"
    assert run["steps"] == [35.0, 35.0, 35.0]
    assert run["steady_seconds"] == 35.0
    assert run["wall_seconds"] == 120.0


def test_aggregate_scores_the_gpu_goal():
    module = load()
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        cpu = module.analyze(write_log(Path(tmp), "ts8b-cpu1.log", 35))
        gpu = module.analyze(write_log(Path(tmp), "ts8b-deq-cache.log", 33))
    report = module.aggregate([cpu, gpu])
    assert report["gpu_compute"] is True
    assert report["cpu_wall_seconds"] == 120.0
    assert report["gpu_wall_seconds"] == 114.0
    assert report["meets_goal"] is True


def test_aggregate_marks_a_slower_gpu_as_missing_the_goal():
    module = load()
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        cpu = module.analyze(write_log(Path(tmp), "ts8b-cpu1.log", 35))
        gpu = module.analyze(write_log(Path(tmp), "ts8b-deq-cache.log", 40))
    report = module.aggregate([cpu, gpu])
    assert report["meets_goal"] is False
    assert report["wall_clock_ratio"] == 1.125
