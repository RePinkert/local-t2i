import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "host"))

from at2i import verdict


def base(**extra):
    summary = {"device": {"total_seconds": 12.0, "peak_rss_kb": 1832044}}
    summary.update(extra)
    return summary


def test_missing_device_run_is_not_judged():
    result = verdict.judge({"device": {}})
    assert result["viable"] is None
    assert result["reasons"]


def test_fast_cpu_run_is_viable_on_termux():
    result = verdict.judge(base())
    assert result["viable"] is True
    assert result["backend"] == "cpu"
    assert result["carrier"] == "termux"


def test_slow_cpu_run_without_vulkan_kills_the_device_side_plan():
    summary = base(device={"total_seconds": 95.0, "peak_rss_kb": 1832044})
    result = verdict.judge(summary)
    assert result["viable"] is False
    assert result["backend"] == "cpu"


def test_a_working_vulkan_run_makes_a_slow_cpu_run_viable():
    summary = base(
        device={"total_seconds": 95.0, "peak_rss_kb": 1832044},
        vulkan={"log": {"total_seconds": 9.0}},
    )
    result = verdict.judge(summary)
    assert result["backend"] == "vulkan"
    assert result["viable"] is True


def test_a_killed_background_run_forces_the_apk_carrier():
    summary = base(background_kill={"survived": False, "kills": [{"reason": "LOW_MEMORY"}]})
    result = verdict.judge(summary)
    assert result["carrier"] == "apk"
    assert result["viable"] is True


def test_high_peak_memory_is_called_out():
    summary = base(device={"total_seconds": 10.0, "peak_rss_kb": 4 * 1024 * 1024})
    result = verdict.judge(summary)
    assert any("peak rss" in reason for reason in result["reasons"])


def test_the_verdict_scores_the_gpu_goal():
    bench = {"gpu_compute": True, "wall_clock_ratio": 0.93, "meets_goal": True}
    result = verdict.judge(base(), bench)
    assert result["meets_goal"] is True
    assert result["gpu_compute"] is True
    assert result["wall_clock_ratio"] == 0.93
    assert "gpu-first" in verdict.recommend(result)


def test_the_verdict_wants_more_kernel_work_when_the_gpu_is_slower():
    bench = {"gpu_compute": True, "wall_clock_ratio": 1.37, "meets_goal": False}
    result = verdict.judge(base(), bench)
    assert result["meets_goal"] is False
    assert "kernel work" in verdict.recommend(result)
