import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "host"))

from at2i import verdict


def test_no_measurement_yet_has_no_route():
    decision = verdict.judge({"device": {}})
    advice = verdict.recommend(decision)
    assert "run the spike" in advice


def test_a_dead_device_side_route_asks_for_a_goal_rewrite():
    decision = verdict.judge({"device": {"total_seconds": 120.0}})
    advice = verdict.recommend(decision)
    assert "rewrite the goal" in advice


def test_a_working_cpu_route_points_at_termux():
    decision = verdict.judge({"device": {"total_seconds": 12.0}})
    advice = verdict.recommend(decision)
    assert "termux" in advice
    assert "cpu" in advice


def test_a_killed_background_run_points_at_an_apk_shell():
    decision = verdict.judge(
        {
            "device": {"total_seconds": 12.0},
            "background_kill": {"survived": False, "kills": [{"reason": "LOW_MEMORY"}]},
        }
    )
    advice = verdict.recommend(decision)
    assert "apk" in advice
    assert "foreground service" in advice


def test_a_vulkan_route_names_the_vulkan_backend():
    decision = verdict.judge(
        {
            "device": {"total_seconds": 95.0},
            "vulkan": {"log": {"total_seconds": 8.0}},
        }
    )
    advice = verdict.recommend(decision)
    assert "vulkan" in advice