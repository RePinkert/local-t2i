import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "host"))

from at2i import push


def test_resume_offset_starts_over_when_the_device_has_more_than_we_have():
    assert push.resume_offset(100, 50) == 0
    assert push.resume_offset(-1, 50) == 0
    assert push.resume_offset(50, 50) == 50
    assert push.resume_offset(20, 50) == 20


def test_chunk_plan_covers_the_remainder_without_gaps():
    plan = push.chunk_plan(1000, 0, 300)
    assert plan == [(0, 300), (300, 300), (600, 300), (900, 100)]
    assert sum(size for _, size in plan) == 1000


def test_chunk_plan_starts_from_an_existing_offset():
    plan = push.chunk_plan(1000, 750, 300)
    assert plan == [(750, 250)]
    assert plan[0][0] + plan[0][1] == 1000


def test_chunk_plan_of_an_already_complete_file_is_empty():
    assert push.chunk_plan(1000, 1000, 300) == []
