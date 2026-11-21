import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "host"))

from at2i import parsing

REAL = """Filesystem       Size Used Avail Use% Mounted on
/dev/block/dm-62 461G 213G  248G  47% /data/user/0
8
\t\ttotal        used        free      shared     buffers
Mem:            11344       11226         118          36           3
-/+ buffers/cache:          11223         121
Swap:           12287        3440        8847
"""


def test_the_df_row_is_found_when_the_mount_point_is_a_subpath():
    rows = parsing.parse_df_h(REAL)
    assert rows["filesystem"] == "/dev/block/dm-62"
    assert rows["avail"] == "248G"
    assert rows["mount"] == "/data/user/0"


def test_the_free_row_is_never_mistaken_for_a_df_row():
    assert parsing.parse_df_avail_bytes(REAL) == 248 * 1024 ** 3


def test_a_plain_df_output_still_parses():
    text = (
        "Filesystem      Size  Used Avail Use% Mounted on\n"
        "/dev/block/dm-9  111G   18G   93G  17% /data\n"
    )
    assert parsing.parse_df_avail_bytes(text) == 93 * 1024 ** 3


def test_a_kilobyte_listing_gives_plain_bytes():
    text = (
        "Filesystem       1K-blocks      Used Available Use% Mounted on\n"
        "/dev/block/dm-62 483678188 223648052 259899064  47% /data/user/0\n"
    )
    assert parsing.parse_df_avail_bytes(text) == 259899064 * 1024


def test_nothing_to_parse_gives_nothing():
    assert parsing.parse_df_avail_bytes("") is None
    assert parsing.parse_df_h("") == {}