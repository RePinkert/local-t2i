import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "host"))

from at2i import parsing
from at2i import spike

DF = """Filesystem      Size  Used Avail Use% Mounted on
/dev/block/dm-9  111G   18G   93G  17% /data
"""


def test_avail_is_read_in_bytes():
    assert parsing.parse_df_avail_bytes(DF) == 93 * 1024 ** 3


def test_avail_handles_the_other_units():
    assert parsing.parse_df_avail_bytes("Mounted\n/dev/x  1T  1M  512M  1% /data\n") == 512 * 1024 ** 2
    assert parsing.parse_df_avail_bytes("Mounted\n/dev/x  1T  1M  7K  1% /data\n") == 7 * 1024
    assert parsing.parse_df_avail_bytes("Mounted\n/dev/x  1T  1M  4096  1% /data\n") == 4096


def test_avail_is_none_when_the_mount_is_missing():
    assert parsing.parse_df_avail_bytes("nothing useful\n") is None


def test_weights_bytes_sums_only_the_wanted_entries():
    manifest = {
        "entries": [
            {"id": "a", "size_bytes": 100},
            {"id": "b", "size_bytes": 250},
            {"id": "c", "size_bytes": 999},
        ]
    }
    assert spike.weights_bytes(manifest, ("a", "b")) == 350
    assert spike.weights_bytes(manifest, ()) == 0


def test_the_build_allowance_covers_the_source_and_the_build_tree():
    assert spike.BUILD_ALLOWANCE_BYTES >= 1024 ** 3