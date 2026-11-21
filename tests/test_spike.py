import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "host"))

from at2i import push
from at2i import spike

DEVICE_LOG = """[I] sampling completed, taking 13.42s --- image.cpp:1038
[I] latent 1 decoded, taking 1.11s --- image.cpp:755
[I] generate_image completed in 15.09s --- image.cpp:1227
	Maximum resident set size (kbytes): 1832044
"""


def test_run_as_argv_keeps_the_redirect_inside_the_app_shell():
    argv = push.run_as_argv("cat > files/home/x.bin")
    assert argv[-1] == "run-as com.termux sh -c 'cat > files/home/x.bin'"
    assert argv[-2] == "shell"


def test_run_as_argv_never_leaves_the_device_shell_to_expand_the_redirect():
    argv = push.run_as_argv("cat > files/home/x.bin")
    command = argv[-1]
    assert command.count("'") == 2
    assert command.endswith("'")


def test_parse_log_reads_sampling_decode_total_and_peak_rss():
    parsed = spike.parse_log(DEVICE_LOG)
    assert parsed["sampling_seconds"] == 13.42
    assert parsed["decode_seconds"] == 1.11
    assert parsed["total_seconds"] == 15.09
    assert parsed["peak_rss_kb"] == 1832044


def test_parse_log_keeps_missing_numbers_as_none():
    parsed = spike.parse_log("nothing useful here")
    assert parsed["sampling_seconds"] is None
    assert parsed["peak_rss_kb"] is None
