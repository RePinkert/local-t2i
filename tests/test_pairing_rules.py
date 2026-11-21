import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAIRING = ROOT / "scripts" / "pair-wireless.ps1"


def script_text():
    return PAIRING.read_text(encoding="utf-8")


def test_the_pairing_script_exists_and_pairs_before_connecting():
    text = script_text()
    assert "pair $Pairing $Code" in text
    assert "connect $Connect" in text
    assert text.index("pair $Pairing $Code") < text.index("connect $Connect")


def test_the_pairing_script_goes_through_the_adb_wrapper():
    text = script_text()
    assert "adb.ps1" in text
    assert "platform-tools\\adb.exe" not in text


def test_the_pairing_script_defaults_the_connect_address_to_the_pairing_one():
    assert re.search(r"\$Connect\s*=\s*''", script_text())
    assert "if ($Connect -eq '') { $Connect = $Pairing }" in script_text()


def test_the_pairing_script_reports_failure_instead_of_silently_continuing():
    text = script_text()
    assert text.count("exit 1") >= 2