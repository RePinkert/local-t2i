from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NODE = ROOT / "src" / "apk" / "node" / "com" / "at2i" / "node"


def test_dual_engine_router_and_dev_api_contract():
    server = (NODE / "NodeServer.java").read_text(encoding="utf-8")
    store = (NODE / "ModelStore.java").read_text(encoding="utf-8")
    tiny = (NODE / "TinyHttp.java").read_text(encoding="utf-8")
    telemetry = (NODE / "SystemTelemetry.java").read_text(encoding="utf-8")
    lora = (NODE / "LoraCheck.java").read_text(encoding="utf-8")

    assert "dev_session.json" in server
    assert '"/dev/runs"' in server
    assert '"/dev/logs"' in server
    assert '"/dev/runtime/action"' in server
    assert '"/loras/toggle"' in server
    assert '"/loras/strength"' in server
    assert "x-at2i-token" in server
    assert "Access-Control-Allow-Origin" not in tiny
    assert "127.0.0.1" in tiny
    assert "activeLoras" in store
    assert "effectiveEngine" in store
    assert "hasUsableNpu" in telemetry
    assert "isDimensity9400Class" in telemetry
    assert "checkUniversal" in lora


def test_dev_phone_cli_exists_and_handles_usb_and_lan():
    cli = (ROOT / "scripts" / "dev-phone.py").read_text(encoding="utf-8")
    assert "dev_session.json" in cli
    assert "adb" in cli
    assert "--lan" in cli
    assert "Wireless Dev Mode" in cli
    assert "trace.json" in cli
    assert "logcat.txt" in cli
    assert "--no-save-gallery" in cli
    assert "not args.no_save_gallery" in cli
