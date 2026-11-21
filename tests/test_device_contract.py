import base64
import importlib.util
import json
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "host"))

from at2i import client


DEVICE_SERVICE = None


def load_device_service():
    global DEVICE_SERVICE
    if DEVICE_SERVICE is not None:
        return DEVICE_SERVICE
    path = ROOT / "src" / "device" / "serve.py"
    spec = importlib.util.spec_from_file_location("at2i_device_serve", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    DEVICE_SERVICE = module
    return module


def start_device_service(tmp_path, token=""):
    module = load_device_service()
    root = tmp_path / "device"
    (root / "out").mkdir(parents=True)
    (root / "out" / "result.json").write_text(
        json.dumps({"schema": "at2i-standalone/1", "total_seconds": 42.0}),
        encoding="utf-8",
    )
    (root / "out" / "standalone-ref.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
    module.Handler.root = str(root)
    module.Handler.expected = token
    server = ThreadingHTTPServer(("127.0.0.1", 0), module.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, server.server_address[1]


def test_the_device_answers_health(tmp_path):
    server, port = start_device_service(tmp_path)
    try:
        answer = client.health("127.0.0.1", port=port)
        assert answer["ok"] is True
    finally:
        server.shutdown()


def test_the_device_serves_the_measured_result(tmp_path):
    server, port = start_device_service(tmp_path)
    try:
        answer = client.result("127.0.0.1", port=port)
        assert answer["schema"] == "at2i-standalone/1"
        assert answer["total_seconds"] == 42.0
    finally:
        server.shutdown()


def test_the_device_serves_the_reference_image(tmp_path):
    server, port = start_device_service(tmp_path)
    try:
        body = client.image("127.0.0.1", port=port)
        assert body.startswith(b"\x89PNG")
    finally:
        server.shutdown()


def test_the_device_refuses_a_call_without_the_token(tmp_path):
    server, port = start_device_service(tmp_path, token="secret")
    try:
        client.health("127.0.0.1", port=port)
        raise AssertionError("the device answered without a token")
    except client.ClientError as error:
        assert "401" in str(error)
    finally:
        server.shutdown()


def test_the_device_accepts_the_token(tmp_path):
    server, port = start_device_service(tmp_path, token="secret")
    try:
        answer = client.health("127.0.0.1", token="secret", port=port)
        assert answer["ok"] is True
    finally:
        server.shutdown()


def test_the_generation_shape_is_the_openai_one(tmp_path, monkeypatch):
    server, port = start_device_service(tmp_path)
    module = load_device_service()
    payload = b"\x89PNG\r\n\x1a\ngenerated"

    def fake_generate(root, prompt, steps, seed, width, height):
        assert prompt == "a lovely cat"
        assert steps == 4
        assert seed == 42
        return base64.b64encode(payload).decode("ascii"), None

    monkeypatch.setattr(module, "generate", fake_generate)
    try:
        body, answer = client.generate("127.0.0.1", "a lovely cat", port=port)
        assert body == payload
        assert answer["data"][0]["b64_json"]
        assert "created" in answer
    finally:
        server.shutdown()


def test_a_generation_error_is_reported(tmp_path, monkeypatch):
    server, port = start_device_service(tmp_path)
    module = load_device_service()

    def fake_generate(root, prompt, steps, seed, width, height):
        return None, "no checkpoint"

    monkeypatch.setattr(module, "generate", fake_generate)
    try:
        client.generate("127.0.0.1", "a lovely cat", port=port)
        raise AssertionError("the client accepted an error answer")
    except client.ClientError as error:
        assert "no checkpoint" in str(error)
    finally:
        server.shutdown()


def test_the_client_keeps_the_openai_request_fields(tmp_path, monkeypatch):
    server, port = start_device_service(tmp_path)
    module = load_device_service()
    seen = {}

    def fake_generate(root, prompt, steps, seed, width, height):
        seen["prompt"] = prompt
        seen["steps"] = steps
        seen["seed"] = seed
        seen["width"] = width
        seen["height"] = height
        return base64.b64encode(b"png").decode("ascii"), None

    monkeypatch.setattr(module, "generate", fake_generate)
    try:
        client.generate(
            "127.0.0.1",
            "a red fox",
            steps=6,
            seed=7,
            width=384,
            height=384,
            port=port,
        )
    finally:
        server.shutdown()
    assert seen == {"prompt": "a red fox", "steps": 6, "seed": 7, "width": 384, "height": 384}