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


def start_device_service(tmp_path, token="", keep=True):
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
    module.Handler.keep_in_gallery = keep
    module.SHARED_DIRS = [tmp_path / "shared"]
    module.gallery_folder = lambda: tmp_path / "gallery"
    (tmp_path / "gallery").mkdir(parents=True, exist_ok=True)
    (tmp_path / "shared").mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", 0), module.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, server.server_address[1]


def test_the_interface_is_served_without_a_token(tmp_path):
    server, port = start_device_service(tmp_path, token="secret")
    try:
        body, status = client.request("127.0.0.1", "/", port=port)
        assert status == 200
        text = body.decode("utf-8")
        assert "文生图" in text
        assert "/v1/images/generations" in text
    finally:
        server.shutdown()


def test_the_interface_has_one_prompt_box_and_one_main_button(tmp_path):
    server, port = start_device_service(tmp_path)
    try:
        body, _ = client.request("127.0.0.1", "/", port=port)
        text = body.decode("utf-8")
        assert text.count("id=\"prompt\"") == 1
        assert text.count("id=\"go\"") == 1
        assert "max-width" in text
    finally:
        server.shutdown()


def test_the_gallery_is_listed(tmp_path):
    server, port = start_device_service(tmp_path)
    module = load_device_service()
    module.save_to_gallery(b"\x89PNG\r\n\x1a\none", "a cat")
    try:
        body, _ = client.request("127.0.0.1", "/gallery", port=port)
        answer = json.loads(body.decode("utf-8"))
        assert answer["items"]
        assert answer["items"][0]["prompt"] == "a cat"
        assert answer["folder"]
    finally:
        server.shutdown()


def test_a_picture_can_be_fetched_back_from_the_gallery(tmp_path):
    server, port = start_device_service(tmp_path)
    module = load_device_service()
    module.save_to_gallery(b"\x89PNG\r\n\x1a\ntwo", "a fox")
    try:
        body, status = client.request("127.0.0.1", "/gallery", port=port)
        name = json.loads(body.decode("utf-8"))["items"][0]["name"]
        raw, status = client.request("127.0.0.1", "/gallery/" + name, port=port)
        assert status == 200
        assert raw.startswith(b"\x89PNG")
    finally:
        server.shutdown()


def test_saving_a_picture_exports_it_to_the_shared_album_folder_without_copying_the_gallery(tmp_path):
    server, port = start_device_service(tmp_path)
    raw = base64.b64encode(b"\x89PNG\r\n\x1a\nthree").decode("ascii")
    try:
        body, status = client.request(
            "127.0.0.1",
            "/save",
            method="POST",
            payload={"b64": raw, "prompt": "a bird"},
            port=port,
        )
        answer = json.loads(body.decode("utf-8"))
        assert status == 200
        assert answer["ok"] is True
        assert answer["path"].endswith(".png")
        assert answer["folder"] == str(tmp_path / "shared")
        assert answer["display_name"] == answer["path"].replace("\\", "/").split("/")[-1]
        assert answer["display_name"].startswith("at2i-")
        assert answer["display_name"].endswith(".png")
        assert answer["bytes"] == len(base64.b64decode(raw))
        assert answer["already_existed"] is False
        assert answer["uri"].startswith("file://")
        assert len(list((tmp_path / "shared").glob("at2i-*.png"))) == 1
        assert list((tmp_path / "gallery").glob("*.png")) == []
    finally:
        server.shutdown()


def test_a_saved_picture_also_lands_in_the_shared_album_folder(tmp_path):
    server, port = start_device_service(tmp_path)
    raw = base64.b64encode(b"\x89PNG\r\n\x1a\nshared").decode("ascii")
    try:
        first, _ = client.request(
            "127.0.0.1",
            "/save",
            method="POST",
            payload={"b64": raw, "prompt": "a bird"},
            port=port,
        )
        second, _ = client.request(
            "127.0.0.1",
            "/save",
            method="POST",
            payload={"b64": raw, "prompt": "a bird"},
            port=port,
        )
        first_answer = json.loads(first.decode("utf-8"))
        second_answer = json.loads(second.decode("utf-8"))
        assert first_answer["already_existed"] is False
        assert second_answer["already_existed"] is True
        assert second_answer["display_name"] == first_answer["display_name"]
        assert second_answer["path"] == first_answer["path"]
        shared = list((tmp_path / "shared").glob("at2i-*.png"))
        assert len(shared) == 1
    finally:
        server.shutdown()


def test_a_saved_picture_is_announced_to_the_media_scanner(tmp_path, monkeypatch):
    server, port = start_device_service(tmp_path)
    module = load_device_service()
    seen = []
    monkeypatch.setattr(module.shutil, "which", lambda name: "/system/bin/am")
    monkeypatch.setattr(module.subprocess, "run", lambda command, **kwargs: seen.append(command))
    raw = base64.b64encode(b"\x89PNG\r\n\x1a\nscan").decode("ascii")
    try:
        body, _ = client.request(
            "127.0.0.1",
            "/save",
            method="POST",
            payload={"b64": raw, "prompt": "a bird"},
            port=port,
        )
        answer = json.loads(body.decode("utf-8"))
        assert "shared" in answer["path"]
        assert seen and seen[0][0] == "am"
        assert "MEDIA_SCANNER_SCAN_FILE" in " ".join(seen[0])
        client.request(
            "127.0.0.1",
            "/save",
            method="POST",
            payload={"b64": raw, "prompt": "a bird"},
            port=port,
        )
        assert len(seen) == 1
    finally:
        server.shutdown()


def test_a_generated_picture_lands_in_the_gallery_by_itself(tmp_path, monkeypatch):
    server, port = start_device_service(tmp_path)
    module = load_device_service()
    scans = []
    monkeypatch.setattr(module, "scan_media", lambda path: scans.append(path))

    def fake_generate(root, prompt, steps, seed, width, height):
        return base64.b64encode(b"\x89PNG\r\n\x1a\ngenerated").decode("ascii"), None

    monkeypatch.setattr(module, "generate", fake_generate)
    try:
        body, _ = client.request(
            "127.0.0.1",
            "/v1/images/generations",
            method="POST",
            payload={"prompt": "a dog"},
            port=port,
        )
        answer = json.loads(body.decode("utf-8"))
        assert answer["saved"].endswith(".png")
        assert answer["name"] == answer["saved"].replace("\\", "/").split("/")[-1]
        assert answer["seed"] == answer["data"][0]["seed"]
        written = list((tmp_path / "gallery").glob("at2i-*.png"))
        assert len(written) == 1
        sidecar = list((tmp_path / "gallery").glob("at2i-*.png.json"))
        assert len(sidecar) == 1
        stored = json.loads(sidecar[0].read_text(encoding="utf-8"))
        assert stored["prompt"] == "a dog"
        assert stored["seed"] == answer["seed"]
        assert list((tmp_path / "shared").glob("*")) == []
        assert scans == []
    finally:
        server.shutdown()


def test_the_gallery_can_be_turned_off(tmp_path, monkeypatch):
    server, port = start_device_service(tmp_path, keep=False)
    module = load_device_service()

    def fake_generate(root, prompt, steps, seed, width, height):
        return base64.b64encode(b"\x89PNG\r\n\x1a\nquiet").decode("ascii"), None

    monkeypatch.setattr(module, "generate", fake_generate)
    try:
        body, _ = client.request(
            "127.0.0.1",
            "/v1/images/generations",
            method="POST",
            payload={"prompt": "a dog"},
            port=port,
        )
        answer = json.loads(body.decode("utf-8"))
        assert answer["saved"] == ""
        assert list((tmp_path / "gallery").glob("at2i-*.png")) == []
    finally:
        server.shutdown()


def test_a_gallery_name_that_escapes_the_folder_is_refused(tmp_path):
    server, port = start_device_service(tmp_path)
    try:
        client.request("127.0.0.1", "/gallery/../secret", port=port)
        raise AssertionError("the device served a file outside the gallery")
    except client.ClientError as error:
        assert "400" in str(error)
    finally:
        server.shutdown()


def test_the_interface_gets_a_session_cookie(tmp_path):
    server, port = start_device_service(tmp_path, token="secret")
    try:
        proc = client.urllib.request.Request("http://127.0.0.1:%d/" % port)
        with client.urllib.request.urlopen(proc, timeout=30) as response:
            cookie = response.headers.get("Set-Cookie", "")
            assert "at2i_session=" in cookie
    finally:
        server.shutdown()


def test_a_session_cookie_can_call_the_api_without_the_token(tmp_path, monkeypatch):
    server, port = start_device_service(tmp_path, token="secret")
    module = load_device_service()
    monkeypatch.setattr(module, "generate", lambda *args: ("cG5n", None))
    try:
        body, status = client.request("127.0.0.1", "/health", port=port)
        assert status == 401
    except client.ClientError as error:
        assert "401" in str(error)
    try:
        proc = client.urllib.request.Request("http://127.0.0.1:%d/" % port)
        with client.urllib.request.urlopen(proc, timeout=30) as response:
            cookie = response.headers.get("Set-Cookie", "").split(";")[0]
        body, status = client.request(
            "127.0.0.1",
            "/health",
            port=port,
            headers={"Cookie": cookie},
        )
        assert status == 200
    finally:
        server.shutdown()
