import base64
import hashlib
import importlib.util
import json
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "host"))

from at2i import client

PNG = b"\x89PNG\r\n\x1a\ngenerated"
BASE_FIELDS = [
    "name",
    "url",
    "bytes",
    "prompt",
    "seed",
    "steps",
    "accel",
    "width",
    "height",
    "tier",
    "tier_label",
    "aspect",
    "lora",
    "favorite",
    "created",
    "cfg",
    "use_loras",
    "base_steps",
    "tail_steps",
    "base_cfg",
    "tail_cfg",
]
RESPONSE_FIELDS = [field for field in BASE_FIELDS if field != "bytes"]


def load_service():
    path = ROOT / "src" / "device" / "serve.py"
    spec = importlib.util.spec_from_file_location("at2i_gallery_contract_serve", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DeviceService:
    def __init__(self, tmp_path, keep=True, module=None):
        self.tmp_path = tmp_path
        self.module = module if module is not None else load_service()
        self.root = tmp_path / "device"
        (self.root / "out").mkdir(parents=True, exist_ok=True)
        (tmp_path / "gallery").mkdir(parents=True, exist_ok=True)
        (tmp_path / "shared").mkdir(parents=True, exist_ok=True)
        self.module.Handler.root = str(self.root)
        self.module.Handler.expected = ""
        self.module.Handler.keep_in_gallery = keep
        self.module.SHARED_DIRS = [tmp_path / "shared"]
        self.module.gallery_folder = lambda: tmp_path / "gallery"
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self.module.Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def get(self, path):
        body, status = client.request("127.0.0.1", path, port=self.port)
        return json.loads(body.decode("utf-8")), status

    def post(self, path, payload):
        body, status = client.request("127.0.0.1", path, method="POST", payload=payload, port=self.port)
        return json.loads(body.decode("utf-8")), status

    def post_error(self, path, payload):
        try:
            client.request("127.0.0.1", path, method="POST", payload=payload, port=self.port)
        except client.ClientError as error:
            return str(error)
        raise AssertionError("the request unexpectedly succeeded")

    def get_error(self, path):
        try:
            client.request("127.0.0.1", path, port=self.port)
        except client.ClientError as error:
            return str(error)
        raise AssertionError("the request unexpectedly succeeded")


def fake_generator(module, seen, payload=PNG):
    encoded = base64.b64encode(payload).decode("ascii")

    def generate(root, prompt, steps, seed, width, height):
        seen.append({"prompt": prompt, "steps": steps, "seed": seed, "width": width, "height": height})
        return encoded, None

    module.generate = generate


def test_omitted_null_and_negative_seeds_are_drawn_from_a_real_random_source(tmp_path):
    service = DeviceService(tmp_path)
    seen = []
    fake_generator(service.module, seen)
    try:
        answers = []
        for payload in ({}, {"seed": None}, {"seed": -1}, {"seed": -42}):
            request = {"prompt": "a random cat"}
            request.update(payload)
            answer, status = service.post("/v1/images/generations", request)
            assert status == 200
            answers.append(answer)
            seed = answer["seed"]
            assert isinstance(seed, int) and not isinstance(seed, bool)
            assert 0 <= seed <= 2147483646
            assert answer["data"][0]["seed"] == seed
            assert seen[-1]["seed"] == seed
        seeds = [entry["seed"] for entry in seen]
        assert len(set(seeds)) == 4
        assert seeds != [42, 42, 42, 42]
        gallery, status = service.get("/gallery")
        assert status == 200
        by_name = {item["name"]: item for item in gallery["items"]}
        assert len(by_name) == 4
        for answer in answers:
            item = by_name[answer["name"]]
            assert item["seed"] == answer["seed"]
            assert item["url"] == "/gallery/" + answer["name"]
    finally:
        service.close()


def test_explicit_zero_and_positive_seeds_are_forwarded_verbatim(tmp_path):
    service = DeviceService(tmp_path)
    seen = []
    fake_generator(service.module, seen)
    try:
        for wanted in (0, 123456, 2147483647):
            answer, status = service.post(
                "/v1/images/generations",
                {"prompt": "a seeded cat", "seed": wanted},
            )
            assert status == 200
            assert seen[-1]["seed"] == wanted
            assert answer["seed"] == wanted
            assert answer["data"][0]["seed"] == wanted
        gallery, _ = service.get("/gallery")
        by_seed = {item["seed"]: item for item in gallery["items"]}
        assert set(by_seed) == {0, 123456, 2147483647}
    finally:
        service.close()


def test_non_integer_boolean_string_and_out_of_range_seeds_are_refused(tmp_path):
    service = DeviceService(tmp_path)
    seen = []
    fake_generator(service.module, seen)
    try:
        for bad in (True, False, "12", 12.5, 2147483648):
            text = service.post_error("/v1/images/generations", {"prompt": "bad", "seed": bad})
            assert "400" in text
        assert seen == []
        assert list((tmp_path / "gallery").glob("*.png")) == []
    finally:
        service.close()


def test_generation_only_lands_in_the_app_gallery_with_a_sidecar(tmp_path, monkeypatch):
    service = DeviceService(tmp_path)
    seen = []
    fake_generator(service.module, seen)
    scans = []
    monkeypatch.setattr(service.module, "scan_media", lambda path: scans.append(path))
    try:
        answer, status = service.post(
            "/v1/images/generations",
            {
                "prompt": "a dog",
                "steps": 8,
                "width": 768,
                "height": 512,
                "accel": "guided",
                "tier": "768",
                "aspect": "3:2",
                "cfg": 3.0,
                "use_loras": False,
                "base_steps": 0,
                "tail_steps": 0,
                "base_cfg": 0,
                "tail_cfg": 1.0,
            },
        )
        assert status == 200
        for field in RESPONSE_FIELDS:
            assert field in answer, field
        assert answer["prompt"] == "a dog"
        assert answer["steps"] == 8
        assert answer["width"] == 768
        assert answer["height"] == 512
        assert answer["accel"] == "guided"
        assert answer["tier"] == "768"
        assert answer["tier_label"] == "768 均衡"
        assert answer["aspect"] == "3:2"
        assert answer["cfg"] == 3.0
        assert answer["use_loras"] is False
        assert answer["favorite"] is False
        assert answer["base_steps"] == 0
        assert answer["tail_steps"] == 0
        assert answer["base_cfg"] == 0
        assert answer["tail_cfg"] == 1.0
        assert isinstance(answer["created"], int) and answer["created"] > 0
        assert answer["name"].startswith("at2i-") and answer["name"].endswith(".png")
        assert answer["url"] == "/gallery/" + answer["name"]
        assert answer["data"][0]["seed"] == answer["seed"]
        assert answer["data"][0]["name"] == answer["name"]
        assert answer["data"][0]["url"] == answer["url"]
        assert answer["data"][0]["b64_json"]
        gallery = tmp_path / "gallery"
        pngs = list(gallery.glob("*.png"))
        assert len(pngs) == 1
        sidecar = gallery / (pngs[0].name + ".json")
        assert sidecar.is_file()
        stored = json.loads(sidecar.read_text(encoding="utf-8"))
        assert stored["name"] == pngs[0].name
        for field in (
            "name", "prompt", "seed", "steps", "accel", "width", "height", "tier",
            "tier_label", "aspect", "lora", "favorite", "created", "cfg", "use_loras", "base_steps",
            "tail_steps", "base_cfg", "tail_cfg",
        ):
            assert field in stored, field
        assert stored["seed"] == answer["seed"]
        assert stored["prompt"] == "a dog"
        assert stored["tier_label"] == "768 均衡"
        assert stored["aspect"] == "3:2"
        assert list((tmp_path / "shared").glob("*")) == []
        assert scans == []
    finally:
        service.close()


def test_gallery_returns_seed_and_complete_metadata_for_new_pictures(tmp_path):
    service = DeviceService(tmp_path)
    seen = []
    fake_generator(service.module, seen)
    try:
        answer, _ = service.post("/v1/images/generations", {"prompt": "a fox", "seed": 77})
        gallery, status = service.get("/gallery")
        assert status == 200
        assert gallery["folder"] == str(tmp_path / "gallery")
        assert len(gallery["items"]) == 1
        item = gallery["items"][0]
        for field in BASE_FIELDS:
            assert field in item, field
        assert item["name"] == answer["name"]
        assert item["url"] == "/gallery/" + answer["name"]
        assert item["bytes"] == len(PNG)
        assert item["prompt"] == "a fox"
        assert item["seed"] == 77
        assert item["steps"] == answer["steps"]
        assert item["accel"] == answer["accel"]
        assert item["width"] == answer["width"]
        assert item["height"] == answer["height"]
        assert item["tier"] == answer["tier"]
        assert item["tier_label"] == answer["tier_label"]
        assert item["aspect"] == answer["aspect"]
        assert item["lora"] == answer["lora"]
        assert item["favorite"] is False
        assert item["created"] == answer["created"]
        assert item["cfg"] == answer["cfg"]
        assert item["use_loras"] == answer["use_loras"]
        assert item["base_steps"] == answer["base_steps"]
        assert item["tail_steps"] == answer["tail_steps"]
        assert item["base_cfg"] == answer["base_cfg"]
        assert item["tail_cfg"] == answer["tail_cfg"]
    finally:
        service.close()


def test_generation_stays_in_the_gallery_only_when_the_gallery_is_enabled(tmp_path):
    service = DeviceService(tmp_path, keep=False)
    seen = []
    fake_generator(service.module, seen)
    try:
        answer, status = service.post("/v1/images/generations", {"prompt": "quiet", "seed": 11})
        assert status == 200
        assert answer["seed"] == 11
        assert answer["data"][0]["seed"] == 11
        assert answer["saved"] == ""
        assert list((tmp_path / "gallery").glob("*.png")) == []
        assert list((tmp_path / "shared").glob("*")) == []
    finally:
        service.close()


def test_four_serial_draws_produce_four_distinct_metadata_records(tmp_path):
    service = DeviceService(tmp_path)
    seen = []
    fake_generator(service.module, seen)
    try:
        seeds = []
        names = []
        for index in range(4):
            payload = {
                "prompt": "lottery cat",
                "steps": 4,
                "accel": "turbo",
                "width": 512,
                "height": 512,
                "tier": "512",
                "seed": -1,
            }
            answer, status = service.post("/v1/images/generations", payload)
            assert status == 200
            seeds.append(answer["seed"])
            names.append(answer["name"])
            assert answer["data"][0]["seed"] == answer["seed"]
        assert len(set(seeds)) == 4
        assert [entry["seed"] for entry in seen] == seeds
        pngs = list((tmp_path / "gallery").glob("*.png"))
        assert len(pngs) == 4
        gallery, status = service.get("/gallery")
        assert status == 200
        items = {item["name"]: item for item in gallery["items"]}
        assert set(names) <= set(items)
        for name in names:
            item = items[name]
            assert item["prompt"] == "lottery cat"
            assert item["steps"] == 4
            assert item["accel"] == "turbo"
            assert item["width"] == 512
            assert item["height"] == 512
            assert item["tier"] == "512"
            assert item["favorite"] is False
            assert item["seed"] in seeds
    finally:
        service.close()


def test_favorite_mark_persists_across_a_restart(tmp_path):
    service = DeviceService(tmp_path)
    seen = []
    fake_generator(service.module, seen)
    try:
        answer, _ = service.post("/v1/images/generations", {"prompt": "fav cat"})
        name = answer["name"]
        gallery, _ = service.get("/gallery")
        assert gallery["items"][0]["favorite"] is False
        toggled, status = service.post("/gallery/favorite", {"name": name, "favorite": True})
        assert status == 200
        assert toggled["ok"] is True
        assert toggled["favorite"] is True
        assert toggled["item"]["favorite"] is True
        assert toggled["item"]["name"] == name
        assert toggled["item"]["seed"] == answer["seed"]
        gallery, _ = service.get("/gallery")
        assert gallery["items"][0]["favorite"] is True
    finally:
        service.close()
    restarted = DeviceService(tmp_path, module=load_service())
    try:
        gallery, _ = restarted.get("/gallery")
        assert gallery["items"][0]["favorite"] is True
        toggled, status = restarted.post("/gallery/favorite", {"name": name, "favorite": False})
        assert status == 200
        assert toggled["item"]["favorite"] is False
    finally:
        restarted.close()
    third = DeviceService(tmp_path, module=load_service())
    try:
        gallery, _ = third.get("/gallery")
        assert gallery["items"][0]["favorite"] is False
        assert gallery["items"][0]["seed"] == answer["seed"]
    finally:
        third.close()


def test_favorite_validates_names_and_booleans(tmp_path):
    service = DeviceService(tmp_path)
    seen = []
    fake_generator(service.module, seen)
    try:
        answer, _ = service.post("/v1/images/generations", {"prompt": "validate"})
        name = answer["name"]
        for payload in (
            {"favorite": True},
            {"name": 123, "favorite": True},
            {"name": "", "favorite": True},
            {"name": "../a.png", "favorite": True},
            {"name": "a/b.png", "favorite": True},
            {"name": "a\\b.png", "favorite": True},
            {"name": "notpng.json", "favorite": True},
            {"name": name},
            {"name": name, "favorite": "true"},
            {"name": name, "favorite": 1},
            {"name": name, "favorite": None},
        ):
            text = service.post_error("/gallery/favorite", payload)
            assert "400" in text
        missing = service.post_error("/gallery/favorite", {"name": "at2i-missing.png", "favorite": True})
        assert "404" in missing
        traversal = service.post_error("/gallery/favorite", {"name": "../../etc/passwd", "favorite": True})
        assert "400" in traversal
        bad_get = service.get_error("/gallery/../secret")
        assert "400" in bad_get
        sidecar_get = service.get_error("/gallery/" + name + ".json")
        assert "404" in sidecar_get
        gallery, _ = service.get("/gallery")
        assert gallery["items"][0]["favorite"] is False
    finally:
        service.close()


def test_favorite_view_returns_all_old_favorites_beyond_the_default_twenty_four(tmp_path):
    gallery = tmp_path / "gallery"
    gallery.mkdir(parents=True, exist_ok=True)
    base = 1700000000000
    for index in range(30):
        name = "at2i-batch-%02d.png" % index
        (gallery / name).write_bytes(b"\x89PNG\r\n\x1a\n" + bytes([index]))
        sidecar = {
            "name": name,
            "prompt": "batch %d" % index,
            "seed": index,
            "steps": 4,
            "accel": "full",
            "width": 512,
            "height": 512,
            "tier": "512",
            "lora": "",
            "favorite": False,
            "created": base + index,
            "cfg": 3.0,
            "use_loras": True,
            "base_steps": 0,
            "tail_steps": 0,
            "base_cfg": 0,
            "tail_cfg": 1.0,
        }
        (gallery / (name + ".json")).write_text(json.dumps(sidecar), encoding="utf-8")
    service = DeviceService(tmp_path)
    try:
        default, _ = service.get("/gallery")
        assert len(default["items"]) == 24
        default_names = [item["name"] for item in default["items"]]
        assert "at2i-batch-00.png" not in default_names
        assert default_names[0] == "at2i-batch-29.png"
        first, status = service.post("/gallery/favorite", {"name": "at2i-batch-00.png", "favorite": True})
        assert status == 200 and first["item"]["favorite"] is True
        second, status = service.post("/gallery/favorite", {"name": "at2i-batch-01.png", "favorite": True})
        assert status == 200 and second["item"]["favorite"] is True
        favorites, status = service.get("/gallery?favorite=1")
        assert status == 200
        names = [item["name"] for item in favorites["items"]]
        assert names == ["at2i-batch-01.png", "at2i-batch-00.png"]
        assert all(item["favorite"] is True for item in favorites["items"])
        limited, _ = service.get("/gallery?limit=5")
        assert len(limited["items"]) == 5
        fallback_low, _ = service.get("/gallery?limit=0")
        assert len(fallback_low["items"]) == 24
        fallback_high, _ = service.get("/gallery?limit=999")
        assert len(fallback_high["items"]) == 24
        fallback_text, _ = service.get("/gallery?limit=abc")
        assert len(fallback_text["items"]) == 24
        favorite_zero, _ = service.get("/gallery?favorite=0")
        assert len(favorite_zero["items"]) == 24
    finally:
        service.close()


def test_gallery_sorts_by_created_then_name_descending(tmp_path):
    gallery = tmp_path / "gallery"
    gallery.mkdir(parents=True, exist_ok=True)
    for name, created in (("at2i-a.png", 1000), ("at2i-b.png", 2000), ("at2i-c.png", 2000)):
        (gallery / name).write_bytes(b"\x89PNG\r\n\x1a\n" + name.encode("ascii"))
        sidecar = {
            "name": name,
            "prompt": name,
            "seed": 1,
            "created": created,
            "favorite": False,
        }
        (gallery / (name + ".json")).write_text(json.dumps(sidecar), encoding="utf-8")
    service = DeviceService(tmp_path)
    try:
        data, status = service.get("/gallery")
        assert status == 200
        names = [item["name"] for item in data["items"]]
        assert names == ["at2i-c.png", "at2i-b.png", "at2i-a.png"]
    finally:
        service.close()


def test_save_by_gallery_name_exports_once_without_adding_to_the_gallery(tmp_path, monkeypatch):
    service = DeviceService(tmp_path)
    seen = []
    fake_generator(service.module, seen)
    scans = []
    monkeypatch.setattr(service.module, "scan_media", lambda path: scans.append(path))
    try:
        answer, _ = service.post("/v1/images/generations", {"prompt": "save me", "seed": 5})
        name = answer["name"]
        before = sorted(path.name for path in (tmp_path / "gallery").glob("*.png"))
        assert before == [name]
        first, status = service.post("/save", {"name": name})
        assert status == 200
        assert first["ok"] is True
        assert first["already_existed"] is False
        assert first["path"].endswith(".png")
        expected_name = "at2i-" + hashlib.sha256(PNG).hexdigest()[:16] + ".png"
        assert first["display_name"] == expected_name
        assert first["bytes"] == len(PNG)
        assert first["folder"] == str(tmp_path / "shared")
        assert first["uri"].startswith("file://")
        shared = list((tmp_path / "shared").glob("at2i-*.png"))
        assert len(shared) == 1 and shared[0].name == expected_name
        assert sorted(path.name for path in (tmp_path / "gallery").glob("*.png")) == before
        assert len(scans) == 1
        second, status = service.post("/save", {"name": name})
        assert status == 200
        assert second["already_existed"] is True
        assert second["display_name"] == first["display_name"]
        assert second["path"] == first["path"]
        assert len(list((tmp_path / "shared").glob("at2i-*.png"))) == 1
        assert len(scans) == 1
        encoded = base64.b64encode(PNG).decode("ascii")
        third, status = service.post("/save", {"b64": encoded})
        assert status == 200
        assert third["already_existed"] is True
        assert len(list((tmp_path / "shared").glob("at2i-*.png"))) == 1
        assert len(scans) == 1
        assert sorted(path.name for path in (tmp_path / "gallery").glob("*.png")) == before
    finally:
        service.close()


def test_save_from_b64_writes_only_the_shared_album_and_refuses_bad_input(tmp_path, monkeypatch):
    service = DeviceService(tmp_path)
    scans = []
    monkeypatch.setattr(service.module, "scan_media", lambda path: scans.append(path))
    raw = base64.b64encode(b"\x89PNG\r\n\x1a\nb64only").decode("ascii")
    try:
        answer, status = service.post("/save", {"b64": raw, "prompt": "ignored"})
        assert status == 200
        assert answer["ok"] is True
        assert answer["already_existed"] is False
        assert answer["path"].endswith(".png")
        assert len(list((tmp_path / "shared").glob("at2i-*.png"))) == 1
        assert list((tmp_path / "gallery").glob("*.png")) == []
        assert len(scans) == 1
        for bad in (
            {"b64": ""},
            {"b64": "not base64!!!"},
            {"name": "../escape.png", "b64": raw},
            {"name": 123, "b64": raw},
            {"name": "a/b.png", "b64": raw},
            {},
        ):
            text = service.post_error("/save", bad)
            assert "400" in text
        assert len(list((tmp_path / "shared").glob("at2i-*.png"))) == 1
    finally:
        service.close()


def test_legacy_png_without_a_sidecar_gets_contract_defaults(tmp_path):
    gallery = tmp_path / "gallery"
    gallery.mkdir(parents=True, exist_ok=True)
    legacy = gallery / "at2i-legacy.png"
    legacy.write_bytes(b"\x89PNG\r\n\x1a\nlegacy")
    (gallery / "at2i-legacy.txt").write_text("legacy fox", encoding="utf-8")
    mtime = int(legacy.stat().st_mtime * 1000)
    broken = gallery / "at2i-broken.png"
    broken.write_bytes(b"\x89PNG\r\n\x1a\nbroken")
    (gallery / "at2i-broken.png.json").write_text("{broken", encoding="utf-8")
    service = DeviceService(tmp_path)
    try:
        data, status = service.get("/gallery")
        assert status == 200
        by_name = {item["name"]: item for item in data["items"]}
        assert set(by_name) == {"at2i-legacy.png", "at2i-broken.png"}
        item = by_name["at2i-legacy.png"]
        for field in BASE_FIELDS:
            assert field in item, field
        assert item["url"] == "/gallery/at2i-legacy.png"
        assert item["bytes"] == len(b"\x89PNG\r\n\x1a\nlegacy")
        assert item["prompt"] == "legacy fox"
        assert item["seed"] is None
        assert item["steps"] == 0
        assert item["accel"] == ""
        assert item["width"] == 0
        assert item["height"] == 0
        assert item["tier"] == ""
        assert item["tier_label"] == ""
        assert item["aspect"] == "1:1"
        assert item["lora"] == ""
        assert item["favorite"] is False
        assert abs(item["created"] - mtime) <= 2000
        assert item["cfg"] == 1.0
        assert item["use_loras"] is True
        assert item["base_steps"] == 0
        assert item["tail_steps"] == 0
        assert item["base_cfg"] == 0
        assert item["tail_cfg"] == 1.0
        broken_item = by_name["at2i-broken.png"]
        assert broken_item["prompt"] == ""
        assert broken_item["seed"] is None
        assert broken_item["favorite"] is False
        assert broken_item["steps"] == 0
        assert broken_item["cfg"] == 1.0
        assert broken_item["tail_cfg"] == 1.0
    finally:
        service.close()


def test_save_refuses_when_no_shared_album_folder_exists(tmp_path):
    service = DeviceService(tmp_path)
    service.module.SHARED_DIRS = []
    try:
        raw = base64.b64encode(b"\x89PNG\r\n\x1a\nnosave").decode("ascii")
        text = service.post_error("/save", {"b64": raw})
        assert "503" in text
        assert "shared" in text
        assert list((tmp_path / "gallery").glob("*.png")) == []
        assert list((tmp_path / "shared").glob("*")) == []
        existing = tmp_path / "gallery" / "at2i-existing.png"
        existing.write_bytes(PNG)
        text = service.post_error("/save", {"name": "at2i-existing.png"})
        assert "503" in text
        assert sorted(path.name for path in (tmp_path / "gallery").glob("*.png")) == ["at2i-existing.png"]
        assert list((tmp_path / "shared").glob("*")) == []
    finally:
        service.close()


def test_invalid_tier_aspect_and_dimensions_are_refused_by_the_device_service(tmp_path):
    service = DeviceService(tmp_path)
    seen = []
    fake_generator(service.module, seen)
    try:
        for bad in (
            {"tier": "9k"},
            {"tier": "quantum"},
            {"tier": 1024},
            {"aspect": "5:4"},
            {"aspect": "21:9"},
            {"aspect": ""},
            {"width": "512"},
            {"height": -1},
            {"width": 0},
            {"width": 3000},
            {"height": 255},
        ):
            payload = {"prompt": "bad selection"}
            payload.update(bad)
            text = service.post_error("/v1/images/generations", payload)
            assert "400" in text, bad
        assert seen == []
        assert list((tmp_path / "gallery").glob("*.png")) == []
        answer, status = service.post(
            "/v1/images/generations",
            {"prompt": "alias tier", "tier": "hd", "aspect": "2:3", "width": 704, "height": 1024},
        )
        assert status == 200
        assert answer["tier"] == "hd"
        assert answer["tier_label"] == "1K"
        assert answer["aspect"] == "2:3"
        assert seen[-1]["width"] == 704
        assert seen[-1]["height"] == 1024
    finally:
        service.close()


def test_mixed_aspect_gallery_keeps_complete_metadata_sorting_favorites_and_limit(tmp_path):
    service = DeviceService(tmp_path)
    seen = []
    fake_generator(service.module, seen)
    try:
        requests = [
            {
                "prompt": "ratio-square",
                "seed": 1,
                "steps": 4,
                "accel": "turbo",
                "width": 512,
                "height": 512,
                "tier": "512",
                "aspect": "1:1",
                "cfg": 1.0,
                "use_loras": False,
                "base_steps": 0,
                "tail_steps": 0,
                "base_cfg": 0,
                "tail_cfg": 1.0,
                "lora": "style_a",
            },
            {
                "prompt": "ratio-tall",
                "seed": 2,
                "steps": 8,
                "accel": "guided",
                "width": 1328,
                "height": 2048,
                "tier": "2k",
                "aspect": "9:16",
                "cfg": 2.5,
                "use_loras": True,
                "base_steps": 2,
                "tail_steps": 6,
                "base_cfg": 2.5,
                "tail_cfg": 1.0,
                "lora": "style_b",
            },
            {
                "prompt": "ratio-wide",
                "seed": 3,
                "steps": 12,
                "accel": "full",
                "width": 1920,
                "height": 1088,
                "tier": "fhd",
                "aspect": "16:9",
                "cfg": 3.0,
                "use_loras": True,
                "base_steps": 0,
                "tail_steps": 0,
                "base_cfg": 0,
                "tail_cfg": 1.0,
                "lora": "",
            },
            {
                "prompt": "ratio-four",
                "seed": 4,
                "steps": 16,
                "accel": "full",
                "width": 1184,
                "height": 880,
                "tier": "1024",
                "aspect": "4:3",
                "cfg": 3.0,
                "use_loras": True,
                "base_steps": 0,
                "tail_steps": 0,
                "base_cfg": 0,
                "tail_cfg": 1.0,
                "lora": "",
            },
        ]
        answers = []
        for payload in requests:
            answer, status = service.post("/v1/images/generations", payload)
            assert status == 200
            answers.append(answer)
        labels = {
            "512": "512 快速",
        "2k": "2K",
        "fhd": "FHD",
        "1024": "1K",
        }
        for payload, answer in zip(requests, answers):
            assert answer["width"] == payload["width"]
            assert answer["height"] == payload["height"]
            assert answer["tier"] == payload["tier"]
            assert answer["tier_label"] == labels[payload["tier"]]
            assert answer["aspect"] == payload["aspect"]
            assert answer["lora"] == payload["lora"]
        created_by_prompt = {
            "ratio-square": 1000,
            "ratio-tall": 2000,
            "ratio-wide": 3000,
            "ratio-four": 4000,
        }
        gallery = tmp_path / "gallery"
        for sidecar_path in gallery.glob("*.png.json"):
            stored = json.loads(sidecar_path.read_text(encoding="utf-8"))
            stored["created"] = created_by_prompt[stored["prompt"]]
            sidecar_path.write_text(json.dumps(stored), encoding="utf-8")
        data, status = service.get("/gallery")
        assert status == 200
        names = [item["name"] for item in data["items"]]
        assert [item["prompt"] for item in data["items"]] == [
            "ratio-four",
            "ratio-wide",
            "ratio-tall",
            "ratio-square",
        ]
        by_name = {item["name"]: item for item in data["items"]}
        for payload, answer in zip(requests, answers):
            item = by_name[answer["name"]]
            for field in BASE_FIELDS:
                assert field in item, field
            assert item["prompt"] == payload["prompt"]
            assert item["seed"] == payload["seed"]
            assert item["steps"] == payload["steps"]
            assert item["accel"] == payload["accel"]
            assert item["width"] == payload["width"]
            assert item["height"] == payload["height"]
            assert item["tier"] == payload["tier"]
            assert item["tier_label"] == labels[payload["tier"]]
            assert item["aspect"] == payload["aspect"]
            assert item["cfg"] == payload["cfg"]
            assert item["use_loras"] is payload["use_loras"]
            assert item["base_steps"] == payload["base_steps"]
            assert item["tail_steps"] == payload["tail_steps"]
            assert item["base_cfg"] == payload["base_cfg"]
            assert item["tail_cfg"] == payload["tail_cfg"]
            assert item["lora"] == payload["lora"]
            assert item["favorite"] is False
            assert item["created"] == created_by_prompt[payload["prompt"]]
        for prompt in ("ratio-square", "ratio-four"):
            name = next(answer["name"] for answer in answers if answer["prompt"] == prompt)
            toggled, status = service.post("/gallery/favorite", {"name": name, "favorite": True})
            assert status == 200 and toggled["item"]["favorite"] is True
        favorites, status = service.get("/gallery?favorite=1")
        assert status == 200
        assert [item["prompt"] for item in favorites["items"]] == ["ratio-four", "ratio-square"]
        assert all(item["favorite"] is True for item in favorites["items"])
        assert all("aspect" in item and "tier_label" in item for item in favorites["items"])
        limited, status = service.get("/gallery?limit=2")
        assert status == 200
        assert [item["name"] for item in limited["items"]] == names[:2]
        assert len(limited["items"]) == 2
        assert seen[1]["width"] == 1328 and seen[1]["height"] == 2048
    finally:
        service.close()


def test_non_square_3_4_and_9_16_metadata_match_response_sidecar_and_gallery(tmp_path):
    service = DeviceService(tmp_path)
    seen = []
    fake_generator(service.module, seen)
    try:
        cases = [
            {"prompt": "portrait 3:4", "width": 1536, "height": 2048, "tier": "2k", "aspect": "3:4", "seed": 21},
            {"prompt": "portrait 9:16", "width": 1328, "height": 2048, "tier": "2k", "aspect": "9:16", "seed": 22},
        ]
        for payload in cases:
            request = {"steps": 4, "accel": "turbo", "cfg": 1.0, "use_loras": True}
            request.update(payload)
            answer, status = service.post("/v1/images/generations", request)
            assert status == 200
            assert answer["aspect"] == payload["aspect"]
            assert answer["width"] == payload["width"]
            assert answer["height"] == payload["height"]
            assert answer["tier"] == payload["tier"]
            assert answer["tier_label"] == "2K"
            sidecar_path = tmp_path / "gallery" / (answer["name"] + ".json")
            stored = json.loads(sidecar_path.read_text(encoding="utf-8"))
            for container in (stored,):
                assert container["aspect"] == payload["aspect"]
                assert container["width"] == payload["width"]
                assert container["height"] == payload["height"]
                assert container["tier"] == payload["tier"]
                assert container["tier_label"] == "2K"
        gallery, status = service.get("/gallery")
        assert status == 200
        by_prompt = {item["prompt"]: item for item in gallery["items"]}
        for payload in cases:
            item = by_prompt[payload["prompt"]]
            assert item["aspect"] == payload["aspect"]
            assert item["width"] == payload["width"]
            assert item["height"] == payload["height"]
            assert item["tier"] == payload["tier"]
            assert item["tier_label"] == "2K"
            assert item["favorite"] is False
        assert seen[0]["width"] == 1536 and seen[0]["height"] == 2048
        assert seen[1]["width"] == 1328 and seen[1]["height"] == 2048
    finally:
        service.close()
