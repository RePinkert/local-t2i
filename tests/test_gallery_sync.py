import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "host"))

from at2i import gallery_sync


class Gallery(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if self.path == "/gallery":
            body = json.dumps({"items": [{"name": "at2i-20260101-000000.png"}]}).encode("utf-8")
        else:
            body = b"\x89PNG\r\n\x1a\nnode"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_the_gallery_sync_pulls_the_node_apk_pictures(tmp_path, monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Gallery)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    port = server.server_address[1]
    calls = []

    class Result:
        returncode = 0
        stdout = b""

    def fake_run(args, timeout=None):
        calls.append(list(args))
        return Result()

    monkeypatch.setattr(gallery_sync, "NODE", "http://127.0.0.1:%d" % port)
    monkeypatch.setattr(gallery_sync.adb, "run", fake_run)
    monkeypatch.setattr(gallery_sync, "shell", lambda command, timeout=120: "")
    try:
        assert gallery_sync.main(["--scratch", str(tmp_path / "scratch")]) == 0
    finally:
        server.shutdown()
    pushes = [call for call in calls if call and call[0] == "push"]
    assert len(pushes) == 1
    assert pushes[0][1].endswith("at2i-20260101-000000.png")
    assert (tmp_path / "scratch" / "at2i-20260101-000000.png").is_file()
