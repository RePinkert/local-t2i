import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = "com.at2i.node"
LOCAL_FORWARD_PORT = 18082
REMOTE_PORT = 8082


def find_adb():
    candidates = [
        os.environ.get("AT2I_ADB", ""),
        str(ROOT / "tools" / "platform-tools" / "adb.exe"),
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return c
    return "adb"


def run_adb(adb, args, timeout=30):
    env = dict(os.environ)
    tmp = ROOT / "artifacts" / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    env["TEMP"] = str(tmp)
    env["TMP"] = str(tmp)
    return subprocess.run(
        [adb, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=timeout,
    )


def detect_usb_serial(adb):
    proc = run_adb(adb, ["devices"])
    for line in proc.stdout.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "device":
            return parts[0]
    return ""


def connect_usb(adb, serial):
    run_adb(adb, ["-s", serial, "shell", "am", "start", "-n", f"{PKG}/.MainActivity"])
    session = None
    for _ in range(15):
        out = run_adb(adb, ["-s", serial, "shell", "run-as", PKG, "cat", "files/at2i/dev_session.json"])
        if out.returncode == 0 and out.stdout.strip().startswith("{"):
            try:
                session = json.loads(out.stdout.strip())
                break
            except json.JSONDecodeError:
                pass
        time.sleep(0.5)
    if not session:
        raise RuntimeError(
            "USB device connected, but could not read files/at2i/dev_session.json via run-as. "
            "Ensure a -Debug build of com.at2i.node is installed and running, or switch to --lan."
        )
    rport = int(session.get("port", REMOTE_PORT))
    fwd = run_adb(adb, ["-s", serial, "forward", f"tcp:{LOCAL_FORWARD_PORT}", f"tcp:{rport}"])
    if fwd.returncode != 0:
        raise RuntimeError(f"adb forward failed: {fwd.stderr.strip()}")
    return f"http://127.0.0.1:{LOCAL_FORWARD_PORT}", session.get("token", ""), session


def resolve_connection(args):
    if args.lan:
        base = args.lan if "://" in args.lan else f"http://{args.lan}"
        token = args.token or ""
        if not token and args.token_file and Path(args.token_file).is_file():
            raw = Path(args.token_file).read_text(encoding="utf-8").strip()
            if raw.startswith("{"):
                token = json.loads(raw).get("token", "")
            else:
                token = raw
        return base.rstrip("/"), token, "", {}
    adb = find_adb()
    serial = args.serial or detect_usb_serial(adb)
    if not serial:
        print(
            "ERROR: No authorized USB Android device found.\n"
            "Please reconnect USB debugging OR enable Wireless Dev Mode in app Advanced Settings "
            "and re-run with: --lan <phone_ip>:8082 --token <token>",
            file=sys.stderr,
        )
        sys.exit(2)
    base, token, session = connect_usb(adb, serial)
    return base, token, serial, session


def http_req(base, path, token="", method="GET", payload=None, timeout=600):
    url = base + path
    headers = {}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if token:
        headers["X-AT2I-Token"] = token
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read(), resp.status
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", "replace")
        raise RuntimeError(f"{method} {path} -> HTTP {err.code}: {body}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--serial", default="")
    parser.add_argument("--lan", default="")
    parser.add_argument("--token", default="")
    parser.add_argument("--token-file", default=str(ROOT / ".secrets" / "device_dev.json"))
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status")
    sub.add_parser("models")
    sub.add_parser("logs")
    sub.add_parser("runs")
    sub.add_parser("gallery")

    p_trace = sub.add_parser("trace")
    p_trace.add_argument("job_id")

    p_act = sub.add_parser("action")
    p_act.add_argument("name")
    p_act.add_argument("--quant", default="")
    p_act.add_argument("--checkpoint", default="")

    p_run = sub.add_parser("run")
    p_run.add_argument("--prompt", default="an orange tabby cat sitting on a sunlit windowsill, cinematic")
    p_run.add_argument("--negative", default="")
    p_run.add_argument("--engine", default="")
    p_run.add_argument("--quant", default="")
    p_run.add_argument("--tier", default="512")
    p_run.add_argument("--aspect", default="1:1")
    p_run.add_argument("--steps", type=int, default=12)
    p_run.add_argument("--accel", default="guided")
    p_run.add_argument("--cfg", type=float, default=3.0)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--resident", choices=["true", "false"], default="true")
    p_run.add_argument("--no-save-gallery", action="store_true")
    p_run.add_argument("--no-lora", action="store_true")
    p_run.add_argument("--async-poll", action="store_true")
    p_run.add_argument("--timeout", type=int, default=3600)
    p_run.add_argument("--out", default="")

    args = parser.parse_args()
    base, token, serial, session = resolve_connection(args)

    if args.cmd == "status":
        h = json.loads(http_req(base, "/health", token)[0].decode("utf-8"))
        t = json.loads(http_req(base, "/telemetry", token)[0].decode("utf-8"))
        print(json.dumps({"health": h, "telemetry": t, "session": session}, indent=2, ensure_ascii=False))
        return

    if args.cmd == "models":
        m = json.loads(http_req(base, "/models", token)[0].decode("utf-8"))
        print(json.dumps(m, indent=2, ensure_ascii=False))
        return

    if args.cmd == "logs":
        lg = json.loads(http_req(base, "/dev/logs", token)[0].decode("utf-8"))
        print(json.dumps(lg, indent=2, ensure_ascii=False))
        return

    if args.cmd == "runs":
        rs = json.loads(http_req(base, "/dev/runs", token)[0].decode("utf-8"))
        print(json.dumps(rs, indent=2, ensure_ascii=False))
        return

    if args.cmd == "gallery":
        gl = json.loads(http_req(base, "/gallery", token)[0].decode("utf-8"))
        print(json.dumps(gl, indent=2, ensure_ascii=False))
        return

    if args.cmd == "trace":
        tr = json.loads(http_req(base, f"/dev/runs/{args.job_id}", token)[0].decode("utf-8"))
        print(json.dumps(tr, indent=2, ensure_ascii=False))
        return

    if args.cmd == "action":
        body = {"action": args.name}
        if args.quant:
            body["quant"] = args.quant
        if args.checkpoint:
            body["checkpoint"] = args.checkpoint
        res = json.loads(http_req(base, "/dev/runtime/action", token, "POST", body)[0].decode("utf-8"))
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    if args.cmd == "run":
        payload = {
            "prompt": args.prompt,
            "negative_prompt": args.negative,
            "tier": args.tier,
            "aspect": args.aspect,
            "steps": args.steps,
            "accel": args.accel,
            "cfg": args.cfg,
            "seed": args.seed,
            "keep_dit_resident": args.resident == "true",
            "save_gallery": (not args.no_save_gallery) or args.async_poll,
            "use_loras": not args.no_lora,
            "trace": True,
            "async": bool(args.async_poll),
            "include_b64": not args.async_poll,
        }
        if args.engine:
            payload["engine"] = args.engine
        if args.quant:
            payload["quant"] = args.quant
        raw, _ = http_req(base, "/v1/images/generations", token, "POST", payload, timeout=args.timeout)
        resp = json.loads(raw.decode("utf-8"))
        run_id = resp.get("job_id") or f"run-{int(time.time())}"
        out_dir = Path(args.out) if args.out else (ROOT / "artifacts" / "experiments" / run_id)
        out_dir.mkdir(parents=True, exist_ok=True)
        if args.async_poll:
            t_dead = time.time() + args.timeout
            while time.time() < t_dead:
                time.sleep(5)
                h = json.loads(http_req(base, "/health", token, timeout=30)[0].decode("utf-8"))
                if not h.get("running", False):
                    break
            try:
                gl = json.loads(http_req(base, "/gallery", token, timeout=30)[0].decode("utf-8"))
                gitems = gl.get("items") or gl.get("images") or []
                if gitems:
                    fn = gitems[0].get("name") if isinstance(gitems[0], dict) else str(gitems[0])
                    if fn:
                        img_raw, _ = http_req(base, f"/gallery/{fn}", token, timeout=60)
                        (out_dir / "output.png").write_bytes(img_raw)
                        resp["filename"] = fn
            except Exception as exc:
                print(f"WARN: could not fetch gallery image: {exc}", file=sys.stderr)
        else:
            items = resp.get("data") or []
            if items and items[0].get("b64_json"):
                import base64
                (out_dir / "output.png").write_bytes(base64.b64decode(items[0]["b64_json"]))
        if resp.get("job_id"):
            try:
                tr_raw, _ = http_req(base, f"/dev/runs/{resp['job_id']}", token)
                (out_dir / "trace.json").write_bytes(tr_raw)
            except Exception as exc:
                print(f"WARN: could not fetch trace: {exc}", file=sys.stderr)
        if serial and session.get("pid"):
            adb = find_adb()
            lc = run_adb(adb, ["-s", serial, "logcat", "-d", f"--pid={session['pid']}"], timeout=30)
            (out_dir / "logcat.txt").write_text(lc.stdout, encoding="utf-8", errors="replace")
        resp_clean = {k: v for k, v in resp.items() if k != "data"}
        (out_dir / "response.json").write_text(json.dumps(resp_clean, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"out_dir": str(out_dir), "result": resp_clean}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
