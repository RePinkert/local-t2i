import argparse
import json
import math
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "executorch"))
import moss_full_models as mf
from run_vk_probe import detect_icd_env
from safetensors_to_ptd import _inverse_convrot


class VkServeClient:
    def __init__(self, binary, icd="lavapipe"):
        env = detect_icd_env(icd)
        lib_dir = ROOT / "artifacts" / "et-vk-install-v1.7.0" / "lib"
        if lib_dir.is_dir():
            cur = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{lib_dir}:{cur}" if cur else str(lib_dir)
        self.proc = subprocess.Popen(
            [str(binary)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            encoding="utf-8",
            env=env,
            bufsize=1,
        )

    def _call(self, payload):
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("vk_e2e_serve exited unexpectedly")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"vk_e2e_serve error: {resp.get('error')}")
        return resp

    def load(self, handle, pte_path):
        return self._call({"op": "load", "handle": handle, "pte": str(pte_path)})

    def unload(self, handle):
        return self._call({"op": "unload", "handle": handle})

    def forward(self, handle, inputs, outputs):
        return self._call({"op": "forward", "handle": handle, "inputs": inputs, "outputs": [str(p) for p in outputs]})

    def close(self):
        if self.proc.poll() is None:
            try:
                res = self._call({"op": "quit"})
            except Exception:
                res = {}
            self.proc.wait(timeout=10)
            return res
        return {}


def _lookup_embed_bin(embed_path, token_ids, padded_seq_len):
    with open(embed_path, "rb") as fh:
        magic, vocab_size, dim, gs = struct.unpack("<IIII", fh.read(16))
        if magic != 0x454D4231:
            raise ValueError(f"Bad embed magic: {hex(magic)}")
        sc_off = 16
        w_off = sc_off + vocab_size * 4
        out = np.zeros((1, padded_seq_len, dim), dtype=np.float32)
        count = min(len(token_ids), padded_seq_len)
        for i in range(count):
            tid = int(token_ids[i])
            fh.seek(sc_off + tid * 4)
            scale = struct.unpack("<f", fh.read(4))[0]
            fh.seek(w_off + tid * dim)
            raw = np.frombuffer(fh.read(dim), dtype=np.int8).astype(np.float32) * scale
            if gs >= 4:
                t_row = torch.from_numpy(raw).reshape(1, dim)
                raw = _inverse_convrot(t_row, gs).numpy().reshape(dim)
            out[0, i] = raw
    return out


def _save_f32(path, arr):
    arr.astype("<f4", copy=False).tofile(path)


def _save_bool(path, arr):
    arr.astype("u1", copy=False).tofile(path)


def _load_f32(path, shape):
    return np.fromfile(path, dtype="<f4").reshape(shape)


def _pixel_stats(arr):
    f = arr.astype(np.float32)
    return {
        "shape": list(arr.shape),
        "min": int(arr.min()),
        "max": int(arr.max()),
        "mean": round(float(f.mean()), 2),
        "std": round(float(f.std()), 2),
    }


def _diff_stats(ref_np, got_np):
    d = ref_np.astype(np.float32) - got_np.astype(np.float32)
    mae = float(np.abs(d).mean())
    mse = float((d * d).mean())
    psnr = 999.0 if mse == 0.0 else 10.0 * math.log10((255.0 * 255.0) / mse)
    return {"mae_255": round(mae, 3), "psnr_db": round(psnr, 2)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pack-dir", required=True)
    p.add_argument("--server", default=str(ROOT / "artifacts" / "et-vk-runtime-v1.7.0" / "bin" / "vk_e2e_serve"))
    p.add_argument("--icd", default="lavapipe")
    p.add_argument("--prompt", required=True)
    p.add_argument("--neg-prompt", default="")
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--cfg", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", required=True)
    p.add_argument("--ref-png", default="")
    p.add_argument("--pos-pt", default="")
    p.add_argument("--neg-pt", default="")
    p.add_argument("--init-latent", default="")
    p.add_argument("--start-step", type=int, default=0)
    p.add_argument("--end-step", type=int, default=0)
    p.add_argument("--skip-vae", action="store_true")
    p.add_argument("--work-dir", default=str(ROOT / "artifacts" / "e2e_vk_tmp"))
    args = p.parse_args()

    pack_dir = Path(args.pack_dir)
    man = json.loads((pack_dir / "vk_manifest.json").read_text(encoding="utf-8"))
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    width = int(man["width"])
    height = int(man["height"])
    text_len = int(man["text_len"])
    dim = int(man["dim"])
    head_dim = int(man["head_dim"])
    te_hidden = int(man["te_hidden"])
    lat_ch = int(man["latent_channels"])
    steps = args.steps if args.steps > 0 else int(man["default_steps"])
    cfg = args.cfg if args.cfg > 0.0 else float(man["default_cfg"])
    do_cfg = abs(cfg - 1.0) > 1e-4
    h_lat = height // 16
    w_lat = width // 16
    hw = h_lat * w_lat
    total_seq = hw + text_len

    srv = VkServeClient(args.server, icd=args.icd)
    t0 = time.time()
    peak_hwm = 0

    try:
        if args.pos_pt:
            pd = torch.load(args.pos_pt, map_location="cpu", weights_only=True)
            pos_raw = pd["embeds"].float().numpy()
            pos_valid = min(pos_raw.shape[1], text_len)
            pos_emb = np.zeros((1, text_len, te_hidden), dtype=np.float32)
            pos_emb[:, :pos_valid] = pos_raw[:, :pos_valid]
            if do_cfg:
                nd = torch.load(args.neg_pt, map_location="cpu", weights_only=True)
                neg_raw = nd["embeds"].float().numpy()
                neg_valid = min(neg_raw.shape[1], text_len)
                neg_emb = np.zeros((1, text_len, te_hidden), dtype=np.float32)
                neg_emb[:, :neg_valid] = neg_raw[:, :neg_valid]
            else:
                neg_emb, neg_valid = None, 0
            te_ms = 0.0
        else:
            te0 = time.time()
            tok = Tokenizer.from_file(str(pack_dir / man["tokenizer"]["file"])).compile()
            pos_ids = tok.encode(mf.format_moss_prompt(args.prompt)).ids
            pos_valid = min(len(pos_ids), text_len)
            pos_emb = _lookup_embed_bin(pack_dir / man["te_embed"]["file"], pos_ids, text_len)
            if do_cfg:
                neg_ids = tok.encode(mf.format_moss_prompt(args.neg_prompt)).ids
                neg_valid = min(len(neg_ids), text_len)
                neg_emb = _lookup_embed_bin(pack_dir / man["te_embed"]["file"], neg_ids, text_len)
            else:
                neg_emb, neg_valid = None, 0
            for ci, entry in enumerate(man["te_chunks"]):
                r = srv.load(entry["name"], pack_dir / entry["file"])
                peak_hwm = max(peak_hwm, r.get("vm_hwm_kb", 0))
                f_in = work / "te_in.bin"
                f_out = work / "te_out.bin"
                _save_f32(f_in, pos_emb)
                r = srv.forward(entry["name"], [{"file": str(f_in), "dtype": "float32", "shape": [1, text_len, te_hidden]}], [f_out])
                peak_hwm = max(peak_hwm, r.get("vm_hwm_kb", 0))
                pos_emb = _load_f32(f_out, (1, text_len, te_hidden))
                if do_cfg:
                    _save_f32(f_in, neg_emb)
                    r = srv.forward(entry["name"], [{"file": str(f_in), "dtype": "float32", "shape": [1, text_len, te_hidden]}], [f_out])
                    peak_hwm = max(peak_hwm, r.get("vm_hwm_kb", 0))
                    neg_emb = _load_f32(f_out, (1, text_len, te_hidden))
                srv.unload(entry["name"])
                print(f"[vk-e2e] TE chunk {ci+1}/{len(man['te_chunks'])} done hwm={peak_hwm}kB", flush=True)
            te_ms = round((time.time() - te0) * 1000.0, 1)

        dit0 = time.time()
        if args.init_latent:
            ld = torch.load(args.init_latent, map_location="cpu", weights_only=True)
            latents = ld["latents"].float().numpy()
        else:
            g = torch.Generator().manual_seed(args.seed)
            latents = torch.randn(1, lat_ch, h_lat, w_lat, generator=g, dtype=torch.float32).numpy()
        sigmas, timesteps = mf.moss_schedule(steps, shift=float(man["shift"]))
        start_step = max(0, args.start_step)
        end_step = len(timesteps) if args.end_step <= 0 else min(args.end_step, len(timesteps))
        rope = mf.moss_build_rope(h_lat, w_lat, text_len, head_dim=head_dim).numpy()
        rope_txt = rope[:, hw:].copy()
        pos_mask = np.zeros((1, 1, 1, total_seq), dtype=np.uint8)
        pos_mask[:, :, :, : hw + pos_valid] = 1
        pos_txt_mask = np.zeros((1, 1, 1, text_len), dtype=np.uint8)
        pos_txt_mask[:, :, :, :pos_valid] = 1
        neg_mask = np.zeros((1, 1, 1, total_seq), dtype=np.uint8)
        neg_txt_mask = np.zeros((1, 1, 1, text_len), dtype=np.uint8)
        if do_cfg:
            neg_mask[:, :, :, : hw + neg_valid] = 1
            neg_txt_mask[:, :, :, :neg_valid] = 1

        f_rope = work / "rope.bin"
        f_rope_txt = work / "rope_txt.bin"
        f_lat = work / "lat.bin"
        f_ts = work / "ts.bin"
        f_te = work / "te.bin"
        f_mask = work / "mask.bin"
        f_mask_txt = work / "mask_txt.bin"
        f_x = work / "x.bin"
        f_x2 = work / "x2.bin"
        f_mod = work / "mod.bin"
        f_hmod = work / "hmod.bin"
        f_vtok = work / "vtok.bin"
        f_pred = work / "pred.bin"

        _save_f32(f_rope, rope)
        _save_f32(f_rope_txt, rope_txt)

        r = srv.load(man["dit_stem"]["name"], pack_dir / man["dit_stem"]["file"])
        peak_hwm = max(peak_hwm, r.get("vm_hwm_kb", 0))
        for entry in man["dit_chunks"]:
            r = srv.load(entry["name"], pack_dir / entry["file"])
            peak_hwm = max(peak_hwm, r.get("vm_hwm_kb", 0))
        r = srv.load(man["dit_head"]["name"], pack_dir / man["dit_head"]["file"])
        peak_hwm = max(peak_hwm, r.get("vm_hwm_kb", 0))
        print(f"[vk-e2e] DiT resident loaded hwm={peak_hwm}kB steps={start_step}..{end_step}/{len(timesteps)}", flush=True)

        def run_pass(t_val, t_emb, mask_arr, txt_mask_arr, is_uncond):
            _save_f32(f_lat, latents)
            _save_f32(f_ts, np.array([t_val], dtype=np.float32))
            _save_f32(f_te, t_emb)
            _save_bool(f_mask, mask_arr)
            _save_bool(f_mask_txt, txt_mask_arr)
            rr = srv.forward(
                man["dit_stem"]["name"],
                [
                    {"file": str(f_lat), "dtype": "float32", "shape": [1, lat_ch, h_lat, w_lat]},
                    {"file": str(f_ts), "dtype": "float32", "shape": [1]},
                    {"file": str(f_te), "dtype": "float32", "shape": [1, text_len, te_hidden]},
                    {"file": str(f_rope_txt), "dtype": "float32", "shape": [1, text_len, head_dim]},
                    {"file": str(f_mask_txt), "dtype": "bool", "shape": [1, 1, 1, text_len]},
                ],
                [f_x, f_mod, f_hmod],
            )
            nonlocal peak_hwm
            peak_hwm = max(peak_hwm, rr.get("vm_hwm_kb", 0))
            cur_x, nxt_x = f_x, f_x2
            for entry in man["dit_chunks"]:
                if is_uncond and entry.get("skip_on_uncond"):
                    continue
                rr = srv.forward(
                    entry["name"],
                    [
                        {"file": str(cur_x), "dtype": "float32", "shape": [1, total_seq, dim]},
                        {"file": str(f_rope), "dtype": "float32", "shape": [1, total_seq, head_dim]},
                        {"file": str(f_mod), "dtype": "float32", "shape": [1, 6, dim]},
                        {"file": str(f_mask), "dtype": "bool", "shape": [1, 1, 1, total_seq]},
                    ],
                    [nxt_x],
                )
                peak_hwm = max(peak_hwm, rr.get("vm_hwm_kb", 0))
                cur_x, nxt_x = nxt_x, cur_x
            x_arr = _load_f32(cur_x, (1, total_seq, dim))
            _save_f32(f_vtok, x_arr[:, :hw].copy())
            rr = srv.forward(
                man["dit_head"]["name"],
                [
                    {"file": str(f_vtok), "dtype": "float32", "shape": [1, hw, dim]},
                    {"file": str(f_hmod), "dtype": "float32", "shape": [1, 2, dim]},
                ],
                [f_pred],
            )
            peak_hwm = max(peak_hwm, rr.get("vm_hwm_kb", 0))
            ptok = _load_f32(f_pred, (1, hw, lat_ch))
            return np.transpose(ptok, (0, 2, 1)).reshape(1, lat_ch, h_lat, w_lat)

        for si in range(start_step, end_step):
            st0 = time.time()
            t_val = float(timesteps[si].item())
            pc = run_pass(t_val, pos_emb, pos_mask, pos_txt_mask, False)
            if do_cfg:
                pu = run_pass(t_val, neg_emb, neg_mask, neg_txt_mask, True)
                pred = pu + cfg * (pc - pu)
            else:
                pred = pc
            dt = float((sigmas[si + 1] - sigmas[si]).item())
            latents = latents + dt * pred
            print(f"[vk-e2e] step {si+1}/{len(timesteps)} t={t_val:.1f} rms={float(np.sqrt(np.mean(latents*latents))):.4f} hwm={peak_hwm}kB ({time.time()-st0:.1f}s)", flush=True)

        srv.unload(man["dit_stem"]["name"])
        for entry in man["dit_chunks"]:
            srv.unload(entry["name"])
        srv.unload(man["dit_head"]["name"])
        dit_ms = round((time.time() - dit0) * 1000.0, 1)

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        lat_path = out_path.with_suffix(".latent.pt")
        torch.save({"latents": torch.from_numpy(latents.copy()), "end_step": end_step, "vm_hwm_kb": peak_hwm}, lat_path)
        if args.skip_vae:
            print(json.dumps({"ctx": "shell", "latent": str(lat_path), "end_step": end_step, "te_ms": te_ms, "dit_ms": dit_ms, "vm_hwm_kb": peak_hwm}, indent=2), flush=True)
            return

        vae0 = time.time()
        bn_raw = np.fromfile(pack_dir / man["vae_bn"]["file"], dtype="<f4")
        bn_mean = torch.from_numpy(bn_raw[:128].copy()).view(1, 128, 1, 1)
        bn_var = torch.from_numpy(bn_raw[128:256].copy()).view(1, 128, 1, 1)
        z = torch.from_numpy(latents) * (bn_var + float(man["vae_bn_eps"])).sqrt() + bn_mean
        z_unp = z.reshape(1, 32, 2, 2, h_lat, w_lat).permute(0, 1, 4, 2, 5, 3).reshape(1, 32, 2 * h_lat, 2 * w_lat).numpy()
        tile_unp = int(man["vae_tile_unp"])
        r = srv.load(man["vae_tile"]["name"], pack_dir / man["vae_tile"]["file"])
        peak_hwm = max(peak_hwm, r.get("vm_hwm_kb", 0))
        f_zt = work / "z_tile.bin"
        f_rgb = work / "rgb_tile.bin"
        _save_f32(f_zt, z_unp)
        r = srv.forward(man["vae_tile"]["name"], [{"file": str(f_zt), "dtype": "float32", "shape": [1, 32, tile_unp, tile_unp]}], [f_rgb])
        peak_hwm = max(peak_hwm, r.get("vm_hwm_kb", 0))
        rgb = _load_f32(f_rgb, (3, height, width))
        arr = ((np.transpose(rgb, (1, 2, 0)) + 1.0) * 127.5).clip(0, 255).round().astype(np.uint8)
        srv.unload(man["vae_tile"]["name"])
        vae_ms = round((time.time() - vae0) * 1000.0, 1)

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(out_path)
        rep = {
            "ctx": "shell",
            "out": str(out_path),
            "te_ms": te_ms,
            "dit_ms": dit_ms,
            "vae_ms": vae_ms,
            "total_ms": round((time.time() - t0) * 1000.0, 1),
            "vm_hwm_kb": peak_hwm,
            "pixels": _pixel_stats(arr),
        }
        if args.ref_png and Path(args.ref_png).is_file():
            ref = np.array(Image.open(args.ref_png).convert("RGB"))
            rep["vs_ref"] = _diff_stats(ref, arr)
        print(json.dumps(rep, indent=2), flush=True)
    finally:
        srv.close()


if __name__ == "__main__":
    main()
