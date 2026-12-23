import argparse
import gc
import json
import math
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
from models import MossDiTBlock


def _pixel_stats(img_np):
    arr = img_np.astype(np.float32)
    return {
        "shape": list(img_np.shape),
        "min": int(img_np.min()),
        "max": int(img_np.max()),
        "mean": round(float(arr.mean()), 2),
        "std": round(float(arr.std()), 2),
        "channel_stds": [round(float(arr[:, :, c].std()), 2) for c in range(3)],
    }


def _diff_stats(ref_np, got_np):
    diff = ref_np.astype(np.float32) - got_np.astype(np.float32)
    mae = float(np.abs(diff).mean())
    mse = float((diff * diff).mean())
    psnr = 999.0 if mse == 0.0 else 10.0 * math.log10((255.0 * 255.0) / mse)
    return {"mae_255": round(mae, 3), "psnr_db": round(psnr, 2)}


def _apply_quant_in_place(model, scheme):
    if scheme in ("fp32", "bf16"):
        return model
    from torchao.quantization import IntxWeightOnlyConfig, quantize_
    from torchao.quantization.granularity import PerGroup

    if scheme.startswith("int4_wo_g"):
        g = int(scheme.split("g")[1])
        quantize_(model, IntxWeightOnlyConfig(weight_dtype=torch.int4, granularity=PerGroup(g)))
        return model
    if scheme.startswith("int8_wo_g"):
        g = int(scheme.split("g")[1])
        quantize_(model, IntxWeightOnlyConfig(weight_dtype=torch.int8, granularity=PerGroup(g)))
        return model
    raise ValueError(f"Unsupported scheme: {scheme}")


def _load_single_block_and_run(st, blk_cache, idx, quant_scheme, prefix, x, rope, mod):
    if idx in blk_cache:
        return blk_cache[idx](x, rope, mod)
    blk = MossDiTBlock(dim=3072, ffn_dim=8192, heads=24).eval()
    blk.load_state_dict(mf.load_moss_block_sd(st, idx, prefix=prefix), strict=True)
    if quant_scheme not in ("fp32", "bf16"):
        _apply_quant_in_place(blk, quant_scheme)
    out = blk(x, rope, mod)
    del blk
    return out


def _fake_quant_tensor(w, scheme):
    from safetensors_to_ptd import _build_regular_hadamard

    out_f, in_f = w.shape
    if scheme == "fq_int4_g128":
        g, qmin, qmax, denom, use_had = 128, -8, 7, 7.5, False
    elif scheme == "fq_int4_g32":
        g, qmin, qmax, denom, use_had = 32, -8, 7, 7.5, False
    elif scheme == "fq_int8_g128":
        g, qmin, qmax, denom, use_had = 128, -128, 127, 127.5, False
    elif scheme == "fq_had256_int4_g128":
        g, qmin, qmax, denom, use_had = 128, -8, 7, 7.5, True
    else:
        raise ValueError(f"Unsupported fq scheme: {scheme}")
    if use_had:
        h = _build_regular_hadamard(256)
        ww = torch.matmul(w.reshape(out_f, -1, 256), h).reshape(out_f, -1, g)
    else:
        ww = w.reshape(out_f, -1, g)
    sc = (ww.abs().amax(dim=-1, keepdim=True) / denom).clamp_(min=1e-12)
    ww.div_(sc).round_().clamp_(qmin, qmax).mul_(sc)
    if use_had:
        return torch.matmul(ww.reshape(out_f, -1, 256), h).reshape(out_f, in_f)
    return ww.reshape(out_f, in_f)


def _fake_quant_block_inplace(blk, scheme):
    with torch.no_grad():
        for name in ("q", "k", "v", "o", "ffn_up_gate", "ffn_down"):
            p = blk.proj[name].weight
            if scheme == "fq_had256_int4_g128":
                p.copy_(_fake_quant_tensor(p, scheme))
            else:
                _fake_quant_tensor(p, scheme)


def _build_quant_cache(dit_path, num_layers, quant_scheme, prefix=""):
    stem_m = mf.MossDiTStem().eval()
    head_m = mf.MossDiTHead().eval()
    blk_cache = {}
    with mf.SafeTensorsMmap(dit_path) as st:
        stem_sd, head_sd = mf.load_moss_stem_head_sd(st, prefix=prefix)
        stem_m.load_state_dict(stem_sd, strict=True)
        head_m.load_state_dict(head_sd, strict=True)
        if quant_scheme not in ("fp32", "bf16") and not quant_scheme.startswith("fq_"):
            for i in range(num_layers):
                blk = MossDiTBlock(dim=3072, ffn_dim=8192, heads=24).eval()
                blk.load_state_dict(mf.load_moss_block_sd(st, i, prefix=prefix), strict=True)
                _apply_quant_in_place(blk, quant_scheme)
                blk_cache[i] = blk
                if (i + 1) % 14 == 0 or i + 1 == num_layers:
                    print(f"[dit-load] quantized {i + 1}/{num_layers} blocks ({quant_scheme})", flush=True)
    return stem_m, head_m, blk_cache


def _run_dit_step_pair(st, stem, head, blk_cache, reusable_blk, quant_scheme, prefix, latents, timestep, pos_emb, neg_emb, rope_pos, rope_neg, skip_layers):
    h_lat, w_lat = latents.shape[2], latents.shape[3]
    hw = h_lat * w_lat
    do_cfg = neg_emb is not None
    with torch.no_grad():
        xc, mod_c, hmod_c = stem(latents.float(), timestep, pos_emb.float(), rope_pos[:, hw:].float())
        if do_cfg:
            xu, mod_u, hmod_u = stem(latents.float(), timestep, neg_emb.float(), rope_neg[:, hw:].float())
        else:
            xu, mod_u, hmod_u = None, None, None
        for idx in range(42):
            run_u = do_cfg and (idx not in skip_layers)
            if idx in blk_cache:
                blk = blk_cache[idx]
                xc = blk(xc, rope_pos, mod_c)
                if run_u:
                    xu = blk(xu, rope_neg, mod_u)
            else:
                mf.load_moss_block_into(st, reusable_blk, idx, prefix=prefix)
                if quant_scheme.startswith("fq_"):
                    _fake_quant_block_inplace(reusable_blk, quant_scheme)
                xc = reusable_blk(xc, rope_pos, mod_c)
                if run_u:
                    xu = reusable_blk(xu, rope_neg, mod_u)
        out_c = head(xc[:, :hw], hmod_c).transpose(1, 2).reshape(1, 128, h_lat, w_lat).float()
        if do_cfg:
            out_u = head(xu[:, :hw], hmod_u).transpose(1, 2).reshape(1, 128, h_lat, w_lat).float()
            return out_c, out_u
        return out_c, None


def _detect_prefix(path):
    with mf.SafeTensorsMmap(path) as st:
        keys = st.keys()
        for pfx in ("model.diffusion_model.", "diffusion_model.", ""):
            if any(k.startswith(f"{pfx}layers.0.") for k in keys):
                return pfx
    return ""


def cmd_encode(args):
    tok = Tokenizer.from_file(args.tokenizer).compile()
    t0 = time.time()
    formatted = mf.format_moss_prompt(args.prompt)
    ids = tok.encode(formatted).ids
    print(f"[encode] prompt len={len(ids)} tokens: {ids[:8]}...", flush=True)
    emb = mf.encode_qwen35_streaming(args.te, ids)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"prompt": args.prompt, "formatted": formatted, "token_ids": ids, "embeds": emb}, out)
    print(f"[encode] saved {out} shape={list(emb.shape)} rms={float(emb.square().mean().sqrt()):.5f} elapsed={time.time()-t0:.1f}s", flush=True)


def cmd_generate(args):
    pos_d = torch.load(args.pos, map_location="cpu", weights_only=True)
    pos_emb = pos_d["embeds"].float()
    do_cfg = args.cfg != 1.0
    neg_emb = None
    if do_cfg:
        neg_d = torch.load(args.neg, map_location="cpu", weights_only=True)
        neg_emb = neg_d["embeds"].float()
    h_lat = args.height // 16
    w_lat = args.width // 16
    if args.init_latent:
        ld = torch.load(args.init_latent, map_location="cpu", weights_only=True)
        latents = ld["latents"].float()
    else:
        g = torch.Generator().manual_seed(args.seed)
        latents = torch.randn(1, 128, h_lat, w_lat, generator=g, dtype=torch.float32)
    sigmas, timesteps = mf.moss_schedule(args.steps, shift=args.shift)
    start_step = max(0, args.start_step)
    end_step = len(timesteps) if args.end_step <= 0 else min(args.end_step, len(timesteps))
    rope_pos = mf.moss_build_rope(h_lat, w_lat, pos_emb.shape[1])
    rope_neg = mf.moss_build_rope(h_lat, w_lat, neg_emb.shape[1]) if do_cfg else None
    skip_uncond = tuple(int(x) for x in args.uncond_skip.split(",") if x.strip())
    prefix = _detect_prefix(args.dit)
    t_load = time.time()
    stem, head, blk_cache = _build_quant_cache(args.dit, 42, args.quant, prefix=prefix)
    reusable_blk = None if len(blk_cache) == 42 else MossDiTBlock(dim=3072, ffn_dim=8192, heads=24).eval()
    print(f"[gen] prepared DiT in {time.time()-t_load:.1f}s (prefix={prefix!r}, quant={args.quant}, cached={len(blk_cache)}, steps={start_step}..{end_step}/{len(timesteps)}, cfg={args.cfg}, size={args.width}x{args.height})", flush=True)
    t_run = time.time()
    with mf.SafeTensorsMmap(args.dit) as st:
        for si in range(start_step, end_step):
            ts0 = time.time()
            t_val = timesteps[si : si + 1]
            pred_c, pred_u = _run_dit_step_pair(
                st, stem, head, blk_cache, reusable_blk, args.quant, prefix, latents, t_val, pos_emb, neg_emb, rope_pos, rope_neg, skip_uncond
            )
            if do_cfg:
                pred = pred_u + args.cfg * (pred_c - pred_u)
            else:
                pred = pred_c
            dt_sig = sigmas[si + 1] - sigmas[si]
            latents = latents + dt_sig * pred
            print(f"[gen] step {si+1}/{len(timesteps)} t={float(t_val.item()):.1f} sigma={float(sigmas[si].item()):.4f}->{float(sigmas[si+1].item()):.4f} rms={float(latents.square().mean().sqrt()):.4f} ({time.time()-ts0:.1f}s)", flush=True)
    del stem, head, blk_cache, reusable_blk
    gc.collect()
    lat_path = Path(args.out).with_suffix(".latent.pt")
    lat_path.parent.mkdir(parents=True, exist_ok=True)
    safe_args = {k: v for k, v in vars(args).items() if k != "func"}
    torch.save({"latents": latents, "args": safe_args, "end_step": end_step}, lat_path)
    if args.skip_vae:
        print(json.dumps({"latent": str(lat_path), "end_step": end_step, "elapsed_s": round(time.time() - t_run, 1)}, indent=2), flush=True)
        return
    vae = mf.load_flux2_vae_decoder(args.vae)
    with torch.no_grad():
        rgb = vae.decode_raw_latent(latents.float())[0]
    arr = ((rgb.permute(1, 2, 0).numpy() + 1.0) * 127.5).clip(0, 255).round().astype(np.uint8)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(out_path)
    stats = _pixel_stats(arr)
    report = {
        "out": str(out_path),
        "latent": str(lat_path),
        "quant": args.quant,
        "steps": len(timesteps),
        "cfg": args.cfg,
        "seed": args.seed,
        "width": args.width,
        "height": args.height,
        "elapsed_s": round(time.time() - t_run, 1),
        "pixels": stats,
    }
    if args.ref_png and Path(args.ref_png).is_file():
        ref_arr = np.array(Image.open(args.ref_png).convert("RGB"))
        report["vs_ref"] = _diff_stats(ref_arr, arr)
    print(json.dumps(report, indent=2), flush=True)


def cmd_decode(args):
    d = torch.load(args.latent, map_location="cpu", weights_only=True)
    lat = d["latents"].float()
    vae = mf.load_flux2_vae_decoder(args.vae)
    with torch.no_grad():
        rgb = vae.decode_raw_latent(lat)[0]
    arr = ((rgb.permute(1, 2, 0).numpy() + 1.0) * 127.5).clip(0, 255).round().astype(np.uint8)
    Image.fromarray(arr).save(args.out)
    print(json.dumps({"out": args.out, "pixels": _pixel_stats(arr)}, indent=2))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("encode")
    pe.add_argument("--te", required=True)
    pe.add_argument("--tokenizer", required=True)
    pe.add_argument("--prompt", required=True)
    pe.add_argument("--out", required=True)
    pe.set_defaults(func=cmd_encode)

    pg = sub.add_parser("generate")
    pg.add_argument("--dit", required=True)
    pg.add_argument("--vae", required=True)
    pg.add_argument("--pos", required=True)
    pg.add_argument("--neg", required=True)
    pg.add_argument("--out", required=True)
    pg.add_argument("--width", type=int, default=512)
    pg.add_argument("--height", type=int, default=512)
    pg.add_argument("--steps", type=int, default=16)
    pg.add_argument("--cfg", type=float, default=3.0)
    pg.add_argument("--shift", type=float, default=5.0)
    pg.add_argument("--seed", type=int, default=42)
    pg.add_argument("--uncond-skip", default="22")
    pg.add_argument("--quant", default="bf16")
    pg.add_argument("--ref-png", default="")
    pg.add_argument("--init-latent", default="")
    pg.add_argument("--start-step", type=int, default=0)
    pg.add_argument("--end-step", type=int, default=0)
    pg.add_argument("--skip-vae", action="store_true")
    pg.set_defaults(func=cmd_generate)

    pd = sub.add_parser("decode")
    pd.add_argument("--vae", required=True)
    pd.add_argument("--latent", required=True)
    pd.add_argument("--out", required=True)
    pd.set_defaults(func=cmd_decode)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
