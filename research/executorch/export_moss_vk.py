import argparse
import gc
import hashlib
import json
import shutil
import struct
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "executorch"))
import experiment
import moss_full_models as mf
from models import MossRMSNorm, moss_rotate, moss_situ


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _moss_attn_masked(q, k, v, rope, heads, mask):
    shape = (q.shape[0], q.shape[1], heads, q.shape[2] // heads)
    q = moss_rotate(q.reshape(shape), rope).transpose(1, 2)
    k = moss_rotate(k.reshape(shape), rope).transpose(1, 2)
    v = v.reshape(shape).transpose(1, 2)
    return F.scaled_dot_product_attention(q.to(v.dtype), k.to(v.dtype), v, attn_mask=mask).transpose(1, 2).flatten(2)


class MossTextBlockMasked(nn.Module):
    def __init__(self, dim=3072, ffn_dim=8192, heads=24):
        super().__init__()
        self.heads = heads
        self.norm1 = MossRMSNorm(dim)
        self.norm2 = MossRMSNorm(dim)
        self.q_norm = MossRMSNorm(dim // heads)
        self.k_norm = MossRMSNorm(dim // heads)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.ffn_gate = nn.Linear(dim, ffn_dim)
        self.ffn_up = nn.Linear(dim, ffn_dim)
        self.ffn_down = nn.Linear(ffn_dim, dim)

    def forward(self, x, rope, mask_txt):
        q, k, v = self.qkv(self.norm1(x)).chunk(3, -1)
        q = self.q_norm(q.unflatten(-1, (self.heads, -1))).flatten(2)
        k = self.k_norm(k.unflatten(-1, (self.heads, -1))).flatten(2)
        x = x + self.proj(_moss_attn_masked(q, k, v, rope, self.heads, mask_txt))
        y = self.norm2(x)
        return x + self.ffn_down(moss_situ(self.ffn_up(y), self.ffn_gate(y)))


class MossTextEmbedderMasked(nn.Module):
    def __init__(self, text_dim=4096, dim=3072, ffn_dim=8192, heads=24):
        super().__init__()
        self.proj = nn.Linear(text_dim, dim)
        self.blocks = nn.ModuleList([MossTextBlockMasked(dim, ffn_dim, heads) for _ in range(2)])

    def forward(self, x, rope_txt, mask_txt):
        x = self.proj(x)
        for blk in self.blocks:
            x = blk(x, rope_txt, mask_txt)
        return x


class MossDiTStemMasked(nn.Module):
    def __init__(self, dim=3072, ffn_dim=8192, heads=24, text_dim=4096, freq_dim=256, latent_ch=128):
        super().__init__()
        self.dim = dim
        self.freq_dim = freq_dim
        self.video_embedder = nn.Linear(latent_ch, dim)
        self.text_embedder = MossTextEmbedderMasked(text_dim, dim, ffn_dim, heads)
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.shared_block_modulation = nn.Linear(dim, 6 * dim)
        self.video_head_modulation = nn.Linear(dim, 2 * dim)
        half = freq_dim // 2
        freq = 10000.0 ** (-torch.arange(half, dtype=torch.float32) / half)
        self.register_buffer("_freq", freq, persistent=False)

    def forward(self, latents, timestep, text_embeds, rope_txt, mask_txt):
        b = latents.shape[0]
        phase = timestep.reshape(b, 1) * self._freq[None, :]
        t_emb = torch.cat((phase.cos(), phase.sin()), dim=-1)
        t = self.time_embedding(t_emb)
        mod = self.shared_block_modulation(t).view(b, 6, self.dim)
        head = self.video_head_modulation(t).view(b, 2, self.dim)
        video = self.video_embedder(latents.flatten(2).transpose(1, 2).contiguous())
        text = self.text_embedder(text_embeds, rope_txt, mask_txt)
        return torch.cat((video, text), dim=1), mod, head


class MossDiTBlockMasked(nn.Module):
    def __init__(self, dim=3072, ffn_dim=8192, heads=24):
        super().__init__()
        self.heads = heads
        self.norm1 = MossRMSNorm(dim)
        self.norm2 = MossRMSNorm(dim)
        self.q_norm = MossRMSNorm(dim // heads)
        self.k_norm = MossRMSNorm(dim // heads)
        self.proj = nn.ModuleDict({
            "q": nn.Linear(dim, dim, bias=False),
            "k": nn.Linear(dim, dim, bias=False),
            "v": nn.Linear(dim, dim, bias=False),
            "o": nn.Linear(dim, dim, bias=False),
            "ffn_up_gate": nn.Linear(dim, 2 * ffn_dim, bias=False),
            "ffn_down": nn.Linear(ffn_dim, dim, bias=False),
        })

    def forward(self, x, rope, modulation, mask):
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unbind(1)
        y = self.norm1(x) * (1.0 + scale_a[:, None]) + shift_a[:, None]
        q = self.q_norm(self.proj["q"](y).unflatten(-1, (self.heads, -1))).flatten(2)
        k = self.k_norm(self.proj["k"](y).unflatten(-1, (self.heads, -1))).flatten(2)
        x = x + self.proj["o"](_moss_attn_masked(q, k, self.proj["v"](y), rope, self.heads, mask)) * gate_a[:, None]
        y = self.norm2(x) * (1.0 + scale_f[:, None]) + shift_f[:, None]
        hidden, gate = self.proj["ffn_up_gate"](y).chunk(2, -1)
        return x + self.proj["ffn_down"](moss_situ(hidden, gate)) * gate_f[:, None]


class MossDiTChunk(nn.Module):
    def __init__(self, count, dim=3072, ffn_dim=8192, heads=24):
        super().__init__()
        self.blocks = nn.ModuleList([MossDiTBlockMasked(dim, ffn_dim, heads) for _ in range(count)])

    def forward(self, x, rope, mod, mask):
        for blk in self.blocks:
            x = blk(x, rope, mod, mask)
        return x


class Qwen35AttnWrapped(nn.Module):
    def __init__(self, text_len):
        super().__init__()
        self.layer = mf.Qwen35AttnLayer()
        cos, sin = mf.qwen35_build_rope(text_len)
        self.register_buffer("_rope_cos", cos, persistent=False)
        self.register_buffer("_rope_sin", sin, persistent=False)

    def forward(self, x):
        return self.layer(x, self._rope_cos, self._rope_sin)


class Qwen35Chunk(nn.Module):
    def __init__(self, layer_indices, text_len, add_final_norm=False):
        super().__init__()
        mods = []
        for idx in layer_indices:
            if (idx + 1) % 4 == 0:
                mods.append(Qwen35AttnWrapped(text_len))
            else:
                mods.append(mf.Qwen35GDNLayer(static_seq=text_len))
        self.layers = nn.ModuleList(mods)
        self.final_norm = mf.Qwen35RMSNormZero(4096, eps=1e-6) if add_final_norm else None

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        if self.final_norm is not None:
            x = self.final_norm(x)
        return x


class Flux2VaeTileWrapper(nn.Module):
    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, z_tile):
        return self.vae.decode_unpatchified(z_tile)


def _should_quant_linear(mod, fqn):
    if not isinstance(mod, nn.Linear):
        return False
    if mod.in_features < 512 or mod.out_features < 128:
        return False
    return True


def _apply_quant(model, scheme):
    if scheme in ("fp32", "fp16"):
        return model
    from torchao.quantization import Int8DynamicActivationIntxWeightConfig, IntxWeightOnlyConfig, quantize_
    from torchao.quantization.granularity import PerGroup

    if scheme.startswith("int4_wo_g"):
        g = int(scheme.split("g")[1])
        quantize_(model, IntxWeightOnlyConfig(weight_dtype=torch.int4, granularity=PerGroup(g)), filter_fn=_should_quant_linear)
        return model
    if scheme.startswith("int8_wo_g"):
        g = int(scheme.split("g")[1])
        quantize_(model, IntxWeightOnlyConfig(weight_dtype=torch.int8, granularity=PerGroup(g)), filter_fn=_should_quant_linear)
        return model
    if scheme.startswith("w4a8_g"):
        g = int(scheme.split("g")[1])
        quantize_(model, Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int4, weight_granularity=PerGroup(g)), filter_fn=_should_quant_linear)
        return model
    raise ValueError(f"Unsupported quant scheme: {scheme}")


def _export_vulkan_pte(name, model, inputs, out_path, compile_options=None):
    from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner
    from executorch.exir import to_edge_transform_and_lower

    t0 = time.time()
    ep = torch.export.export(model, inputs)
    gm = ep.module()
    if experiment.rewrite_aten_gm(gm):
        ep = torch.export.export(gm, inputs)
    part = VulkanPartitioner(compile_options=compile_options) if compile_options else VulkanPartitioner()
    edge = to_edge_transform_and_lower(ep, partitioner=[part])
    edge_gm = edge.exported_program().graph_module
    n_del = 0
    outside = []
    for node in edge_gm.graph.nodes:
        if node.op == "call_function":
            ts = str(node.target)
            if "executorch_call_delegate" in ts:
                n_del += 1
            elif "getitem" not in ts:
                outside.append(ts)
    et = edge.to_executorch()
    buf = et.buffer
    out_path.write_bytes(buf)
    elapsed = time.time() - t0
    print(f"[export] {name} -> {out_path.name} ({len(buf) / (1024 * 1024):.2f} MB) parts={n_del} outside={outside} {elapsed:.1f}s", flush=True)
    return {"name": name, "file": out_path.name, "bytes": len(buf), "parts": n_del, "outside": outside}


def _detect_prefix(path):
    with mf.SafeTensorsMmap(path) as st:
        keys = st.keys()
        for pfx in ("model.diffusion_model.", "diffusion_model.", ""):
            if any(k.startswith(f"{pfx}layers.0.") for k in keys):
                return pfx
    return ""


def _build_dit_groups(num_layers, chunk_size, skip_layers):
    groups = []
    cur = []
    for i in range(num_layers):
        if i in skip_layers:
            if cur:
                groups.append((cur, False))
                cur = []
            groups.append(([i], True))
            continue
        cur.append(i)
        if len(cur) >= chunk_size:
            groups.append((cur, False))
            cur = []
    if cur:
        groups.append((cur, False))
    return groups


def export_embed_bin(te_path, out_dir):
    out_path = out_dir / "qwen35_embed.bin"
    with mf.SafeTensorsMmap(te_path) as st:
        wkey = "model.language_model.embed_tokens.weight"
        skey = "model.language_model.embed_tokens.weight_scale"
        qkey = "model.language_model.embed_tokens.comfy_quant"
        info = st.header[wkey]
        vocab_size, dim = int(info["shape"][0]), int(info["shape"][1])
        gs = 0
        if qkey in st.header:
            qcfg = mf._parse_json_str(st.get_raw(qkey).numpy().tobytes().decode("utf-8", errors="replace"))
            if isinstance(qcfg, dict) and qcfg.get("convrot"):
                gs = int(qcfg.get("convrot_groupsize", 256))
        if info["dtype"] == "I8" and skey in st.header:
            sc = st.get_raw(skey).float().reshape(vocab_size).contiguous()
            w_raw = st.get_raw(wkey).contiguous()
            with open(out_path, "wb") as fh:
                fh.write(struct.pack("<IIII", 0x454D4231, vocab_size, dim, gs))
                fh.write(sc.numpy().astype("<f4").tobytes())
                fh.write(w_raw.numpy().astype("i1").tobytes())
        else:
            w = st.get_weight_float(wkey, decode_convrot=True)
            sc = (w.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
            wi8 = torch.round(w / sc[:, None]).clamp(-127, 127).to(torch.int8)
            with open(out_path, "wb") as fh:
                fh.write(struct.pack("<IIII", 0x454D4231, vocab_size, dim, 0))
                fh.write(sc.numpy().astype("<f4").tobytes())
                fh.write(wi8.numpy().astype("i1").tobytes())
    print(f"[export] qwen35_embed.bin -> {out_path.stat().st_size / (1024 * 1024):.2f} MB vocab={vocab_size} dim={dim} gs={gs}", flush=True)


def export_vae(vae_path, out_dir, tile_unp=32):
    vae = mf.load_flux2_vae_decoder(vae_path)
    bn_path = out_dir / "vae_bn.bin"
    with open(bn_path, "wb") as fh:
        fh.write(vae.bn_mean.float().numpy().astype("<f4").tobytes())
        fh.write(vae.bn_var.float().numpy().astype("<f4").tobytes())
    wrapper = Flux2VaeTileWrapper(vae).eval()
    z = torch.randn(1, 32, tile_unp, tile_unp, dtype=torch.float32)
    out_path = out_dir / "flux2_vae_t256_fp16.pte"
    opts = {"force_fp16": True, "small_texture_limits": True}
    _export_vulkan_pte("flux2_vae_t256_fp16", wrapper, (z,), out_path, compile_options=opts)
    del wrapper, vae
    gc.collect()


def export_dit(dit_path, out_dir, width, height, text_len, quant_scheme, chunk_size, skip_layers, resume, chunk_filter=None):
    h_lat = height // 16
    w_lat = width // 16
    hw = h_lat * w_lat
    total_seq = hw + text_len
    prefix = _detect_prefix(dit_path)

    with mf.SafeTensorsMmap(dit_path) as st:
        stem_sd, head_sd = mf.load_moss_stem_head_sd(st, prefix=prefix)
        stem_path = out_dir / "moss_stem.pte"
        if chunk_filter is None or "stem" in chunk_filter:
            if not (resume and stem_path.is_file() and stem_path.stat().st_size > 0):
                stem = MossDiTStemMasked().eval()
                stem.load_state_dict(stem_sd, strict=True)
                _apply_quant(stem, quant_scheme)
                lat = torch.randn(1, 128, h_lat, w_lat, dtype=torch.float32)
                ts = torch.tensor([500.0], dtype=torch.float32)
                te = torch.randn(1, text_len, 4096, dtype=torch.float32)
                rt = torch.randn(1, text_len, 128, dtype=torch.float32)
                mt = torch.ones(1, 1, 1, text_len, dtype=torch.bool)
                _export_vulkan_pte("moss_stem", stem, (lat, ts, te, rt, mt), stem_path)
                del stem
                gc.collect()

        head_path = out_dir / "moss_head.pte"
        if chunk_filter is None or "head" in chunk_filter:
            if not (resume and head_path.is_file() and head_path.stat().st_size > 0):
                head = mf.MossDiTHead().eval()
                head.load_state_dict(head_sd, strict=True)
                vt = torch.randn(1, hw, 3072, dtype=torch.float32)
                hm = torch.randn(1, 2, 3072, dtype=torch.float32)
                _export_vulkan_pte("moss_head", head, (vt, hm), head_path)
                del head
                gc.collect()

        groups = _build_dit_groups(42, chunk_size, skip_layers)
        x_ex = torch.randn(1, total_seq, 3072, dtype=torch.float32)
        rope_ex = torch.randn(1, total_seq, 128, dtype=torch.float32)
        mod_ex = torch.randn(1, 6, 3072, dtype=torch.float32)
        mask_ex = torch.ones(1, 1, 1, total_seq, dtype=torch.bool)
        for gi, (indices, _is_skip) in enumerate(groups):
            if chunk_filter is not None and str(gi) not in chunk_filter:
                continue
            name = f"moss_c{gi}"
            out_path = out_dir / f"{name}.pte"
            if resume and out_path.is_file() and out_path.stat().st_size > 0:
                print(f"[export] skip existing {out_path.name}", flush=True)
                continue
            chunk = MossDiTChunk(len(indices)).eval()
            for bi, li in enumerate(indices):
                chunk.blocks[bi].load_state_dict(mf.load_moss_block_sd(st, li, prefix=prefix), strict=True)
            _apply_quant(chunk, quant_scheme)
            _export_vulkan_pte(f"{name}({indices[0]}..{indices[-1]})", chunk, (x_ex, rope_ex, mod_ex, mask_ex), out_path)
            del chunk
            gc.collect()


def export_te(te_path, out_dir, text_len, quant_scheme, chunk_size, resume, chunk_filter=None):
    with mf.SafeTensorsMmap(te_path) as st:
        groups = [list(range(i, min(i + chunk_size, 32))) for i in range(0, 32, chunk_size)]
        x_ex = torch.randn(1, text_len, 4096, dtype=torch.float32)
        for gi, indices in enumerate(groups):
            if chunk_filter is not None and str(gi) not in chunk_filter:
                continue
            name = f"qwen35_c{gi}"
            out_path = out_dir / f"{name}.pte"
            if resume and out_path.is_file() and out_path.stat().st_size > 0:
                print(f"[export] skip existing {out_path.name}", flush=True)
                continue
            is_last = gi == len(groups) - 1
            chunk = Qwen35Chunk(indices, text_len, add_final_norm=is_last).eval()
            for bi, li in enumerate(indices):
                is_full, sd = mf.load_qwen35_layer_sd(st, li)
                if is_full:
                    chunk.layers[bi].layer.load_state_dict(sd, strict=True)
                else:
                    chunk.layers[bi].load_state_dict(sd, strict=True)
            if is_last:
                chunk.final_norm.weight.data.copy_(st.get_weight_float("model.language_model.norm.weight"))
            _apply_quant(chunk, quant_scheme)
            _export_vulkan_pte(f"{name}({indices[0]}..{indices[-1]})", chunk, (x_ex,), out_path)
            del chunk
            gc.collect()


def _file_entry(out_dir, name, filename, base_url="", skip_on_uncond=False):
    p = out_dir / filename
    if not p.is_file():
        raise FileNotFoundError(f"Missing exported file: {p}")
    entry = {
        "name": name,
        "file": filename,
        "bytes": p.stat().st_size,
        "sha256": _sha256_file(p),
        "url": f"{base_url.rstrip('/')}/{filename}" if base_url else "",
    }
    if skip_on_uncond:
        entry["skip_on_uncond"] = True
    return entry


def write_manifest(args, out_dir):
    tok_dst = out_dir / "tokenizer.json"
    if not tok_dst.is_file():
        shutil.copy2(args.tokenizer, tok_dst)
    skip_layers = {int(x) for x in args.uncond_skip.split(",") if x.strip()}
    dit_groups = _build_dit_groups(42, args.dit_chunk_size, skip_layers)
    te_groups = [list(range(i, min(i + args.te_chunk_size, 32))) for i in range(0, 32, args.te_chunk_size)]
    manifest = {
        "format": "at2i-etvk-pack-v1",
        "id": args.pack_id,
        "name": args.pack_name,
        "version": "1",
        "quant": args.quant,
        "width": args.width,
        "height": args.height,
        "text_len": args.text_len,
        "latent_channels": 128,
        "dim": 3072,
        "head_dim": 128,
        "te_hidden": 4096,
        "te_convrot_gs": 256,
        "vae_tile_unp": 32,
        "vae_stride_unp": 16,
        "vae_tile_px": 256,
        "vae_overlap_px": 128,
        "vae_bn_eps": 1e-4,
        "default_steps": args.default_steps,
        "default_cfg": args.default_cfg,
        "shift": 5.0,
        "training_shift": 1.0,
        "num_train_timesteps": 1000,
        "tokenizer": _file_entry(out_dir, "tokenizer", "tokenizer.json", args.base_url),
        "te_embed": _file_entry(out_dir, "qwen35_embed", "qwen35_embed.bin", args.base_url),
        "te_chunks": [
            _file_entry(out_dir, f"qwen35_c{i}", f"qwen35_c{i}.pte", args.base_url)
            for i in range(len(te_groups))
        ],
        "dit_stem": _file_entry(out_dir, "moss_stem", "moss_stem.pte", args.base_url),
        "dit_chunks": [
            _file_entry(out_dir, f"moss_c{i}", f"moss_c{i}.pte", args.base_url, skip_on_uncond=is_skip)
            for i, (_idx, is_skip) in enumerate(dit_groups)
        ],
        "dit_head": _file_entry(out_dir, "moss_head", "moss_head.pte", args.base_url),
        "vae_tile": _file_entry(out_dir, "flux2_vae_t256_fp16", "flux2_vae_t256_fp16.pte", args.base_url),
        "vae_bn": _file_entry(out_dir, "vae_bn", "vae_bn.bin", args.base_url),
    }
    mp = out_dir / "vk_manifest.json"
    mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    total_b = (
        manifest["tokenizer"]["bytes"]
        + manifest["te_embed"]["bytes"]
        + sum(x["bytes"] for x in manifest["te_chunks"])
        + manifest["dit_stem"]["bytes"]
        + sum(x["bytes"] for x in manifest["dit_chunks"])
        + manifest["dit_head"]["bytes"]
        + manifest["vae_tile"]["bytes"]
        + manifest["vae_bn"]["bytes"]
    )
    print(f"[manifest] wrote {mp} total={total_b / (1024 * 1024 * 1024):.2f} GiB", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dit", required=True)
    p.add_argument("--te", required=True)
    p.add_argument("--vae", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--text-len", type=int, default=64)
    p.add_argument("--quant", default="int4_wo_g128")
    p.add_argument("--dit-chunk-size", type=int, default=11)
    p.add_argument("--te-chunk-size", type=int, default=4)
    p.add_argument("--uncond-skip", default="22")
    p.add_argument("--default-steps", type=int, default=12)
    p.add_argument("--default-cfg", type=float, default=3.0)
    p.add_argument("--pack-id", default="moss-image-sft-vk-q4g128")
    p.add_argument("--pack-name", default="MOSS-Image SFT (Vulkan INT4)")
    p.add_argument("--base-url", default="")
    p.add_argument("--part", choices=("all", "embed", "vae", "dit", "te", "manifest"), default="all")
    p.add_argument("--chunks", default="")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    skip_layers = {int(x) for x in args.uncond_skip.split(",") if x.strip()}
    chunk_filter = {x.strip() for x in args.chunks.split(",") if x.strip()} if args.chunks.strip() else None

    if args.part in ("all", "embed"):
        export_embed_bin(args.te, out_dir)
    if args.part in ("all", "vae"):
        export_vae(args.vae, out_dir)
    if args.part in ("all", "dit"):
        export_dit(args.dit, out_dir, args.width, args.height, args.text_len, args.quant, args.dit_chunk_size, skip_layers, args.resume, chunk_filter=chunk_filter)
    if args.part in ("all", "te"):
        export_te(args.te, out_dir, args.text_len, args.quant, args.te_chunk_size, args.resume, chunk_filter=chunk_filter)
    if args.part in ("all", "manifest"):
        write_manifest(args, out_dir)


if __name__ == "__main__":
    main()
