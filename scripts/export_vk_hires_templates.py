import argparse
import gc
import gzip
import hashlib
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "src" / "apk" / "node" / "assets" / "templates"
TEXT_LEN = 128

HIRES_TIERS = [
    ("fhd", 8192, 8320, 256),
    ("2k", 12288, 12416, 256),
]

QUANTS = ("w4a8_g128", "int4_wo_g128")


class MossRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight


def moss_situ(hidden, gate):
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


def moss_rotate(x, rope):
    sin, cos = rope.chunk(2, -1)
    sin = torch.cat((sin, sin), -1).unsqueeze(-2)
    cos = torch.cat((cos, cos), -1).unsqueeze(-2)
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


def _moss_attn_qchunk(q, k, v, rope, heads, mask, q_chunk):
    b, s, d = q.shape
    hd = d // heads
    shape = (b, s, heads, hd)
    qh = moss_rotate(q.reshape(shape), rope).transpose(1, 2).to(v.dtype)
    kh = moss_rotate(k.reshape(shape), rope).transpose(1, 2).to(v.dtype)
    vh = v.reshape(shape).transpose(1, 2)
    if s <= q_chunk:
        return F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask).transpose(1, 2).flatten(2)
    outs = []
    for start in range(0, s, q_chunk):
        end = min(start + q_chunk, s)
        outs.append(F.scaled_dot_product_attention(qh[:, :, start:end, :], kh, vh, attn_mask=mask))
    return torch.cat(outs, dim=2).transpose(1, 2).flatten(2)


def _apply_head_rmsnorm_safe(norm_mod, x, heads, max_rows=2112):
    b, s, d = x.shape
    if s * heads <= 60000:
        return norm_mod(x.unflatten(-1, (heads, -1))).flatten(2)
    outs = []
    for i in range(0, s, max_rows):
        outs.append(norm_mod(x[:, i : i + max_rows, :].unflatten(-1, (heads, -1))).flatten(2))
    return torch.cat(outs, dim=1)


class MossDiTBlockQChunk(nn.Module):
    def __init__(self, q_chunk, dim=3072, ffn_dim=8192, heads=24):
        super().__init__()
        self.heads = heads
        self.q_chunk = q_chunk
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
        q = _apply_head_rmsnorm_safe(self.q_norm, self.proj["q"](y), self.heads)
        k = _apply_head_rmsnorm_safe(self.k_norm, self.proj["k"](y), self.heads)
        x = x + self.proj["o"](_moss_attn_qchunk(q, k, self.proj["v"](y), rope, self.heads, mask, self.q_chunk)) * gate_a[:, None]
        y = self.norm2(x) * (1.0 + scale_f[:, None]) + shift_f[:, None]
        hidden, gate = self.proj["ffn_up_gate"](y).chunk(2, -1)
        return x + self.proj["ffn_down"](moss_situ(hidden, gate)) * gate_f[:, None]


class MossDiTChunkQ(nn.Module):
    def __init__(self, count, q_chunk, dim=3072, ffn_dim=8192, heads=24):
        super().__init__()
        self.blocks = nn.ModuleList([MossDiTBlockQChunk(q_chunk, dim, ffn_dim, heads) for _ in range(count)])

    def forward(self, x, rope, mod, mask):
        for blk in self.blocks:
            x = blk(x, rope, mod, mask)
        return x


class MossDiTHead(nn.Module):
    def __init__(self, dim=3072, latent_ch=128):
        super().__init__()
        self.final_norm_video = MossRMSNorm(dim)
        self.final_linear_video = nn.Linear(dim, latent_ch, bias=False)

    def forward(self, video_tokens, head_mod):
        x = self.final_norm_video(video_tokens)
        x = x * (1.0 + head_mod[:, 1, None]) + head_mod[:, 0, None]
        return self.final_linear_video(x)


def _should_quant_linear(mod, fqn):
    if not isinstance(mod, nn.Linear):
        return False
    return mod.in_features >= 512 and mod.out_features >= 128


def _apply_quant(model, scheme):
    if scheme in ("fp32", "fp16"):
        return model
    from torchao.quantization import Int8DynamicActivationIntxWeightConfig, IntxWeightOnlyConfig, quantize_
    from torchao.quantization.granularity import PerGroup

    if scheme.startswith("int4_wo_g"):
        g = int(scheme.split("g")[1])
        quantize_(model, IntxWeightOnlyConfig(weight_dtype=torch.int4, granularity=PerGroup(g)), filter_fn=_should_quant_linear)
        return model
    if scheme.startswith("w4a8_g"):
        g = int(scheme.split("g")[1])
        quantize_(model, Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int4, weight_granularity=PerGroup(g)), filter_fn=_should_quant_linear)
        return model
    raise ValueError(f"Unsupported quant scheme: {scheme}")


def _rewrite_aten_gm(gm):
    changed = False
    for node in list(gm.graph.nodes):
        if node.op != "call_function":
            continue
        tgt = node.target
        tstr = str(tgt)
        if tgt == torch.ops.aten._assert_tensor_metadata.default:
            gm.graph.erase_node(node)
            changed = True
            continue
        if node.kwargs.get("dtype") == torch.float64:
            kw = dict(node.kwargs)
            kw["dtype"] = torch.float32
            node.kwargs = kw
            changed = True
        if "double" in tstr:
            with gm.graph.inserting_before(node):
                rep = gm.graph.call_function(torch.ops.aten._to_copy.default, (node.args[0],), {"dtype": torch.float32})
            node.replace_all_uses_with(rep)
            gm.graph.erase_node(node)
            changed = True
    if changed:
        gm.graph.lint()
        gm.recompile()
    return changed


def _quantize_q4_bytes(w_t):
    with torch.no_grad():
        wf = w_t.detach().cpu().float().contiguous()
        out_d, in_d = int(wf.shape[0]), int(wf.shape[1])
        num_groups = in_d // 128
        pad_cols = ((in_d + 7) // 8) * 8
        scale_stride = ((out_d + 3) // 4) * 4
        sum_stride = ((out_d + 7) // 8) * 8
        wg = wf.reshape(out_d, num_groups, 128)
        eps = float(np.finfo(np.float32).eps)
        sc = (wg.abs().amax(dim=-1) / 7.5).clamp(min=eps)
        inv_sc = torch.reciprocal(sc)
        q = torch.round(wg * inv_sc.unsqueeze(-1)).clamp(-8.0, 7.0).to(torch.int32)
        sums = q.sum(dim=-1, dtype=torch.int32)
        q_flat = q.reshape(out_d, in_d)
        if pad_cols > in_d:
            q_flat = F.pad(q_flat, (0, pad_cols - in_d))
        even = q_flat[:, 0::2] + 8
        odd = q_flat[:, 1::2] + 8
        packed = ((odd << 4) | even).to(torch.uint8).contiguous()
        sc_t = torch.zeros((num_groups, scale_stride), dtype=torch.float32)
        sc_t[:, :out_d] = sc.transpose(0, 1)
        sums_t = torch.zeros((num_groups, sum_stride), dtype=torch.int32)
        sums_t[:, :out_d] = sums.transpose(0, 1)
    return (
        packed.numpy().tobytes(),
        sc_t.numpy().astype("<f4", copy=False).tobytes(),
        sums_t.numpy().astype("<i4", copy=False).tobytes(),
        out_d,
        in_d,
    )


def _pad4_bytes_f32(t):
    arr = t.detach().cpu().float().contiguous().numpy().astype(np.float32).ravel()
    rem = arr.size % 4
    if rem:
        arr = np.concatenate([arr, np.zeros(4 - rem, dtype=np.float32)])
    return arr.astype("<f4").tobytes()


def _param_tensor(name, shape, base_seed):
    digest = hashlib.blake2b(f"{base_seed}:{name}".encode("utf-8"), digest_size=8).digest()
    seed = int.from_bytes(digest, "little") & 0x7FFFFFFFFFFFFFFF
    g = torch.Generator().manual_seed(seed)
    if len(shape) >= 2:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * 0.17 + (0.011 if base_seed % 2 else -0.013)).contiguous()
    return (torch.randn(shape, generator=g, dtype=torch.float32) * 0.13 + (0.19 if base_seed % 2 else -0.17)).contiguous()


def _fill_model_params_(model, base_seed):
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(_param_tensor(name, tuple(p.shape), base_seed))


def _export_buf(name, model, inputs, dynamic_shapes=None, compile_options=None):
    from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner
    from executorch.exir import to_edge_transform_and_lower

    t0 = time.time()
    ep = torch.export.export(model, inputs, dynamic_shapes=dynamic_shapes)
    gm = ep.module()
    if _rewrite_aten_gm(gm):
        ep = torch.export.export(gm, inputs, dynamic_shapes=dynamic_shapes)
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
    buf = bytes(et.buffer)
    elapsed = time.time() - t0
    print(f"[export] {name} bytes={len(buf)} parts={n_del} outside={outside} {elapsed:.1f}s", flush=True)
    if n_del != 1 or outside:
        raise RuntimeError(f"Template {name} failed full Vulkan delegation: parts={n_del} outside={outside}")
    return buf


def _map_param_name(model_kind, param_name):
    if model_kind == "dit_chunk":
        parts = param_name.split(".")
        if parts[0] == "blocks":
            li = int(parts[1])
            rest = ".".join(parts[2:])
            if rest == "proj.q.weight":
                return ("layers.{L}.proj.q.weight", "layers.{L}.proj.qkv.weight", li, 0, 3072)
            if rest == "proj.k.weight":
                return ("layers.{L}.proj.k.weight", "layers.{L}.proj.qkv.weight", li, 3072, 3072)
            if rest == "proj.v.weight":
                return ("layers.{L}.proj.v.weight", "layers.{L}.proj.qkv.weight", li, 6144, 3072)
            return (f"layers.{{L}}.{rest}", "", li, 0, 0)
    return (param_name, "", -1, 0, 0)


def _find_all_slots_single(buf_a, bytes_a, limit=8):
    if not bytes_a:
        return []
    n = len(bytes_a)
    anchor_len = min(n, 64)
    anchor = bytes_a[:anchor_len]
    pos = buf_a.find(anchor, 0)
    hits = []
    n_buf = len(buf_a)
    while pos >= 0:
        if pos + n <= n_buf and (n == anchor_len or buf_a[pos : pos + n] == bytes_a):
            hits.append(pos)
            if len(hits) > limit:
                break
        pos = buf_a.find(anchor, pos + 1)
    return hits


def _discover_slots_single(model_kind, param_meta, seed_a, buf_a, quant, layer_count):
    slots = []
    covered = np.zeros(len(buf_a), dtype=bool)
    for pname, shape, is_q in param_meta:
        ta = _param_tensor(pname, shape, seed_a)
        src_key, alt_key, layer_off, slice_start, slice_len = _map_param_name(model_kind, pname)
        out_dim = int(ta.shape[0]) if ta.ndim >= 1 else 1
        in_dim = int(ta.shape[1]) if ta.ndim >= 2 else 1

        if is_q and quant in ("int4_wo_g128", "w4a8_g128"):
            pa, sa, ma, od, id_ = _quantize_q4_bytes(ta)
            del ta
            q_items = [("q4_packed", pa, 0), ("q4_scales", sa, 4)]
            if quant == "w4a8_g128":
                q_items.append(("q4_sums", ma, 8))
            for tr, ba, pad_to in q_items:
                hits = _find_all_slots_single(buf_a, ba)
                if len(hits) != 1:
                    raise RuntimeError(f"Single-export quantized slot {pname} ({tr}) hits={len(hits)}")
                off = hits[0]
                if covered[off : off + len(ba)].any():
                    raise RuntimeError(f"Overlapping slot {pname} ({tr}) off={off}")
                covered[off : off + len(ba)] = True
                slots.append({
                    "offset": int(off),
                    "size": int(len(ba)),
                    "src_key": src_key,
                    "alt_key": alt_key,
                    "transform": tr,
                    "layer_offset": int(layer_off),
                    "out_dim": int(od),
                    "in_dim": int(id_),
                    "slice_start": int(slice_start),
                    "slice_len": int(slice_len),
                    "pad_to": int(pad_to),
                })
            continue

        raw_f32_len = int(ta.numel()) * 4
        candidates = [
            ("f32_raw", ta.float().contiguous().numpy().astype("<f4").tobytes(), 0),
            ("f32_plus1_raw", (ta.float() + 1.0).contiguous().numpy().astype("<f4").tobytes(), 0),
            ("f32_pad4", _pad4_bytes_f32(ta), 4),
        ]
        del ta
        matched = False
        for tr, ba, pad_to in candidates:
            if tr.endswith("_pad4") and len(ba) == raw_f32_len:
                continue
            hits = _find_all_slots_single(buf_a, ba)
            if len(hits) == 1:
                off = hits[0]
                if covered[off : off + len(ba)].any():
                    raise RuntimeError(f"Overlapping slot {pname} ({tr}) off={off}")
                covered[off : off + len(ba)] = True
                slots.append({
                    "offset": int(off),
                    "size": int(len(ba)),
                    "src_key": src_key,
                    "alt_key": alt_key,
                    "transform": tr,
                    "layer_offset": int(layer_off),
                    "out_dim": int(out_dim),
                    "in_dim": int(in_dim),
                    "slice_start": int(slice_start),
                    "slice_len": int(slice_len),
                    "pad_to": int(pad_to),
                })
                matched = True
                break
        if not matched:
            raise RuntimeError(f"Unmatched slot {pname} shape={list(shape)}")

    if model_kind == "dit_chunk":
        expected_slots = layer_count * (22 if quant == "w4a8_g128" else 16)
        if len(slots) != expected_slots:
            raise RuntimeError(f"Unexpected slot count: got={len(slots)} exp={expected_slots}")
    slots.sort(key=lambda item: item["offset"])
    return slots


def _pack_at2t_gz(out_path, buf_a, slots, meta, max_static_bytes=0):
    total_size = len(buf_a)
    slot_ranges = sorted((s["offset"], s["offset"] + s["size"]) for s in slots)
    spans = []
    cur = 0
    for s, e in slot_ranges:
        if s > cur:
            spans.append((cur, s))
        cur = max(cur, e)
    if cur < total_size:
        spans.append((cur, total_size))

    non_zero_spans = []
    for off, end in spans:
        chunk = buf_a[off:end]
        arr = np.frombuffer(chunk, dtype=np.uint8)
        nz = np.nonzero(arr != 0)[0]
        if nz.size == 0:
            continue
        breaks = np.nonzero(np.diff(nz) > 64)[0]
        starts = np.concatenate(([nz[0]], nz[breaks + 1]))
        ends = np.concatenate((nz[breaks] + 1, [nz[-1] + 1]))
        for rs, re_ in zip(starts.tolist(), ends.tolist()):
            non_zero_spans.append((off + rs, chunk[rs:re_]))

    static_bytes = sum(len(c) for _, c in non_zero_spans)
    if max_static_bytes > 0 and static_bytes >= max_static_bytes:
        raise RuntimeError(f"Uncovered static bytes too large for {out_path.name}: {static_bytes} >= {max_static_bytes}")

    meta_full = dict(meta)
    meta_full["slots"] = slots
    meta_bytes = json.dumps(meta_full, separators=(",", ":")).encode("utf-8")

    payload = bytearray()
    payload.extend(b"AT2T")
    payload.extend(struct.pack("<IQI", 1, total_size, len(non_zero_spans)))
    for off, chunk in non_zero_spans:
        payload.extend(struct.pack("<QQ", off, len(chunk)))
        payload.extend(chunk)
    payload.extend(struct.pack("<I", len(meta_bytes)))
    payload.extend(meta_bytes)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with gzip.open(tmp, "wb", compresslevel=6) as gz:
        gz.write(payload)
    tmp.replace(out_path)
    gz_size = out_path.stat().st_size
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"[pack] {out_path.name} pte={total_size / (1024 * 1024):.2f}MB gz={gz_size / (1024 * 1024):.2f}MB static={static_bytes}B slots={len(slots)}", flush=True)
    return {
        "file": out_path.name,
        "gz_bytes": gz_size,
        "expected_pte_bytes": total_size,
        "slot_count": len(slots),
        "sha256": sha,
    }


def build_template(name, model_kind, build_fn, inputs, quant, dynamic_shapes=None, layer_count=0, out_dir=OUT_DIR):
    out_path = out_dir / f"{name}.at2t.gz"
    seed_a = 1001
    ma = build_fn().eval()
    shapes = {pname: tuple(p.shape) for pname, p in ma.named_parameters()}
    param_meta = []
    if quant in ("int4_wo_g128", "w4a8_g128"):
        for mod_name, mod in ma.named_modules():
            if isinstance(mod, nn.Linear):
                pname = f"{mod_name}.weight" if mod_name else "weight"
                is_q = _should_quant_linear(mod, mod_name)
                param_meta.append((pname, shapes[pname], is_q))
                if mod.bias is not None:
                    bname = f"{mod_name}.bias" if mod_name else "bias"
                    param_meta.append((bname, shapes[bname], False))
        seen = {p for p, _, _ in param_meta}
        for pname, sh in shapes.items():
            if pname not in seen:
                param_meta.append((pname, sh, False))
    else:
        for pname, sh in shapes.items():
            param_meta.append((pname, sh, False))
    del shapes

    _fill_model_params_(ma, seed_a)
    if quant in ("int4_wo_g128", "w4a8_g128"):
        _apply_quant(ma, quant)
    buf_a = _export_buf(f"{name}_A", ma, inputs, dynamic_shapes=dynamic_shapes)
    del ma
    gc.collect()

    slots = _discover_slots_single(model_kind, param_meta, seed_a, buf_a, quant, layer_count)
    meta = {
        "model_kind": model_kind,
        "quant": quant,
        "width": 0,
        "height": 0,
        "text_len": int(TEXT_LEN),
        "layer_count": int(layer_count),
    }
    entry = _pack_at2t_gz(out_path, buf_a, slots, meta, max_static_bytes=12 * 1024 * 1024)
    entry.update(meta)
    del buf_a
    gc.collect()
    return entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quants", nargs="+", default=list(QUANTS))
    ap.add_argument("--tiers", nargs="+", default=["fhd", "2k"])
    ap.add_argument("--skip-head", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    idx_path = OUT_DIR / "templates_index.json"
    index = json.loads(idx_path.read_text(encoding="utf-8"))
    templates = index.setdefault("templates", {})

    def save_index():
        existing_tiers = {t["id"]: t for t in index.get("tiers", [])}
        for t_id, hw_c, s_c, q_c in HIRES_TIERS:
            if t_id in args.tiers:
                existing_tiers[t_id] = {"id": t_id, "hw_cap": hw_c, "s_cap": s_c, "q_chunk": q_c}
        order = ["512", "768", "1024", "fhd", "2k"]
        index["tiers"] = [existing_tiers[k] for k in order if k in existing_tiers]
        index["version"] = "3.1.1"
        index["template_version"] = "3.1.1"
        idx_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")

    if not args.skip_head:
        hw_dim = torch.export.Dim("hw", min=64, max=16384)
        templates["moss_head_dyn_fp32"] = build_template(
            "moss_head_dyn_fp32",
            "moss_head",
            lambda: MossDiTHead(),
            (torch.randn(1, 256, 3072, dtype=torch.float32), torch.randn(1, 2, 3072, dtype=torch.float32)),
            "fp32",
            dynamic_shapes=({1: hw_dim}, None),
            layer_count=0,
        )
        save_index()

    tier_map = {t[0]: t for t in HIRES_TIERS}
    for tid in args.tiers:
        if tid not in tier_map:
            raise SystemExit(f"Unknown tier: {tid}")
        _, hw_cap, s_cap, q_chunk = tier_map[tid]
        inputs = (
            torch.randn(1, s_cap, 3072, dtype=torch.float32),
            torch.randn(1, s_cap, 128, dtype=torch.float32),
            torch.randn(1, 6, 3072, dtype=torch.float32),
            torch.ones(1, 1, 1, s_cap, dtype=torch.bool),
        )
        for quant in args.quants:
            for cnt in (1, 8, 11):
                name = f"moss_c{cnt}_t{tid}_{quant}"
                out_p = OUT_DIR / f"{name}.at2t.gz"
                if args.skip_existing and out_p.is_file() and name in templates:
                    print(f"[skip] {name}", flush=True)
                    continue
                templates[name] = build_template(
                    name,
                    "dit_chunk",
                    lambda c=cnt, qc=q_chunk: MossDiTChunkQ(c, qc),
                    inputs,
                    quant,
                    dynamic_shapes=None,
                    layer_count=cnt,
                )
                save_index()

    save_index()
    print(f"[done] updated {idx_path} with {len(templates)} templates", flush=True)


if __name__ == "__main__":
    main()
