import argparse
import gc
import gzip
import hashlib
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "executorch"))
import experiment
import export_moss_vk as emv
import moss_full_models as mf
from models import MossRMSNorm, moss_rotate, moss_situ

OUT_DIR = ROOT / "research" / "executorch" / "t2i_apk" / "assets" / "templates"
TEXT_LEN = 128

TIERS = [
    ("512", 1024, 1152, 256),
    ("768", 2304, 2432, 256),
    ("1024", 4096, 4224, 192),
]

QUANTS = ("int4_wo_g128", "w4a8_g128")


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


class Qwen35GDNLayer128(mf.Qwen35GDNLayer):
    def __init__(self, static_seq=TEXT_LEN):
        super().__init__(static_seq=static_seq)

    def forward(self, x):
        b, s, _ = x.shape
        h = self.input_layernorm(x)
        qkv = self.in_proj_qkv(h).transpose(1, 2)
        z = self.in_proj_z(h).reshape(b, s, self.nv, self.dv)
        bv = self.in_proj_b(h)
        av = self.in_proj_a(h)
        qkv = F.silu(self.conv1d(qkv)[:, :, :s]).transpose(1, 2)
        q, k, v = torch.split(qkv, [self.key_dim, self.key_dim, self.val_dim], dim=-1)
        q = q.reshape(b, s, self.nk, self.dk)
        k = k.reshape(b, s, self.nk, self.dk)
        v = v.reshape(b, s, self.nv, self.dv)
        beta = torch.sigmoid(bv)
        sp_in = av + self.dt_bias
        e_val = torch.exp(-sp_in.abs())
        u_val = e_val / (2.0 + e_val)
        u2 = u_val * u_val
        sp = F.relu(sp_in) + 2.0 * u_val * (1.0 + u2 * (1.0 / 3.0 + u2 * (1.0 / 5.0 + u2 * (1.0 / 7.0 + u2 * (1.0 / 9.0)))))
        g = -self.A_log.exp() * sp
        core = mf.qwen35_delta_rule_single_chunk(q, k, v, g, beta, s, self._gdn_tril, self._gdn_strict_tril, self._gdn_eye, self._gdn_tril_t)
        core = self.norm(core.reshape(-1, self.dv), z.reshape(-1, self.dv)).reshape(b, s, -1)
        x = x + self.out_proj(core)
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen35Chunk128(nn.Module):
    def __init__(self, layer_indices, text_len=TEXT_LEN, add_final_norm=False):
        super().__init__()
        mods = []
        for idx in layer_indices:
            if (idx + 1) % 4 == 0:
                mods.append(emv.Qwen35AttnWrapped(text_len))
            else:
                mods.append(Qwen35GDNLayer128(static_seq=text_len))
        self.layers = nn.ModuleList(mods)
        self.final_norm = mf.Qwen35RMSNormZero(4096, eps=1e-6) if add_final_norm else None

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        if self.final_norm is not None:
            x = self.final_norm(x)
        return x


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
        scale_stride,
        sum_stride,
    )


def _pad4_bytes_f32(t):
    arr = t.detach().cpu().float().contiguous().numpy().astype(np.float32).ravel()
    rem = arr.size % 4
    if rem:
        arr = np.concatenate([arr, np.zeros(4 - rem, dtype=np.float32)])
    return arr.astype("<f4").tobytes()


def _clamp_f16_bytes(t, pad4=False):
    arr = t.detach().cpu().float().contiguous().numpy().astype(np.float32).ravel()
    finite = np.isfinite(arr)
    arr = arr.copy()
    arr[finite] = np.clip(arr[finite], -65504.0, 65504.0)
    if pad4:
        rem = arr.size % 4
        if rem:
            arr = np.concatenate([arr, np.zeros(4 - rem, dtype=np.float32)])
    return arr.astype("<f2").tobytes()


def _export_buf(name, model, inputs, dynamic_shapes=None, compile_options=None):
    from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner
    from executorch.exir import to_edge_transform_and_lower

    t0 = time.time()
    ep = torch.export.export(model, inputs, dynamic_shapes=dynamic_shapes)
    gm = ep.module()
    if experiment.rewrite_aten_gm(gm):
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


def _param_tensor(name, shape, base_seed):
    digest = hashlib.blake2b(f"{base_seed}:{name}".encode("utf-8"), digest_size=8).digest()
    seed = int.from_bytes(digest, "little") & 0x7FFFFFFFFFFFFFFF
    g = torch.Generator().manual_seed(seed)
    if name.endswith("A_log"):
        return (torch.randn(shape, generator=g, dtype=torch.float32) * 0.25 - (0.5 if base_seed % 2 else 1.2)).contiguous()
    if len(shape) >= 2:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * 0.17 + (0.011 if base_seed % 2 else -0.013)).contiguous()
    return (torch.randn(shape, generator=g, dtype=torch.float32) * 0.13 + (0.19 if base_seed % 2 else -0.17)).contiguous()


def _fill_model_params_(model, base_seed):
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(_param_tensor(name, tuple(p.shape), base_seed))


def _diff_intervals(buf_a, buf_b):
    n = len(buf_a)
    out = []
    block = 16 * 1024 * 1024
    for base in range(0, n, block):
        end = min(base + block, n)
        a = np.frombuffer(buf_a, dtype=np.uint8, count=end - base, offset=base)
        b = np.frombuffer(buf_b, dtype=np.uint8, count=end - base, offset=base)
        diff = np.nonzero(a != b)[0]
        if diff.size == 0:
            continue
        breaks = np.nonzero(np.diff(diff) > 1)[0]
        starts = base + np.concatenate(([diff[0]], diff[breaks + 1]))
        ends = base + np.concatenate((diff[breaks] + 1, [diff[-1] + 1]))
        for s, e in zip(starts.tolist(), ends.tolist()):
            if out and out[-1][1] == s:
                out[-1] = (out[-1][0], e)
            else:
                out.append((s, e))
    return out


def _find_all_slots(buf_a, buf_b, bytes_a, bytes_b, limit=8):
    if not bytes_a or bytes_a == bytes_b:
        return []
    n = len(bytes_a)
    anchor_len = min(n, 64)
    anchor = bytes_a[:anchor_len]
    anchor_b = bytes_b[:anchor_len]
    pos = buf_a.find(anchor, 0)
    hits = []
    while pos >= 0:
        if pos + n <= len(buf_a) and buf_b[pos : pos + anchor_len] == anchor_b:
            if n == anchor_len or (buf_a[pos : pos + n] == bytes_a and buf_b[pos : pos + n] == bytes_b):
                hits.append(pos)
                if len(hits) > limit:
                    break
        pos = buf_a.find(anchor, pos + 1)
    return hits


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
    if model_kind == "qwen35_te":
        parts = param_name.split(".")
        if parts[0] == "layers":
            li = int(parts[1])
            rest = ".".join(parts[2:])
            if rest.startswith("layer."):
                sub = rest[len("layer.") :]
                if sub.startswith(("q_proj.", "k_proj.", "v_proj.", "o_proj.", "q_norm.", "k_norm.")):
                    return (f"layers.{{L}}.self_attn.{sub}", "", li, 0, 0)
                return (f"layers.{{L}}.{sub}", "", li, 0, 0)
            if rest.startswith(("in_proj_qkv.", "in_proj_z.", "in_proj_b.", "in_proj_a.", "conv1d.", "norm.", "out_proj.")) or rest in ("dt_bias", "A_log"):
                return (f"layers.{{L}}.linear_attn.{rest}", "", li, 0, 0)
            return (f"layers.{{L}}.{rest}", "", li, 0, 0)
        if param_name.startswith("final_norm."):
            return (param_name.replace("final_norm.", "norm."), "", -1, 0, 0)
    if model_kind == "flux2_vae":
        if param_name.startswith("vae."):
            return (param_name[4:], "", -1, 0, 0)
    return (param_name, "", -1, 0, 0)


_HEX_BYTES = frozenset(b"0123456789abcdef")


def _is_hex64(chunk):
    return len(chunk) == 64 and all(b in _HEX_BYTES for b in chunk)


def _discover_slots(model_kind, param_meta, seed_a, seed_b, buf_a, buf_b, quant, force_fp16):
    slots = []
    covered = np.zeros(len(buf_a), dtype=bool)
    quant_names = {n for n, _, is_q in param_meta if is_q}
    for pname, shape, is_q in param_meta:
        ta = _param_tensor(pname, shape, seed_a)
        tb = _param_tensor(pname, shape, seed_b)
        src_key, alt_key, layer_off, slice_start, slice_len = _map_param_name(model_kind, pname)
        out_dim = int(ta.shape[0]) if ta.ndim >= 1 else 1
        in_dim = int(ta.shape[1]) if ta.ndim >= 2 else 1

        if is_q and quant in ("int4_wo_g128", "w4a8_g128"):
            pa, sa, ma, od, id_, sc_st, sm_st = _quantize_q4_bytes(ta)
            pb, sb, mb, _, _, _, _ = _quantize_q4_bytes(tb)
            del ta, tb
            q_items = [("q4_packed", pa, pb, 0), ("q4_scales", sa, sb, 4)]
            if quant == "w4a8_g128":
                q_items.append(("q4_sums", ma, mb, 8))
            for tr, ba, bb, pad_to in q_items:
                hits = _find_all_slots(buf_a, buf_b, ba, bb)
                if not hits:
                    raise RuntimeError(f"Unmatched quantized slot {pname} ({tr}) len={len(ba)}")
                if len(hits) != 1:
                    raise RuntimeError(f"Ambiguous quantized slot {pname} ({tr}) hits={len(hits)}")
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
            del pa, sa, ma, pb, sb, mb, q_items
            continue

        candidates = []
        if force_fp16:
            candidates.append(("f16_raw", _clamp_f16_bytes(ta, False), _clamp_f16_bytes(tb, False), 0))
            candidates.append(("f16_pad4", _clamp_f16_bytes(ta, True), _clamp_f16_bytes(tb, True), 4))
            candidates.append(("f16_plus1_raw", _clamp_f16_bytes(ta + 1.0, False), _clamp_f16_bytes(tb + 1.0, False), 0))
        else:
            if pname.endswith("A_log"):
                candidates.append(("neg_exp_f32", (-ta.float().exp()).numpy().astype("<f4").tobytes(), (-tb.float().exp()).numpy().astype("<f4").tobytes(), 0))
            candidates.append(("f32_raw", ta.float().contiguous().numpy().astype("<f4").tobytes(), tb.float().contiguous().numpy().astype("<f4").tobytes(), 0))
            candidates.append(("f32_plus1_raw", (ta.float() + 1.0).contiguous().numpy().astype("<f4").tobytes(), (tb.float() + 1.0).contiguous().numpy().astype("<f4").tobytes(), 0))
            candidates.append(("f32_pad4", _pad4_bytes_f32(ta), _pad4_bytes_f32(tb), 4))
            candidates.append(("f16_raw", _clamp_f16_bytes(ta, False), _clamp_f16_bytes(tb, False), 0))
        raw_f32_len = int(ta.numel()) * 4
        del ta, tb

        matched = False
        for tr, ba, bb, pad_to in candidates:
            if tr.endswith("_pad4") and len(ba) == raw_f32_len and not force_fp16:
                continue
            hits = _find_all_slots(buf_a, buf_b, ba, bb)
            if hits:
                if len(hits) > 4:
                    raise RuntimeError(f"Too many duplicate slots for {pname} ({tr}) hits={len(hits)}")
                for off in hits:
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
        del candidates
        if not matched:
            raise RuntimeError(f"Unmatched param {pname} shape={list(shape)} force_fp16={force_fp16} is_q={pname in quant_names}")

    print(f"[slots] matched {len(slots)} slots, checking diffs...", flush=True)
    key_tag = b"\x40\x00\x00\x00"
    n_buf = len(buf_a)
    pos = buf_a.find(key_tag, 0)
    while pos >= 0:
        s0 = pos + 4
        e0 = s0 + 64
        if e0 <= n_buf and _is_hex64(buf_a[s0:e0]) and _is_hex64(buf_b[s0:e0]):
            covered[s0:e0] = True
            pos = buf_a.find(key_tag, e0)
        else:
            pos = buf_a.find(key_tag, pos + 1)

    diffs = _diff_intervals(buf_a, buf_b)
    unmapped = []
    for s, e in diffs:
        if not covered[s:e].all():
            bad_idx = np.nonzero(~covered[s:e])[0]
            first_bad = s + int(bad_idx[0])
            last_bad = s + int(bad_idx[-1]) + 1
            unmapped.append((first_bad, last_bad, last_bad - first_bad))
    if unmapped:
        total_bad = sum(x[2] for x in unmapped)
        raise RuntimeError(f"Unmapped differing bytes ({total_bad} total, {len(unmapped)} spans): first={unmapped[:5]}")

    slots.sort(key=lambda item: item["offset"])
    return slots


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


def _discover_slots_single(model_kind, param_meta, seed_a, buf_a, quant, force_fp16, layer_count):
    slots = []
    covered = np.zeros(len(buf_a), dtype=bool)
    quant_names = {n for n, _, is_q in param_meta if is_q}
    for pname, shape, is_q in param_meta:
        ta = _param_tensor(pname, shape, seed_a)
        src_key, alt_key, layer_off, slice_start, slice_len = _map_param_name(model_kind, pname)
        out_dim = int(ta.shape[0]) if ta.ndim >= 1 else 1
        in_dim = int(ta.shape[1]) if ta.ndim >= 2 else 1

        if is_q and quant in ("int4_wo_g128", "w4a8_g128"):
            pa, sa, ma, od, id_, _, _ = _quantize_q4_bytes(ta)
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
            del pa, sa, ma, q_items
            continue

        candidates = []
        if force_fp16:
            candidates.append(("f16_raw", _clamp_f16_bytes(ta, False), 0))
            candidates.append(("f16_pad4", _clamp_f16_bytes(ta, True), 4))
            candidates.append(("f16_plus1_raw", _clamp_f16_bytes(ta + 1.0, False), 0))
        else:
            candidates.append(("f32_raw", ta.float().contiguous().numpy().astype("<f4").tobytes(), 0))
            candidates.append(("f32_plus1_raw", (ta.float() + 1.0).contiguous().numpy().astype("<f4").tobytes(), 0))
            candidates.append(("f32_pad4", _pad4_bytes_f32(ta), 4))
            candidates.append(("f16_raw", _clamp_f16_bytes(ta, False), 0))
        raw_f32_len = int(ta.numel()) * 4
        del ta

        matched = False
        for tr, ba, pad_to in candidates:
            if tr.endswith("_pad4") and len(ba) == raw_f32_len and not force_fp16:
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
            if len(hits) > 1:
                raise RuntimeError(f"Ambiguous single-export slot {pname} ({tr}) hits={len(hits)}")
        del candidates
        if not matched:
            raise RuntimeError(f"Unmatched single-export param {pname} shape={list(shape)} is_q={pname in quant_names}")

    expected_slots = layer_count * (22 if quant == "w4a8_g128" else 16)
    if len(slots) != expected_slots:
        raise RuntimeError(f"Unexpected slot count: got={len(slots)} exp={expected_slots}")
    print(f"[slots] single-export matched {len(slots)}/{expected_slots} slots", flush=True)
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
    print(f"[pack] {out_path.name} pte={total_size / (1024 * 1024):.2f}MB gz={gz_size / (1024 * 1024):.2f}MB static={static_bytes}B slots={len(slots)} spans={len(non_zero_spans)}", flush=True)
    return {
        "file": out_path.name,
        "gz_bytes": gz_size,
        "expected_pte_bytes": total_size,
        "slot_count": len(slots),
        "sha256": sha,
    }


def _build_template(name, model_kind, build_fn, inputs, quant, dynamic_shapes=None, compile_options=None, force_fp16=False, width=0, height=0, text_len=TEXT_LEN, layer_count=0, out_dir=OUT_DIR):
    out_path = out_dir / f"{name}.at2t.gz"
    seed_a = 1001
    seed_b = 2002
    single_mode = model_kind == "dit_chunk" and layer_count >= 8
    ma = build_fn().eval()
    shapes = {pname: tuple(p.shape) for pname, p in ma.named_parameters()}
    param_meta = []
    if quant in ("int4_wo_g128", "w4a8_g128"):
        for mod_name, mod in ma.named_modules():
            if isinstance(mod, nn.Linear):
                pname = f"{mod_name}.weight" if mod_name else "weight"
                is_q = emv._should_quant_linear(mod, mod_name)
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
        emv._apply_quant(ma, quant)
    buf_a = _export_buf(f"{name}_A", ma, inputs, dynamic_shapes=dynamic_shapes, compile_options=compile_options)
    del ma
    gc.collect()

    if single_mode:
        slots = _discover_slots_single(model_kind, param_meta, seed_a, buf_a, quant, force_fp16, layer_count)
        max_static = 2 * 1024 * 1024
    else:
        mb = build_fn().eval()
        _fill_model_params_(mb, seed_b)
        if quant in ("int4_wo_g128", "w4a8_g128"):
            emv._apply_quant(mb, quant)
        buf_b = _export_buf(f"{name}_B", mb, inputs, dynamic_shapes=dynamic_shapes, compile_options=compile_options)
        del mb
        gc.collect()

        if len(buf_a) != len(buf_b):
            raise RuntimeError(f"Size mismatch for {name}: A={len(buf_a)} B={len(buf_b)}")

        slots = _discover_slots(model_kind, param_meta, seed_a, seed_b, buf_a, buf_b, quant, force_fp16)
        del buf_b
        gc.collect()
        max_static = 0

    meta = {
        "model_kind": model_kind,
        "quant": quant,
        "width": int(width),
        "height": int(height),
        "text_len": int(text_len),
        "layer_count": int(layer_count),
    }
    entry = _pack_at2t_gz(out_path, buf_a, slots, meta, max_static_bytes=max_static)
    entry.update(meta)
    del buf_a
    gc.collect()
    return entry


def _spec_list():
    specs = []
    specs.append({
        "name": "flux2_vae_t256_fp16",
        "kind": "flux2_vae",
        "quant": "fp16",
        "force_fp16": True,
        "layer_count": 0,
        "width": 256,
        "height": 256,
        "text_len": 0,
        "compile_options": {"force_fp16": True, "small_texture_limits": True},
        "build": lambda: emv.Flux2VaeTileWrapper(mf.Flux2VAEDecoderSmall()),
        "inputs": (torch.randn(1, 32, 32, 32, dtype=torch.float32),),
        "dynamic_shapes": None,
    })

    hw_dim = torch.export.Dim("hw", min=64, max=4224)
    specs.append({
        "name": "moss_head_dyn_fp32",
        "kind": "moss_head",
        "quant": "fp32",
        "force_fp16": False,
        "layer_count": 0,
        "width": 0,
        "height": 0,
        "text_len": TEXT_LEN,
        "compile_options": None,
        "build": lambda: mf.MossDiTHead(),
        "inputs": (torch.randn(1, 256, 3072, dtype=torch.float32), torch.randn(1, 2, 3072, dtype=torch.float32)),
        "dynamic_shapes": ({1: hw_dim}, None),
    })

    hlat_dim = torch.export.Dim("hlat", min=8, max=128)
    wlat_dim = torch.export.Dim("wlat", min=8, max=128)
    for quant in QUANTS:
        specs.append({
            "name": f"qwen35_c4_{quant}",
            "kind": "qwen35_te",
            "quant": quant,
            "force_fp16": False,
            "layer_count": 4,
            "width": 0,
            "height": 0,
            "text_len": TEXT_LEN,
            "compile_options": None,
            "build": lambda: Qwen35Chunk128([0, 1, 2, 3], TEXT_LEN, add_final_norm=False),
            "inputs": (torch.randn(1, TEXT_LEN, 4096, dtype=torch.float32),),
            "dynamic_shapes": None,
        })
        specs.append({
            "name": f"qwen35_c4_last_{quant}",
            "kind": "qwen35_te",
            "quant": quant,
            "force_fp16": False,
            "layer_count": 4,
            "width": 0,
            "height": 0,
            "text_len": TEXT_LEN,
            "compile_options": None,
            "build": lambda: Qwen35Chunk128([28, 29, 30, 31], TEXT_LEN, add_final_norm=True),
            "inputs": (torch.randn(1, TEXT_LEN, 4096, dtype=torch.float32),),
            "dynamic_shapes": None,
        })
        specs.append({
            "name": f"moss_stem_dyn_{quant}",
            "kind": "moss_stem",
            "quant": quant,
            "force_fp16": False,
            "layer_count": 0,
            "width": 0,
            "height": 0,
            "text_len": TEXT_LEN,
            "compile_options": None,
            "build": lambda: emv.MossDiTStemMasked(),
            "inputs": (
                torch.randn(1, 128, 16, 16, dtype=torch.float32),
                torch.tensor([500.0], dtype=torch.float32),
                torch.randn(1, TEXT_LEN, 4096, dtype=torch.float32),
                torch.randn(1, TEXT_LEN, 128, dtype=torch.float32),
                torch.ones(1, 1, 1, TEXT_LEN, dtype=torch.bool),
            ),
            "dynamic_shapes": ({2: hlat_dim, 3: wlat_dim}, None, None, None, None),
        })
        for tier, hw_cap, s_cap, qc in TIERS:
            for cnt in (1, 8, 11):
                specs.append({
                    "name": f"moss_c{cnt}_t{tier}_{quant}",
                    "kind": "dit_chunk",
                    "quant": quant,
                    "force_fp16": False,
                    "layer_count": cnt,
                    "width": hw_cap,
                    "height": s_cap,
                    "text_len": TEXT_LEN,
                    "q_chunk": qc,
                    "tier": tier,
                    "compile_options": None,
                    "build": (lambda c=cnt, q=qc: MossDiTChunkQ(c, q)),
                    "inputs": (
                        torch.randn(1, s_cap, 3072, dtype=torch.float32),
                        torch.randn(1, s_cap, 128, dtype=torch.float32),
                        torch.randn(1, 6, 3072, dtype=torch.float32),
                        torch.ones(1, 1, 1, s_cap, dtype=torch.bool),
                    ),
                    "dynamic_shapes": None,
                })
    return specs


def _write_index(out_dir, entries):
    idx = {
        "schema": "at2i-vk-templates/1",
        "version": "0.5.0",
        "text_len": TEXT_LEN,
        "tiers": [
            {"id": t, "label": lbl, "hw_cap": hw_cap, "s_cap": s_cap, "q_chunk": qc}
            for (t, hw_cap, s_cap, qc), lbl in zip(
                TIERS,
                ("512 快速", "768 均衡", "1K 高清"),
            )
        ],
        "quants": list(QUANTS),
        "templates": entries,
    }
    (out_dir / "templates_index.json").write_text(json.dumps(idx, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    parser.add_argument("--only", default="")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    idx_path = out_dir / "templates_index.json"
    existing = {}
    if args.resume and idx_path.is_file():
        old = json.loads(idx_path.read_text(encoding="utf-8"))
        existing = dict(old.get("templates") or {})

    only_set = {x.strip() for x in args.only.split(",") if x.strip()}
    specs = _spec_list()
    entries = dict(existing)

    for sp in specs:
        name = sp["name"]
        if only_set and name not in only_set:
            continue
        out_path = out_dir / f"{name}.at2t.gz"
        if args.resume and name in entries and out_path.is_file():
            print(f"[skip] {name}", flush=True)
            continue
        entry = _build_template(
            name=name,
            model_kind=sp["kind"],
            build_fn=sp["build"],
            inputs=sp["inputs"],
            quant=sp["quant"],
            dynamic_shapes=sp["dynamic_shapes"],
            compile_options=sp["compile_options"],
            force_fp16=sp["force_fp16"],
            width=sp["width"],
            height=sp["height"],
            text_len=sp["text_len"],
            layer_count=sp["layer_count"],
            out_dir=out_dir,
        )
        entries[name] = entry
        _write_index(out_dir, entries)

    _write_index(out_dir, entries)
    total_gz = sum(p.stat().st_size for p in out_dir.glob("*.at2t.gz"))
    print(f"TEMPLATES_DONE count={len(entries)} total_gz_mb={total_gz / (1024 * 1024):.2f}", flush=True)


if __name__ == "__main__":
    main()
