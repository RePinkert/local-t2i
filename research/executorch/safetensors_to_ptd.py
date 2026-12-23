import argparse
import copy
import gc
import json
import math
import struct
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "executorch"))

DTYPE_BYTES = {
    "F64": 8,
    "F32": 4,
    "I64": 8,
    "I32": 4,
    "BF16": 2,
    "F16": 2,
    "I16": 2,
    "U16": 2,
    "I8": 1,
    "U8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "BOOL": 1,
}

KNOWN_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "")
BLOCK_MARKERS = (("moss", "layers."), ("krea2_comfy", "blocks."), ("krea2_diffusers", "transformer_blocks."))
_HAD_CACHE = {}


def _is_url(src):
    return src.startswith("http://") or src.startswith("https://")


def _http_range(url, start, end, timeout=180, retries=3):
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status not in (200, 206):
                    raise RuntimeError(f"HTTP {resp.status} for {url}")
                data = resp.read()
                if resp.status == 200 and start > 0:
                    return data[start : end + 1]
                expected = end - start + 1
                if len(data) != expected:
                    raise RuntimeError(f"short read: got {len(data)} expected {expected}")
                return data
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
    raise last_err


def _read_range(src, start, end):
    if start > end:
        return b""
    if not _is_url(src):
        with open(src, "rb") as fh:
            fh.seek(start)
            data = fh.read(end - start + 1)
        expected = end - start + 1
        if len(data) != expected:
            raise RuntimeError(f"short file read: got {len(data)} expected {expected}")
        return data
    chunk_size = 16 * 1024 * 1024
    total = end - start + 1
    if total <= chunk_size:
        return _http_range(src, start, end)
    buf = bytearray()
    pos = start
    while pos <= end:
        chunk_end = min(pos + chunk_size - 1, end)
        buf.extend(_http_range(src, pos, chunk_end))
        pos = chunk_end + 1
    return bytes(buf)


def read_safetensors_header(src):
    raw_len = _read_range(src, 0, 7)
    hdr_len = struct.unpack("<Q", raw_len)[0]
    raw_hdr = _read_range(src, 8, 8 + hdr_len - 1)
    header = json.loads(raw_hdr.decode("utf-8"))
    return header, 8 + hdr_len


def _detect_arch_and_prefix(keys):
    if any("lora_down" in k or "lora_up" in k or "lora_A" in k or "lora_B" in k for k in keys):
        for pfx in KNOWN_PREFIXES:
            if any(k.startswith(f"{pfx}layers.") for k in keys):
                return "lora", pfx
        if any(k.startswith("lora_unet_") for k in keys):
            return "lora", "lora_unet_"
        return "lora", ""
    for arch, marker in BLOCK_MARKERS:
        for pfx in KNOWN_PREFIXES:
            if any(k.startswith(f"{pfx}{marker}0.") for k in keys):
                return arch, pfx
    for arch, marker in BLOCK_MARKERS:
        for pfx in KNOWN_PREFIXES:
            if any(k.startswith(f"{pfx}{marker}") for k in keys):
                return arch, pfx
    return "unknown", ""


def _parse_json_str(val):
    if isinstance(val, dict):
        return val
    if isinstance(val, str):
        try:
            return json.loads(val)
        except Exception:
            return None
    return None


def _decode_u8_json(src, info, data_base):
    s, e = info["data_offsets"]
    if e <= s:
        return None
    raw = _read_range(src, data_base + s, data_base + e - 1)
    return _parse_json_str(raw.decode("utf-8", errors="replace"))


def _build_regular_hadamard(size):
    import torch

    if size in _HAD_CACHE:
        return _HAD_CACHE[size]
    if size < 4 or (size & (size - 1)) != 0 or math.log(size, 4) % 1 != 0:
        raise ValueError(f"Regular Hadamard group size must be a power of 4, got {size}")
    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=torch.float32,
    )
    h = h4
    cur = 4
    while cur < size:
        h = torch.kron(h, h4)
        cur *= 4
    h_norm = h / math.sqrt(float(size))
    _HAD_CACHE[size] = h_norm
    return h_norm


def _inverse_convrot(weight, group_size):
    import torch

    out_f, in_f = weight.shape
    if in_f % group_size != 0:
        raise ValueError(f"in_features {in_f} not divisible by convrot_groupsize {group_size}")
    h = _build_regular_hadamard(group_size)
    n_groups = in_f // group_size
    w_rot = weight.float().reshape(out_f, n_groups, group_size)
    return torch.matmul(w_rot, h).reshape(out_f, in_f).contiguous()


def inspect_quant_metadata(src, header, data_base):
    meta = header.get("__metadata__") or {}
    qmeta = _parse_json_str(meta.get("_quantization_metadata"))
    tensor_keys = [k for k in header if k != "__metadata__"]
    arch, prefix = _detect_arch_and_prefix(tensor_keys)
    marker = next((m for a, m in BLOCK_MARKERS if a == arch), "layers.")
    dtype_counts = {}
    layer_ids = set()
    comfy_quant_keys = []
    top_prefixes = {}
    has_qdata = False
    has_weight_scale = False
    has_scale_2 = False
    for k in tensor_keys:
        top = k.split(".")[0]
        top_prefixes[top] = top_prefixes.get(top, 0) + 1
        dt = header[k]["dtype"]
        dtype_counts[dt] = dtype_counts.get(dt, 0) + 1
        if k.endswith(".comfy_quant"):
            comfy_quant_keys.append(k)
        if k.endswith("._weight_qdata"):
            has_qdata = True
        if k.endswith(".weight_scale") or k.endswith("._weight_scale"):
            has_weight_scale = True
        if k.endswith(".weight_scale_2"):
            has_scale_2 = True
        rel = k[len(prefix) :] if prefix and k.startswith(prefix) else k
        if rel.startswith(marker):
            parts = rel[len(marker) :].split(".")
            if parts and parts[0].isdigit():
                layer_ids.add(int(parts[0]))

    quant_format = None
    convrot = False
    convrot_groupsize = None
    if isinstance(qmeta, dict):
        if "layers" in qmeta and isinstance(qmeta["layers"], dict) and qmeta["layers"]:
            for lcfg in qmeta["layers"].values():
                if not isinstance(lcfg, dict):
                    continue
                if quant_format is None and lcfg.get("format"):
                    quant_format = lcfg.get("format")
                if lcfg.get("convrot"):
                    convrot = True
                    convrot_groupsize = lcfg.get("convrot_groupsize", convrot_groupsize)
        if quant_format is None and "format" in qmeta:
            quant_format = qmeta.get("format")
        if qmeta.get("convrot"):
            convrot = True
            convrot_groupsize = qmeta.get("convrot_groupsize", convrot_groupsize)

    sample_comfy_quant = None
    if comfy_quant_keys:
        sample_key = sorted(comfy_quant_keys)[0]
        sample_comfy_quant = {
            "key": sample_key,
            "value": _decode_u8_json(src, header[sample_key], data_base),
        }
        val = sample_comfy_quant["value"]
        if isinstance(val, dict):
            if quant_format is None:
                quant_format = val.get("format")
            if val.get("convrot"):
                convrot = True
                convrot_groupsize = val.get("convrot_groupsize", convrot_groupsize)

    torchao_types = sorted({
        obj["_type"]
        for v in meta.values()
        for obj in [_parse_json_str(v)]
        if isinstance(obj, dict) and obj.get("_type") in ("Int8Tensor", "Float8Tensor")
    })
    if quant_format is None:
        if has_scale_2:
            quant_format = "nvfp4"
        elif dtype_counts.get("F8_E4M3", 0) > 0 and dtype_counts.get("U8", 0) > 0 and has_weight_scale:
            quant_format = "mxfp8"
        elif dtype_counts.get("F8_E4M3", 0) > 0:
            quant_format = "float8_e4m3fn" if has_weight_scale else "float8_e4m3fn_unscaled"
        elif torchao_types:
            quant_format = f"torchao_{torchao_types[0]}"

    qkv_layout = "unknown"
    if arch == "moss":
        if f"{prefix}layers.0.proj.qkv.weight" in header:
            qkv_layout = "fused"
        elif f"{prefix}layers.0.proj.q.weight" in header or f"{prefix}layers.0.proj.q._weight_qdata" in header:
            qkv_layout = "separate"

    is_aio = "vae" in top_prefixes and ("text_encoders" in top_prefixes or "text_encoder" in top_prefixes)
    unmarked_convrot_risk = bool(
        "torchao_Int8Tensor" == quant_format
        and not convrot
        and "convrot" in src.lower()
    )

    sample_layer0 = {}
    l0_pfx = f"{prefix}{marker}0."
    for k in sorted(tensor_keys):
        if k.startswith(l0_pfx):
            sample_layer0[k] = {"dtype": header[k]["dtype"], "shape": header[k]["shape"]}

    return {
        "source": src,
        "arch": arch,
        "prefix": prefix,
        "qkv_layout": qkv_layout,
        "is_aio": is_aio,
        "top_prefixes": top_prefixes,
        "has_torchao_qdata": has_qdata,
        "torchao_types": torchao_types,
        "has_weight_scale": has_weight_scale,
        "unmarked_convrot_risk": unmarked_convrot_risk,
        "tensor_count": len(tensor_keys),
        "layer_count": len(layer_ids),
        "dtype_counts": dtype_counts,
        "quant_format": quant_format,
        "convrot": convrot,
        "convrot_groupsize": convrot_groupsize,
        "comfy_quant_count": len(comfy_quant_keys),
        "sample_comfy_quant": sample_comfy_quant,
        "metadata_keys": sorted(meta.keys()),
        "raw_quantization_metadata": meta.get("_quantization_metadata"),
        "sample_layer0": sample_layer0,
    }


def _torch_dtype(st_dtype):
    import torch

    table = {
        "F32": torch.float32,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "I8": torch.int8,
        "U8": torch.uint8,
        "I16": torch.int16,
        "I32": torch.int32,
        "I64": torch.int64,
        "BOOL": torch.bool,
        "F8_E4M3": torch.float8_e4m3fn,
        "F8_E5M2": torch.float8_e5m2,
    }
    if st_dtype not in table:
        raise ValueError(f"Unsupported safetensors dtype: {st_dtype}")
    return table[st_dtype]


def fetch_tensor(src, header, data_base, key):
    import torch

    info = header[key]
    st_dtype = info["dtype"]
    shape = tuple(int(d) for d in info["shape"])
    s, e = info["data_offsets"]
    raw = _read_range(src, data_base + s, data_base + e - 1) if e > s else b""
    dt = _torch_dtype(st_dtype)
    if len(raw) == 0:
        return torch.empty(shape, dtype=dt)
    return torch.frombuffer(bytearray(raw), dtype=dt).clone().reshape(shape)


def _tensor_stats(t):
    import torch

    x = t.detach().float()
    abs_x = x.abs()
    mean_abs = float(abs_x.mean().item())
    max_abs = float(abs_x.max().item())
    rms = float(x.square().mean().sqrt().item())
    flat = abs_x.reshape(-1)
    if flat.numel() > 262144:
        step = max(1, flat.numel() // 262144)
        sample = flat[::step]
    else:
        sample = flat
    p999 = float(torch.quantile(sample, 0.999).item())
    return {
        "shape": list(t.shape),
        "mean_abs": round(mean_abs, 6),
        "rms": round(rms, 6),
        "max_abs": round(max_abs, 6),
        "p999": round(p999, 6),
        "max_over_mean": round(max_abs / max(mean_abs, 1e-12), 2),
        "max_over_rms": round(max_abs / max(rms, 1e-12), 2),
        "p999_over_rms": round(p999 / max(rms, 1e-12), 2),
    }


def _layer_quant_cfg(src, header, data_base, meta, base_key):
    qkey = f"{base_key}.comfy_quant"
    if qkey in header:
        qcfg = _decode_u8_json(src, header[qkey], data_base)
        if isinstance(qcfg, dict):
            return qcfg
    qmeta = _parse_json_str(meta.get("raw_quantization_metadata"))
    if isinstance(qmeta, dict) and isinstance(qmeta.get("layers"), dict):
        if base_key in qmeta["layers"] and isinstance(qmeta["layers"][base_key], dict):
            return qmeta["layers"][base_key]
    return None


def _check_convrot_policy(meta, decode_convrot, allow_convrot):
    if meta.get("convrot") and not (decode_convrot or allow_convrot):
        gs = meta.get("convrot_groupsize")
        raise ValueError(
            f"Unsupported quantization format: {meta.get('quant_format')} "
            f"(convrot=true, convrot_groupsize={gs}). Pass --decode-convrot to apply "
            f"exact regular-Hadamard inverse rotation before dequantizing weights."
        )


def _load_dequant_weight(
    src,
    header,
    data_base,
    meta,
    base_key,
    decode_convrot=False,
    convrot_groupsize_override=None,
    allow_convrot=False,
):
    wkey = f"{base_key}.weight"
    skey = f"{base_key}.weight_scale"
    zkey = None
    is_torchao = False
    if wkey not in header and f"{base_key}._weight_qdata" in header:
        wkey = f"{base_key}._weight_qdata"
        skey = f"{base_key}._weight_scale"
        if f"{base_key}._weight_zero_point" in header:
            zkey = f"{base_key}._weight_zero_point"
        is_torchao = True

    lcfg = _layer_quant_cfg(src, header, data_base, meta, base_key)
    use_convrot = bool(lcfg.get("convrot")) if isinstance(lcfg, dict) else False
    gs = lcfg.get("convrot_groupsize") if isinstance(lcfg, dict) else None
    if convrot_groupsize_override is not None:
        use_convrot = True
        gs = int(convrot_groupsize_override)
    if use_convrot and not (decode_convrot or allow_convrot):
        raise ValueError(
            f"Unsupported layer quantization at {base_key}: convrot=true, convrot_groupsize={gs}. "
            f"Pass --decode-convrot to apply inverse rotation."
        )

    info = header[wkey]
    raw_dtype = info["dtype"]
    w = fetch_tensor(src, header, data_base, wkey)
    scale_info = None
    if raw_dtype in ("F8_E4M3", "F8_E5M2"):
        if skey not in header:
            raise ValueError(f"Missing weight_scale tensor for quantized weight {wkey}")
        sc = fetch_tensor(src, header, data_base, skey).float()
        w_out = w.float() * sc
        scale_info = {
            "dtype": header[skey]["dtype"],
            "shape": header[skey]["shape"],
            "val_mean": float(sc.mean().item()),
        }
    elif raw_dtype == "I8":
        if not (decode_convrot or allow_convrot or is_torchao):
            raise ValueError(f"Unsupported I8 weight at {wkey} without dequantization rule")
        if skey not in header:
            raise ValueError(f"Missing weight_scale tensor for I8 weight {wkey}")
        sc = fetch_tensor(src, header, data_base, skey).float()
        wf = w.float()
        if zkey is not None:
            zp = fetch_tensor(src, header, data_base, zkey).float()
            wf = wf - zp
        w_out = wf * sc
        scale_info = {
            "dtype": header[skey]["dtype"],
            "shape": header[skey]["shape"],
            "val_mean": float(sc.mean().item()),
            "torchao": is_torchao,
            "has_zero_point": zkey is not None,
        }
    else:
        w_out = w.float()

    inv_rotated = False
    if use_convrot and decode_convrot:
        w_out = _inverse_convrot(w_out, int(gs or 256))
        inv_rotated = True

    return w_out.contiguous(), {
        "raw_dtype": raw_dtype,
        "wkey": wkey,
        "scale": scale_info,
        "convrot_flag": bool(lcfg.get("convrot")) if isinstance(lcfg, dict) else False,
        "convrot_groupsize": gs,
        "inverse_rotated": inv_rotated,
    }


def _has_weight_or_qdata(header, base_key):
    return f"{base_key}.weight" in header or f"{base_key}._weight_qdata" in header


def load_moss_layer(
    src,
    layer_idx,
    decode_convrot=False,
    convrot_groupsize_override=None,
    allow_convrot=False,
    allow_unmarked_int8=False,
):
    header, data_base = read_safetensors_header(src)
    meta = inspect_quant_metadata(src, header, data_base)
    if meta["arch"] != "moss":
        raise ValueError(f"Expected MOSS layers.* layout, got arch={meta['arch']} in {src}")
    if meta.get("unmarked_convrot_risk") and not (decode_convrot and convrot_groupsize_override is not None) and not allow_unmarked_int8:
        raise ValueError(
            "Filename suggests ConvRot INT8 but safetensors metadata omits convrot flag. "
            "Pass --decode-convrot --convrot-groupsize 256 (if rotated) or --allow-unmarked-int8 (if unrotated)."
        )
    if convrot_groupsize_override is None:
        _check_convrot_policy(meta, decode_convrot, allow_convrot)

    pfx = meta["prefix"]
    lpfx = f"{pfx}layers.{layer_idx}"
    common_req = ("norm1", "norm2", "q_norm", "k_norm", "proj.o", "proj.ffn_up_gate", "proj.ffn_down")
    for name in common_req:
        if not _has_weight_or_qdata(header, f"{lpfx}.{name}"):
            raise KeyError(f"Missing tensor {lpfx}.{name}.weight/_weight_qdata in {src}")

    fused_qkv = _has_weight_or_qdata(header, f"{lpfx}.proj.qkv")
    sep_qkv = all(_has_weight_or_qdata(header, f"{lpfx}.proj.{p}") for p in ("q", "k", "v"))
    if not fused_qkv and not sep_qkv:
        raise KeyError(f"Missing both fused proj.qkv and separate proj.q/k/v at {lpfx} in {src}")

    state = {}
    tensor_meta = {}
    for name in ("norm1", "norm2", "q_norm", "k_norm"):
        t, tm = _load_dequant_weight(
            src,
            header,
            data_base,
            meta,
            f"{lpfx}.{name}",
            decode_convrot=decode_convrot,
            convrot_groupsize_override=None,
            allow_convrot=allow_convrot,
        )
        state[f"{name}.weight"] = t
        tensor_meta[name] = tm

    if fused_qkv:
        qkv, tm_qkv = _load_dequant_weight(
            src,
            header,
            data_base,
            meta,
            f"{lpfx}.proj.qkv",
            decode_convrot=decode_convrot,
            convrot_groupsize_override=convrot_groupsize_override,
            allow_convrot=allow_convrot,
        )
        if qkv.shape[0] % 3 != 0:
            raise ValueError(f"Expected qkv rows divisible by 3, got {list(qkv.shape)}")
        q, k, v = qkv.chunk(3, dim=0)
        state["proj.q.weight"] = q.contiguous()
        state["proj.k.weight"] = k.contiguous()
        state["proj.v.weight"] = v.contiguous()
        tensor_meta["proj.qkv"] = tm_qkv
    else:
        for p in ("q", "k", "v"):
            t, tm = _load_dequant_weight(
                src,
                header,
                data_base,
                meta,
                f"{lpfx}.proj.{p}",
                decode_convrot=decode_convrot,
                convrot_groupsize_override=convrot_groupsize_override,
                allow_convrot=allow_convrot,
            )
            state[f"proj.{p}.weight"] = t
            tensor_meta[f"proj.{p}"] = tm

    for name in ("proj.o", "proj.ffn_up_gate", "proj.ffn_down"):
        t, tm = _load_dequant_weight(
            src,
            header,
            data_base,
            meta,
            f"{lpfx}.{name}",
            decode_convrot=decode_convrot,
            convrot_groupsize_override=convrot_groupsize_override,
            allow_convrot=allow_convrot,
        )
        state[f"{name}.weight"] = t
        tensor_meta[name] = tm

    stats = {k: _tensor_stats(v) for k, v in state.items()}
    return {
        "layer_idx": layer_idx,
        "state_dict": state,
        "stats": stats,
        "meta": {
            "source": src,
            "prefix": pfx,
            "qkv_layout": "fused" if fused_qkv else "separate",
            "is_aio": meta["is_aio"],
            "quant_format": meta["quant_format"],
            "convrot": meta["convrot"],
            "convrot_groupsize": meta["convrot_groupsize"],
            "decode_convrot": decode_convrot,
            "tensor_meta": tensor_meta,
        },
    }


def _apply_quant(model, scheme):
    import torch
    from torchao.quantization import (
        Int8DynamicActivationIntxWeightConfig,
        IntxWeightOnlyConfig,
        quantize_,
    )
    from torchao.quantization.granularity import PerGroup

    m = copy.deepcopy(model).eval()
    if scheme == "fp32":
        return m
    if scheme.startswith("int4_wo_g"):
        g = int(scheme.split("g")[1])
        quantize_(m, IntxWeightOnlyConfig(weight_dtype=torch.int4, granularity=PerGroup(g)))
        return m
    if scheme.startswith("w4a8_g"):
        g = int(scheme.split("g")[1])
        quantize_(m, Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int4, weight_granularity=PerGroup(g)))
        return m
    raise ValueError(f"Unsupported scheme: {scheme}")


def _metrics(ref, got):
    import torch

    a = ref.detach().float().reshape(-1)
    b = got.detach().float().reshape(-1)
    diff = a - b
    mae = float(diff.abs().mean().item())
    max_err = float(diff.abs().max().item())
    mse = float((diff * diff).mean().item())
    sig = float((a * a).mean().item())
    snr = 10.0 * math.log10(max(sig, 1e-12) / max(mse, 1e-12)) if mse > 0 else 999.0
    cos = float(torch.nn.functional.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())
    return {
        "mae": round(mae, 6),
        "max_err": round(max_err, 6),
        "snr_db": round(snr, 2),
        "cosine": round(cos, 6),
    }


def _make_moss_block_and_inputs(state_dict, seq=32, seed=42):
    import torch
    from models import MossDiTBlock

    dim = int(state_dict["norm1.weight"].shape[0])
    ffn_dim = int(state_dict["proj.ffn_down.weight"].shape[1])
    head_dim = int(state_dict["q_norm.weight"].shape[0])
    heads = dim // head_dim
    model = MossDiTBlock(dim=dim, ffn_dim=ffn_dim, heads=heads).eval()
    model.load_state_dict(state_dict, strict=True)
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, seq, dim, generator=g, dtype=torch.float32)
    rope = torch.randn(1, seq, head_dim, generator=g, dtype=torch.float32)
    mod = torch.randn(1, 6, dim, generator=g, dtype=torch.float32)
    return model, (x, rope, mod), {"dim": dim, "ffn_dim": ffn_dim, "heads": heads, "head_dim": head_dim}


def eval_layer_quant(payload, schemes, seq=32, seed=42):
    import torch

    sd = payload["state_dict"]
    base_m, inp, arch = _make_moss_block_and_inputs(sd, seq=seq, seed=seed)
    with torch.no_grad():
        ref_out = base_m(*inp)
    g = torch.Generator().manual_seed(seed + 100)
    proj_inputs = {}
    proj_refs = {}
    for pname in ("q", "k", "v", "o", "ffn_up_gate", "ffn_down"):
        lin = base_m.proj[pname]
        px = torch.randn(1, seq, lin.in_features, generator=g, dtype=torch.float32)
        proj_inputs[pname] = px
        with torch.no_grad():
            proj_refs[pname] = lin(px)

    results = {}
    for sc in schemes:
        t0 = time.time()
        qm = _apply_quant(base_m, sc)
        with torch.no_grad():
            q_out = qm(*inp)
        block_m = _metrics(ref_out, q_out)
        proj_m = {}
        for pname in ("q", "k", "v", "o", "ffn_up_gate", "ffn_down"):
            with torch.no_grad():
                p_out = qm.proj[pname](proj_inputs[pname])
            proj_m[pname] = _metrics(proj_refs[pname], p_out)
        results[sc] = {
            "block": block_m,
            "projections": proj_m,
            "elapsed_s": round(time.time() - t0, 2),
        }
        del qm
        gc.collect()

    return {
        "layer_idx": payload["layer_idx"],
        "arch": arch,
        "meta": payload["meta"],
        "weight_stats": payload["stats"],
        "schemes": results,
    }


def _export_with_capture(state_dict, scheme, seq, seed, max_bytes):
    import experiment
    import torch
    from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner
    from executorch.exir import to_edge_transform_and_lower
    from executorch.exir._serialize._named_data_store import NamedDataStore

    base_m, inp, arch = _make_moss_block_and_inputs(state_dict, seq=seq, seed=seed)
    qm = _apply_quant(base_m, scheme)
    with torch.no_grad():
        ref_out = qm(*inp)

    captured = []
    seen_keys = set()
    orig_add = NamedDataStore.add_named_data

    def wrapped_add(self, key, data, alignment=1, external_tag=None, tensor_layout=None):
        raw_bytes = data if isinstance(data, (bytes, bytearray)) else None
        if raw_bytes is not None and external_tag is None and key not in seen_keys:
            seen_keys.add(key)
            captured.append({
                "key": key,
                "size": len(raw_bytes),
                "alignment": 1 if alignment is None else int(alignment),
                "data": bytes(raw_bytes),
                "tensor_layout": tensor_layout,
            })
        return orig_add(self, key, data, alignment=alignment, external_tag=external_tag, tensor_layout=tensor_layout)

    NamedDataStore.add_named_data = wrapped_add
    try:
        ep = torch.export.export(qm, inp)
        gm = ep.module()
        if experiment.rewrite_aten_gm(gm):
            ep = torch.export.export(gm, inp)
        opts = {"external_constants_max_data_bytes": int(max_bytes)}
        edge = to_edge_transform_and_lower(ep, partitioner=[VulkanPartitioner(compile_options=opts)])
        et = edge.to_executorch()
    finally:
        NamedDataStore.add_named_data = orig_add

    return et, inp, ref_out, captured, arch


def _write_ptd_from_entries(entries, out_path, data_serializer, max_bytes):
    from executorch.exir._serialize._named_data_store import NamedDataStore
    from executorch.exir._serialize.data_serializer import DataPayload

    store = NamedDataStore()
    for ent in entries:
        store.add_named_data(
            ent["key"],
            ent["data"],
            alignment=ent["alignment"],
            tensor_layout=ent.get("tensor_layout"),
        )
    store.externalize_pte_data(int(max_bytes), "vulkan_constants")
    out = store.get_named_data_store_output()
    if len(out.external_data) != 1:
        raise RuntimeError(f"Expected 1 PTD shard, got {len(out.external_data)}")
    tag = next(iter(out.external_data.keys()))
    cord = data_serializer.serialize(
        DataPayload(buffers=out.buffers, named_data=out.external_data[tag])
    )
    with open(out_path, "wb") as fh:
        cord.write_to_file(fh)
    return {"tag": tag, "bytes": out_path.stat().st_size, "entries": len(entries)}


def _save_tensor_bin(path, t):
    arr = t.detach().cpu().contiguous().float().numpy()
    arr.tofile(path)
    return {"file": path.name, "dtype": "float32", "shape": list(t.shape)}


def _parse_named_paths(items):
    out = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected name=path, got {item}")
        name, path = item.split("=", 1)
        out.append((name, path))
    return out


def cmd_inspect(args):
    hdr, base = read_safetensors_header(args.src)
    info = inspect_quant_metadata(args.src, hdr, base)
    print(json.dumps(info, indent=2))


def cmd_fetch_layer(args):
    import torch

    payload = load_moss_layer(
        args.src,
        args.layer,
        decode_convrot=args.decode_convrot,
        convrot_groupsize_override=args.convrot_groupsize,
        allow_convrot=args.allow_convrot,
        allow_unmarked_int8=args.allow_unmarked_int8,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    summary = {
        "saved": str(out_path),
        "layer_idx": payload["layer_idx"],
        "meta": payload["meta"],
        "stats": payload["stats"],
    }
    print(json.dumps(summary, indent=2))


def cmd_quant_eval(args):
    import torch

    schemes = [s.strip() for s in args.schemes.split(",") if s.strip()]
    entries = _parse_named_paths(args.weights)
    report = {"seq": args.seq, "seed": args.seed, "schemes": schemes, "results": []}
    for name, pth in entries:
        payload = torch.load(pth, map_location="cpu", weights_only=True)
        res = eval_layer_quant(payload, schemes, seq=args.seq, seed=args.seed)
        res["name"] = name
        report["results"].append(res)
        print(f"[quant-eval] {name} done", file=sys.stderr, flush=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def cmd_export_hotswap(args):
    import torch

    ref_name, ref_path = _parse_named_paths([args.ref])[0]
    swaps = _parse_named_paths(args.swaps)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_payload = torch.load(ref_path, map_location="cpu", weights_only=True)
    t0 = time.time()
    ref_et, ref_inp, ref_out, ref_captured, arch = _export_with_capture(
        ref_payload["state_dict"], args.scheme, args.seq, args.seed, args.max_bytes
    )
    pte_name = f"{ref_name}.pte"
    ref_ptd_name = f"{ref_name}.ptd"
    pte_path = out_dir / pte_name
    ref_et.save(str(pte_path))

    tmp_ptd_dir = out_dir / "_tmp_ptd"
    tmp_ptd_dir.mkdir(parents=True, exist_ok=True)
    for old in tmp_ptd_dir.glob("*.ptd"):
        old.unlink()
    ref_et.write_tensor_data_to_file(str(tmp_ptd_dir))
    ptd_files = list(tmp_ptd_dir.glob("*.ptd"))
    if len(ptd_files) != 1:
        raise RuntimeError(f"Expected 1 reference PTD file, got {ptd_files}")
    ptd_files[0].replace(out_dir / ref_ptd_name)
    tmp_ptd_dir.rmdir()

    in_specs = []
    for idx, t in enumerate(ref_inp):
        in_specs.append(_save_tensor_bin(out_dir / f"in_{idx}.bin", t))
    ref_out_spec = _save_tensor_bin(out_dir / f"{ref_name}_out.bin", ref_out)

    ref_keys = [ent["key"] for ent in ref_captured]
    slots_meta = [
        {"idx": i, "key": ent["key"], "size": ent["size"], "alignment": ent["alignment"]}
        for i, ent in enumerate(ref_captured)
    ]
    (out_dir / f"{ref_name}_slots.json").write_text(json.dumps(slots_meta, indent=2), encoding="utf-8")

    data_serializer = ref_et._data_serializer
    cases = [
        {
            "name": f"{ref_name}_self",
            "pte": pte_name,
            "data_map": ref_ptd_name,
            "inputs": in_specs,
            "outputs": [ref_out_spec["file"]],
        }
    ]
    swap_summary = {
        "scheme": args.scheme,
        "seq": args.seq,
        "seed": args.seed,
        "arch": arch,
        "ref": {
            "name": ref_name,
            "pte_bytes": pte_path.stat().st_size,
            "ptd_bytes": (out_dir / ref_ptd_name).stat().st_size,
            "slot_count": len(ref_captured),
            "unique_keys": len(set(ref_keys)),
            "export_s": round(time.time() - t0, 2),
        },
        "swaps": [],
    }
    del ref_et
    gc.collect()

    for sname, spath in swaps:
        ts = time.time()
        spayload = torch.load(spath, map_location="cpu", weights_only=True)
        set_et, _, s_out, s_captured, _ = _export_with_capture(
            spayload["state_dict"], args.scheme, args.seq, args.seed, args.max_bytes
        )
        s_out_spec = _save_tensor_bin(out_dir / f"{sname}_out.bin", s_out)
        ref_vs_swap_mae = _metrics(ref_out, s_out)["mae"]
        ref_vs_swap_cos = _metrics(ref_out, s_out)["cosine"]

        naive_ptd_name = f"{sname}_naive.ptd"
        naive_info = _write_ptd_from_entries(s_captured, out_dir / naive_ptd_name, data_serializer, args.max_bytes)

        if len(s_captured) != len(ref_captured):
            raise RuntimeError(f"Slot count mismatch for {sname}: {len(s_captured)} != {len(ref_captured)}")
        remapped_entries = []
        for idx, (rent, sent) in enumerate(zip(ref_captured, s_captured)):
            if sent["size"] != rent["size"]:
                raise RuntimeError(f"Slot {idx} size mismatch for {sname}: {sent['size']} != {rent['size']}")
            remapped_entries.append({
                "key": rent["key"],
                "data": sent["data"],
                "alignment": max(rent["alignment"], sent["alignment"]),
                "tensor_layout": sent.get("tensor_layout"),
            })
        remapped_ptd_name = f"{sname}_remapped.ptd"
        remap_info = _write_ptd_from_entries(remapped_entries, out_dir / remapped_ptd_name, data_serializer, args.max_bytes)

        if args.include_naive:
            cases.append({
                "name": f"{sname}_naive_expect_fail",
                "pte": pte_name,
                "data_map": naive_ptd_name,
                "inputs": in_specs,
                "outputs": [s_out_spec["file"]],
            })
        cases.append({
            "name": f"{sname}_remapped_vs_own_ref",
            "pte": pte_name,
            "data_map": remapped_ptd_name,
            "inputs": in_specs,
            "outputs": [s_out_spec["file"]],
        })
        cases.append({
            "name": f"{sname}_remapped_vs_{ref_name}",
            "pte": pte_name,
            "data_map": remapped_ptd_name,
            "inputs": in_specs,
            "outputs": [ref_out_spec["file"]],
        })
        key_overlap = len(set(ref_keys) & {ent["key"] for ent in s_captured})
        swap_summary["swaps"].append({
            "name": sname,
            "slot_count": len(s_captured),
            "key_overlap_with_ref": key_overlap,
            "ref_vs_swap_eager_mae": ref_vs_swap_mae,
            "ref_vs_swap_eager_cos": ref_vs_swap_cos,
            "naive_ptd_bytes": naive_info["bytes"],
            "remapped_ptd_bytes": remap_info["bytes"],
            "export_s": round(time.time() - ts, 2),
        })
        del set_et, s_captured, remapped_entries
        gc.collect()

    manifest = {"cases": cases}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / "hotswap_summary.json").write_text(json.dumps(swap_summary, indent=2), encoding="utf-8")
    print(json.dumps(swap_summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect")
    p_ins.add_argument("src")
    p_ins.set_defaults(func=cmd_inspect)

    p_fetch = sub.add_parser("fetch-layer")
    p_fetch.add_argument("--src", required=True)
    p_fetch.add_argument("--layer", type=int, required=True)
    p_fetch.add_argument("--out", required=True)
    p_fetch.add_argument("--decode-convrot", action="store_true")
    p_fetch.add_argument("--convrot-groupsize", type=int, default=None)
    p_fetch.add_argument("--allow-convrot", action="store_true")
    p_fetch.add_argument("--allow-unmarked-int8", action="store_true")
    p_fetch.set_defaults(func=cmd_fetch_layer)

    p_q = sub.add_parser("quant-eval")
    p_q.add_argument("--weights", nargs="+", required=True)
    p_q.add_argument("--schemes", default="w4a8_g128,int4_wo_g128,w4a8_g32")
    p_q.add_argument("--out", required=True)
    p_q.add_argument("--seq", type=int, default=32)
    p_q.add_argument("--seed", type=int, default=42)
    p_q.set_defaults(func=cmd_quant_eval)

    p_hs = sub.add_parser("export-hotswap")
    p_hs.add_argument("--ref", required=True)
    p_hs.add_argument("--swaps", nargs="+", required=True)
    p_hs.add_argument("--out-dir", required=True)
    p_hs.add_argument("--scheme", default="w4a8_g128")
    p_hs.add_argument("--seq", type=int, default=32)
    p_hs.add_argument("--seed", type=int, default=42)
    p_hs.add_argument("--max-bytes", type=int, default=256 * 1024 * 1024)
    p_hs.add_argument("--include-naive", action="store_true")
    p_hs.set_defaults(func=cmd_export_hotswap)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
