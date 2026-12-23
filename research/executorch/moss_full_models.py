import json
import math
import struct
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "executorch"))
from models import MossDiTBlock, MossRMSNorm, moss_attention, moss_situ
from safetensors_to_ptd import _inverse_convrot, _parse_json_str, _torch_dtype


import mmap

class SafeTensorsMmap:
    def __init__(self, path):
        self.path = Path(path)
        self.fh = open(self.path, "rb")
        self.mm = mmap.mmap(self.fh.fileno(), 0, access=mmap.ACCESS_READ)
        hdr_len = struct.unpack("<Q", self.mm[:8])[0]
        self.header = json.loads(self.mm[8 : 8 + hdr_len].decode("utf-8"))
        self.data_base = 8 + hdr_len
        self.meta = self.header.get("__metadata__") or {}

    def close(self):
        if getattr(self, "mm", None) is not None:
            self.mm.close()
            self.mm = None
        if self.fh is not None:
            self.fh.close()
            self.fh = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def keys(self):
        return [k for k in self.header if k != "__metadata__"]

    def has(self, key):
        return key in self.header

    def get_raw_view(self, key):
        info = self.header[key]
        s, e = info["data_offsets"]
        dt = _torch_dtype(info["dtype"])
        shape = tuple(int(d) for d in info["shape"])
        if e == s:
            return torch.empty(shape, dtype=dt)
        mv = memoryview(self.mm)[self.data_base + s : self.data_base + e]
        return torch.frombuffer(mv, dtype=dt).reshape(shape)

    def get_raw(self, key):
        return self.get_raw_view(key).clone()

    def get_rows_dequant(self, base_key, row_ids, decode_convrot=True):
        wkey = f"{base_key}.weight"
        skey = f"{base_key}.weight_scale"
        qkey = f"{base_key}.comfy_quant"
        info = self.header[wkey]
        raw_dt = info["dtype"]
        shape = info["shape"]
        cols = int(shape[1])
        item_b = 1 if raw_dt in ("I8", "U8", "F8_E4M3", "F8_E5M2") else (2 if raw_dt in ("BF16", "F16") else 4)
        base_off = self.data_base + info["data_offsets"][0]
        dt = _torch_dtype(raw_dt)
        rows = []
        for rid in row_ids:
            self.fh.seek(base_off + int(rid) * cols * item_b)
            raw = self.fh.read(cols * item_b)
            rows.append(torch.frombuffer(bytearray(raw), dtype=dt).clone().float())
        w = torch.stack(rows, dim=0)
        if skey in self.header:
            sc_all = self.get_raw(skey).float()
            if sc_all.ndim == 2 and sc_all.shape[0] == shape[0]:
                idx = torch.tensor(row_ids, dtype=torch.long)
                w = w * sc_all[idx]
            else:
                w = w * sc_all
        if decode_convrot and qkey in self.header:
            qcfg = _parse_json_str(self.get_raw(qkey).numpy().tobytes().decode("utf-8", errors="replace"))
            if isinstance(qcfg, dict) and qcfg.get("convrot"):
                w = _inverse_convrot(w, int(qcfg.get("convrot_groupsize", 256)))
        return w.contiguous()

    def get_weight_float(self, key, decode_convrot=True, convrot_gs_override=None):
        if key.endswith(".weight"):
            base_key = key[:-7]
        else:
            return self.get_raw(key).float()
        w = self.get_raw(key)
        raw_dt = self.header[key]["dtype"]
        skey = f"{base_key}.weight_scale"
        qkey = f"{base_key}.comfy_quant"
        use_cr = False
        gs = 256
        if qkey in self.header:
            qcfg = _parse_json_str(self.get_raw(qkey).numpy().tobytes().decode("utf-8", errors="replace"))
            if isinstance(qcfg, dict) and qcfg.get("convrot"):
                use_cr = True
                gs = int(qcfg.get("convrot_groupsize", 256))
        else:
            qm = _parse_json_str(self.meta.get("_quantization_metadata"))
            if isinstance(qm, dict) and isinstance(qm.get("layers"), dict):
                lcfg = qm["layers"].get(base_key)
                if isinstance(lcfg, dict) and lcfg.get("convrot"):
                    use_cr = True
                    gs = int(lcfg.get("convrot_groupsize", 256))
        if convrot_gs_override is not None:
            use_cr = True
            gs = int(convrot_gs_override)
        if raw_dt in ("I8", "F8_E4M3", "F8_E5M2"):
            if skey not in self.header:
                raise ValueError(f"Missing weight_scale for {key}")
            sc = self.get_raw(skey).float()
            wf = w.float() * sc
        else:
            wf = w.float()
        if use_cr and decode_convrot:
            wf = _inverse_convrot(wf, gs)
        return wf.contiguous()


def format_moss_prompt(prompt):
    return f"<|im_start|>user\n{prompt.strip()}<|im_end|>\n<|im_start|>assistant\n<think>\n"


class Qwen35RMSNormZero(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        dt = x.dtype
        y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
        return (y * (self.weight + 1.0)).to(dt)


class Qwen35RMSNormGated(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x, gate):
        dt = x.dtype
        y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
        y = y * self.weight
        y = y * F.silu(gate)
        return y.to(dt)


def qwen35_l2norm(x, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def qwen35_rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def qwen35_build_rope(seq_len, head_dim=256, partial_rotary_factor=0.25, rope_theta=10000000.0):
    rot_dim = int(head_dim * partial_rotary_factor)
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, rot_dim, 2, dtype=torch.float32) / rot_dim))
    pos = torch.arange(seq_len, dtype=torch.float32)
    freqs = pos[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def qwen35_apply_rope(q, k, cos, sin):
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    rot_dim = cos.shape[-1]
    qr, qp = q[..., :rot_dim], q[..., rot_dim:]
    kr, kp = k[..., :rot_dim], k[..., rot_dim:]
    q_out = torch.cat((qr * cos + qwen35_rotate_half(qr) * sin, qp), dim=-1)
    k_out = torch.cat((kr * cos + qwen35_rotate_half(kr) * sin, kp), dim=-1)
    return q_out, k_out


def qwen35_delta_rule_single_chunk(query, key, value, g, beta, seq_len, tril_ones=None, strict_tril=None, eye=None, tril_ones_t=None):
    b, s, nk, dk = key.shape
    nv, dv = value.shape[-2:]
    if nk != nv:
        rep = nv // nk
        query = query.repeat_interleave(rep, dim=2)
        key = key.repeat_interleave(rep, dim=2)
    q = qwen35_l2norm(query.transpose(1, 2).float()) * (dk ** -0.5)
    k = qwen35_l2norm(key.transpose(1, 2).float())
    v = value.transpose(1, 2).float()
    beta_t = beta.transpose(1, 2).float()
    decay = g.transpose(1, 2).float()
    v_beta = v * beta_t.unsqueeze(-1)
    k_beta = k * beta_t.unsqueeze(-1)
    if tril_ones is None:
        tril_ones = torch.tril(torch.ones(s, s, dtype=torch.float32, device=q.device))
    if tril_ones_t is None:
        tril_ones_t = tril_ones.t().contiguous()
    if strict_tril is None:
        strict_tril = torch.tril(torch.ones(s, s, dtype=torch.float32, device=q.device), diagonal=-1)
    if eye is None:
        eye = torch.eye(s, dtype=torch.float32, device=q.device)
    cum_decay = decay @ tril_ones_t
    pw = (cum_decay.unsqueeze(-1) - cum_decay.unsqueeze(-2)).clamp(max=0.0).exp() * tril_ones
    ut = (k_beta @ k.transpose(-1, -2)) * pw
    intra = (q @ k.transpose(-1, -2)) * pw
    l_mat = -(ut * strict_tril)
    inv = eye + l_mat
    p_mat = l_mat
    step = 2
    while step < s:
        p_mat = p_mat @ p_mat
        inv = inv @ (eye + p_mat)
        step *= 2
    u = inv @ v_beta
    out = intra @ u
    return out.transpose(1, 2).contiguous()


def qwen35_delta_rule_chunked(query, key, value, g, beta, chunk_size=64):
    b, seq_len, nk, dk = key.shape
    nv, dv = value.shape[-2:]
    if nk != nv:
        rep = nv // nk
        query = query.repeat_interleave(rep, dim=2)
        key = key.repeat_interleave(rep, dim=2)
    q = qwen35_l2norm(query.transpose(1, 2).float()) * (dk ** -0.5)
    k = qwen35_l2norm(key.transpose(1, 2).float())
    v = value.transpose(1, 2).float()
    beta_t = beta.transpose(1, 2).float()
    decay = g.transpose(1, 2).float()
    pad = (chunk_size - seq_len % chunk_size) % chunk_size
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        beta_t = F.pad(beta_t, (0, pad))
        decay = F.pad(decay, (0, pad))
    total = seq_len + pad
    nc = total // chunk_size
    vb = (v * beta_t.unsqueeze(-1)).reshape(b, nv, nc, chunk_size, dv)
    kb = (k * beta_t.unsqueeze(-1)).reshape(b, nv, nc, chunk_size, dk)
    q = q.reshape(b, nv, nc, chunk_size, dk)
    k = k.reshape(b, nv, nc, chunk_size, dk)
    decay = decay.reshape(b, nv, nc, chunk_size)
    cum = decay.cumsum(dim=-1)
    mask = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device).triu(1)
    pw = (cum.unsqueeze(-1) - cum.unsqueeze(-2)).masked_fill(mask, float("-inf")).exp()
    ut = (kb @ k.transpose(-1, -2)) * pw
    intra = (q @ k.transpose(-1, -2)) * pw
    dkb = kb * cum.exp().unsqueeze(-1)
    if not torch.compiler.is_exporting():
        u = torch.linalg.solve_triangular(ut, vb, upper=False, unitriangular=True)
        kc = torch.linalg.solve_triangular(ut, dkb, upper=False, unitriangular=True)
    else:
        ut_inv = -ut.tril(-1)
        for i in range(1, chunk_size):
            row = ut_inv[..., i, :i].clone()
            sub = ut_inv[..., :i, :i].clone()
            ut_inv[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
        ut_inv = ut_inv + torch.eye(chunk_size, dtype=ut.dtype, device=ut.device)
        u = ut_inv @ vb
        kc = ut_inv @ dkb
    q = q * cum.exp().unsqueeze(-1)
    k = k * (cum[..., -1:] - cum).exp().unsqueeze(-1)
    cdec = cum[..., -1].exp()[..., None, None]
    state = torch.zeros(b, nv, dk, dv, dtype=torch.float32, device=q.device)
    outs = []
    for i in range(nc):
        vn = u[:, :, i] - kc[:, :, i] @ state
        outs.append(q[:, :, i] @ state + intra[:, :, i] @ vn)
        state = state * cdec[:, :, i] + k[:, :, i].transpose(-1, -2) @ vn
    out = torch.stack(outs, dim=2).reshape(b, nv, total, dv)[:, :, :seq_len]
    return out.transpose(1, 2).contiguous()


class Qwen35MLP(nn.Module):
    def __init__(self, hidden=4096, inter=12288):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen35GDNLayer(nn.Module):
    def __init__(self, hidden=4096, inter=12288, nk=16, nv=32, dk=128, dv=128, conv_k=4, eps=1e-6, static_seq=None):
        super().__init__()
        self.nk = nk
        self.nv = nv
        self.dk = dk
        self.dv = dv
        self.key_dim = nk * dk
        self.val_dim = nv * dv
        self.conv_dim = self.key_dim * 2 + self.val_dim
        self.static_seq = static_seq
        self.input_layernorm = Qwen35RMSNormZero(hidden, eps=eps)
        self.post_attention_layernorm = Qwen35RMSNormZero(hidden, eps=eps)
        self.mlp = Qwen35MLP(hidden, inter)
        self.in_proj_qkv = nn.Linear(hidden, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(hidden, self.val_dim, bias=False)
        self.in_proj_b = nn.Linear(hidden, nv, bias=False)
        self.in_proj_a = nn.Linear(hidden, nv, bias=False)
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, kernel_size=conv_k, groups=self.conv_dim, padding=conv_k - 1, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(nv))
        self.A_log = nn.Parameter(torch.zeros(nv))
        self.norm = Qwen35RMSNormGated(dv, eps=eps)
        self.out_proj = nn.Linear(self.val_dim, hidden, bias=False)
        if static_seq is not None:
            tril = torch.tril(torch.ones(static_seq, static_seq, dtype=torch.float32))
            self.register_buffer("_gdn_tril", tril, persistent=False)
            self.register_buffer("_gdn_tril_t", tril.t().contiguous(), persistent=False)
            self.register_buffer("_gdn_strict_tril", torch.tril(torch.ones(static_seq, static_seq, dtype=torch.float32), diagonal=-1), persistent=False)
            self.register_buffer("_gdn_eye", torch.eye(static_seq, dtype=torch.float32), persistent=False)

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
        if s <= 64:
            if self.static_seq == s:
                core = qwen35_delta_rule_single_chunk(q, k, v, g, beta, s, self._gdn_tril, self._gdn_strict_tril, self._gdn_eye, self._gdn_tril_t)
            else:
                core = qwen35_delta_rule_single_chunk(q, k, v, g, beta, s)
        else:
            core = qwen35_delta_rule_chunked(q, k, v, g, beta, chunk_size=64)
        core = self.norm(core.reshape(-1, self.dv), z.reshape(-1, self.dv)).reshape(b, s, -1)
        x = x + self.out_proj(core)
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen35AttnLayer(nn.Module):
    def __init__(self, hidden=4096, inter=12288, n_heads=16, n_kv=4, head_dim=256, eps=1e-6):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.input_layernorm = Qwen35RMSNormZero(hidden, eps=eps)
        self.post_attention_layernorm = Qwen35RMSNormZero(hidden, eps=eps)
        self.mlp = Qwen35MLP(hidden, inter)
        self.q_proj = nn.Linear(hidden, n_heads * head_dim * 2, bias=False)
        self.k_proj = nn.Linear(hidden, n_kv * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, n_kv * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, hidden, bias=False)
        self.q_norm = Qwen35RMSNormZero(head_dim, eps=eps)
        self.k_norm = Qwen35RMSNormZero(head_dim, eps=eps)

    def forward(self, x, cos, sin):
        b, s, _ = x.shape
        h = self.input_layernorm(x)
        qg = self.q_proj(h).view(b, s, self.n_heads, self.head_dim * 2)
        q, gate = qg.chunk(2, dim=-1)
        gate = gate.reshape(b, s, -1)
        q = self.q_norm(q)
        k = self.k_norm(self.k_proj(h).view(b, s, self.n_kv, self.head_dim))
        v = self.v_proj(h).view(b, s, self.n_kv, self.head_dim).transpose(1, 2)
        q, k = qwen35_apply_rope(q, k, cos, sin)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        rep = self.n_heads // self.n_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, s, -1)
        x = x + self.o_proj(attn * torch.sigmoid(gate))
        return x + self.mlp(self.post_attention_layernorm(x))


def load_qwen35_layer_sd(st, idx):
    pfx = f"model.language_model.layers.{idx}"
    is_full = (idx + 1) % 4 == 0
    sd = {
        "input_layernorm.weight": st.get_weight_float(f"{pfx}.input_layernorm.weight"),
        "post_attention_layernorm.weight": st.get_weight_float(f"{pfx}.post_attention_layernorm.weight"),
        "mlp.gate_proj.weight": st.get_weight_float(f"{pfx}.mlp.gate_proj.weight"),
        "mlp.up_proj.weight": st.get_weight_float(f"{pfx}.mlp.up_proj.weight"),
        "mlp.down_proj.weight": st.get_weight_float(f"{pfx}.mlp.down_proj.weight"),
    }
    if is_full:
        for k in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"):
            sd[f"{k}.weight"] = st.get_weight_float(f"{pfx}.self_attn.{k}.weight")
    else:
        for k in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "conv1d", "norm", "out_proj"):
            sd[f"{k}.weight"] = st.get_weight_float(f"{pfx}.linear_attn.{k}.weight")
        sd["dt_bias"] = st.get_raw(f"{pfx}.linear_attn.dt_bias").float()
        sd["A_log"] = st.get_raw(f"{pfx}.linear_attn.A_log").float()
    return is_full, sd


def encode_qwen35_streaming(te_path, token_ids):
    with SafeTensorsMmap(te_path) as st:
        x = st.get_rows_dequant("model.language_model.embed_tokens", token_ids, decode_convrot=True).unsqueeze(0)
        cos, sin = qwen35_build_rope(x.shape[1])
        gdn = Qwen35GDNLayer().eval()
        attn = Qwen35AttnLayer().eval()
        with torch.no_grad():
            for i in range(32):
                is_full, sd = load_qwen35_layer_sd(st, i)
                if is_full:
                    attn.load_state_dict(sd, strict=True)
                    x = attn(x, cos, sin)
                else:
                    gdn.load_state_dict(sd, strict=True)
                    x = gdn(x)
            norm = Qwen35RMSNormZero(4096, eps=1e-6).eval()
            norm.weight.data.copy_(st.get_weight_float("model.language_model.norm.weight"))
            x = norm(x)
    return x.contiguous()


class MossTextBlock(nn.Module):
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

    def forward(self, x, rope):
        q, k, v = self.qkv(self.norm1(x)).chunk(3, -1)
        q = self.q_norm(q.unflatten(-1, (self.heads, -1))).flatten(2)
        k = self.k_norm(k.unflatten(-1, (self.heads, -1))).flatten(2)
        x = x + self.proj(moss_attention(q, k, v, rope, self.heads))
        y = self.norm2(x)
        return x + self.ffn_down(moss_situ(self.ffn_up(y), self.ffn_gate(y)))


class MossTextEmbedder(nn.Module):
    def __init__(self, text_dim=4096, dim=3072, ffn_dim=8192, heads=24):
        super().__init__()
        self.proj = nn.Linear(text_dim, dim)
        self.blocks = nn.ModuleList([MossTextBlock(dim, ffn_dim, heads) for _ in range(2)])

    def forward(self, x, rope):
        x = self.proj(x)
        for blk in self.blocks:
            x = blk(x, rope)
        return x


class MossDiTStem(nn.Module):
    def __init__(self, dim=3072, ffn_dim=8192, heads=24, text_dim=4096, freq_dim=256, latent_ch=128):
        super().__init__()
        self.dim = dim
        self.freq_dim = freq_dim
        self.video_embedder = nn.Linear(latent_ch, dim)
        self.text_embedder = MossTextEmbedder(text_dim, dim, ffn_dim, heads)
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.shared_block_modulation = nn.Linear(dim, 6 * dim)
        self.video_head_modulation = nn.Linear(dim, 2 * dim)

    def forward(self, latents, timestep, text_embeds, rope_txt):
        b, c, h, w = latents.shape
        half = self.freq_dim // 2
        freq = 10000.0 ** (-torch.arange(half, device=latents.device, dtype=torch.float32) / half)
        phase = timestep.float().reshape(b, 1) * freq[None, :]
        t_emb = torch.cat((phase.cos(), phase.sin()), dim=-1)
        t = self.time_embedding(t_emb)
        mod = self.shared_block_modulation(t).view(b, 6, self.dim)
        head = self.video_head_modulation(t).view(b, 2, self.dim)
        video = self.video_embedder(latents.flatten(2).transpose(1, 2).contiguous())
        text = self.text_embedder(text_embeds, rope_txt)
        return torch.cat((video, text), dim=1), mod, head


class MossDiTHead(nn.Module):
    def __init__(self, dim=3072, latent_ch=128):
        super().__init__()
        self.final_norm_video = MossRMSNorm(dim)
        self.final_linear_video = nn.Linear(dim, latent_ch, bias=False)

    def forward(self, video_tokens, head_mod):
        x = self.final_norm_video(video_tokens)
        x = x * (1.0 + head_mod[:, 1, None]) + head_mod[:, 0, None]
        return self.final_linear_video(x)


def moss_build_rope(height, width, text_len, head_dim=128, base=10000.0):
    num_bands = head_dim // 8
    exp = torch.arange(num_bands, dtype=torch.float32) / num_bands
    bands = 1.0 / (base ** exp)
    h, w = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    img = torch.stack((torch.zeros_like(h), torch.full_like(h, text_len), h, w), -1).flatten(0, 1).float()
    img[:, 2] -= (height - 1) / 2.0
    img[:, 3] -= (width - 1) / 2.0
    txt = torch.zeros(text_len, 4, dtype=torch.float32)
    txt[:, 1] = torch.arange(text_len, dtype=torch.float32)
    phase = torch.cat((img, txt), 0).unsqueeze(-1) * bands
    return torch.cat((phase.sin(), phase.cos()), -2).flatten(-2).unsqueeze(0)


def moss_schedule(num_steps, total=1000, shift=5.0, training_shift=1.0):
    def grid(count, sh):
        lower = sh / (total + sh - 1)
        vals = torch.linspace(1.0, lower, count, dtype=torch.float32)
        return sh * vals / (1.0 + (sh - 1.0) * vals)

    sigmas = grid(num_steps, shift)
    training = grid(total, training_shift).flip(0)
    upper = torch.searchsorted(training, sigmas).clamp(max=total - 1)
    lower = (upper - 1).clamp(min=0)
    nearest = torch.where((sigmas - training[lower]).abs() <= (training[upper] - sigmas).abs(), lower, upper)
    snapped = torch.unique_consecutive(training[nearest])
    timesteps = snapped * float(total)
    sigmas_ext = torch.cat((snapped, torch.zeros(1, dtype=torch.float32)), dim=0)
    return sigmas_ext, timesteps


def load_moss_stem_head_sd(st, prefix=""):
    stem = {}
    head = {}
    for k in st.keys():
        rel = k[len(prefix) :] if prefix and k.startswith(prefix) else k
        if rel.startswith(("video_embedder.", "text_embedder.", "time_embedding.", "shared_block_modulation.", "video_head_modulation.")):
            if rel.endswith((".weight_scale", ".comfy_quant")):
                continue
            stem[rel] = st.get_weight_float(k)
        elif rel.startswith(("final_norm_video.", "final_linear_video.")):
            if rel.endswith((".weight_scale", ".comfy_quant")):
                continue
            head[rel] = st.get_weight_float(k)
    return stem, head


def load_moss_block_sd(st, idx, prefix=""):
    lpfx = f"{prefix}layers.{idx}"
    sd = {
        "norm1.weight": st.get_weight_float(f"{lpfx}.norm1.weight"),
        "norm2.weight": st.get_weight_float(f"{lpfx}.norm2.weight"),
        "q_norm.weight": st.get_weight_float(f"{lpfx}.q_norm.weight"),
        "k_norm.weight": st.get_weight_float(f"{lpfx}.k_norm.weight"),
        "proj.o.weight": st.get_weight_float(f"{lpfx}.proj.o.weight"),
        "proj.ffn_up_gate.weight": st.get_weight_float(f"{lpfx}.proj.ffn_up_gate.weight"),
        "proj.ffn_down.weight": st.get_weight_float(f"{lpfx}.proj.ffn_down.weight"),
    }
    if st.has(f"{lpfx}.proj.qkv.weight"):
        q, k, v = st.get_weight_float(f"{lpfx}.proj.qkv.weight").chunk(3, dim=0)
        sd["proj.q.weight"] = q.contiguous()
        sd["proj.k.weight"] = k.contiguous()
        sd["proj.v.weight"] = v.contiguous()
    else:
        for p in ("q", "k", "v"):
            sd[f"proj.{p}.weight"] = st.get_weight_float(f"{lpfx}.proj.{p}.weight")
    return sd


def load_moss_block_into(st, blk, idx, prefix=""):
    lpfx = f"{prefix}layers.{idx}"
    with torch.no_grad():
        blk.norm1.weight.copy_(st.get_raw_view(f"{lpfx}.norm1.weight"))
        blk.norm2.weight.copy_(st.get_raw_view(f"{lpfx}.norm2.weight"))
        blk.q_norm.weight.copy_(st.get_raw_view(f"{lpfx}.q_norm.weight"))
        blk.k_norm.weight.copy_(st.get_raw_view(f"{lpfx}.k_norm.weight"))
        blk.proj["o"].weight.copy_(st.get_raw_view(f"{lpfx}.proj.o.weight"))
        blk.proj["ffn_up_gate"].weight.copy_(st.get_raw_view(f"{lpfx}.proj.ffn_up_gate.weight"))
        blk.proj["ffn_down"].weight.copy_(st.get_raw_view(f"{lpfx}.proj.ffn_down.weight"))
        if st.has(f"{lpfx}.proj.qkv.weight"):
            qkv = st.get_raw_view(f"{lpfx}.proj.qkv.weight")
            q, k, v = qkv.chunk(3, dim=0)
            blk.proj["q"].weight.copy_(q)
            blk.proj["k"].weight.copy_(k)
            blk.proj["v"].weight.copy_(v)
        else:
            for p in ("q", "k", "v"):
                blk.proj[p].weight.copy_(st.get_raw_view(f"{lpfx}.proj.{p}.weight"))


class Flux2Resnet(nn.Module):
    def __init__(self, in_ch, out_ch, groups=32, eps=1e-6):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch, eps=eps)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_ch, eps=eps)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.conv_shortcut = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else None

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        if self.conv_shortcut is not None:
            x = self.conv_shortcut(x)
        return x + h


class Flux2MidAttn(nn.Module):
    def __init__(self, ch, groups=32, eps=1e-6):
        super().__init__()
        self.group_norm = nn.GroupNorm(groups, ch, eps=eps)
        self.to_q = nn.Linear(ch, ch)
        self.to_k = nn.Linear(ch, ch)
        self.to_v = nn.Linear(ch, ch)
        self.to_out = nn.ModuleList([nn.Linear(ch, ch)])

    def forward(self, x):
        b, c, h, w = x.shape
        m = self.group_norm(x).flatten(2).transpose(1, 2)
        q = self.to_q(m).unsqueeze(1)
        k = self.to_k(m).unsqueeze(1)
        v = self.to_v(m).unsqueeze(1)
        a = F.scaled_dot_product_attention(q, k, v).squeeze(1)
        a = self.to_out[0](a).transpose(1, 2).reshape(b, c, h, w)
        return x + a


class Flux2Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class Flux2MidBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.resnets = nn.ModuleList([Flux2Resnet(ch, ch), Flux2Resnet(ch, ch)])
        self.attentions = nn.ModuleList([Flux2MidAttn(ch)])

    def forward(self, x):
        x = self.resnets[0](x)
        x = self.attentions[0](x)
        return self.resnets[1](x)


class Flux2UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch, has_upsample):
        super().__init__()
        self.resnets = nn.ModuleList([
            Flux2Resnet(in_ch, out_ch),
            Flux2Resnet(out_ch, out_ch),
            Flux2Resnet(out_ch, out_ch),
        ])
        self.upsamplers = nn.ModuleList([Flux2Upsample(out_ch)]) if has_upsample else nn.ModuleList([])

    def forward(self, x):
        for r in self.resnets:
            x = r(x)
        for u in self.upsamplers:
            x = u(x)
        return x


class Flux2VAEDecoderSmall(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("bn_mean", torch.zeros(128))
        self.register_buffer("bn_var", torch.ones(128))
        self.bn_eps = 1e-4
        self.post_quant_conv = nn.Conv2d(32, 32, 1)
        self.decoder = nn.Module()
        self.decoder.conv_in = nn.Conv2d(32, 384, 3, padding=1)
        self.decoder.mid_block = Flux2MidBlock(384)
        self.decoder.up_blocks = nn.ModuleList([
            Flux2UpBlock(384, 384, True),
            Flux2UpBlock(384, 384, True),
            Flux2UpBlock(384, 192, True),
            Flux2UpBlock(192, 96, False),
        ])
        self.decoder.conv_norm_out = nn.GroupNorm(32, 96, eps=1e-6)
        self.decoder.conv_out = nn.Conv2d(96, 3, 3, padding=1)

    def decode_raw_latent(self, z):
        b, c, h, w = z.shape
        std = (self.bn_var + self.bn_eps).sqrt().view(1, c, 1, 1)
        z = z * std + self.bn_mean.view(1, c, 1, 1)
        z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
        return self.decode_unpatchified(z)

    def decode_unpatchified(self, z):
        x = self.decoder.conv_in(self.post_quant_conv(z))
        x = self.decoder.mid_block(x)
        for blk in self.decoder.up_blocks:
            x = blk(x)
        x = self.decoder.conv_out(F.silu(self.decoder.conv_norm_out(x)))
        return x.clamp(-1.0, 1.0)

    def forward(self, z):
        return self.decode_raw_latent(z)


def load_flux2_vae_decoder(vae_path):
    vae = Flux2VAEDecoderSmall().eval()
    sd = {}
    with SafeTensorsMmap(vae_path) as st:
        sd["bn_mean"] = st.get_raw("bn.running_mean").float()
        sd["bn_var"] = st.get_raw("bn.running_var").float()
        for k in st.keys():
            if k.startswith("decoder.") or k.startswith("post_quant_conv."):
                sd[k] = st.get_raw(k).float()
    vae.load_state_dict(sd, strict=True)
    return vae
