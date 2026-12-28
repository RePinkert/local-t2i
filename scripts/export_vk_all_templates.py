import argparse
import gc
import gzip
import hashlib
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "src" / "apk" / "node" / "assets" / "templates"
TEXT_LEN = 384
LORA_BYPASS_RANK = 16

TIERS = [
    ("512", "512 \u5feb\u901f", 1024, 1024 + TEXT_LEN, 256),
    ("768", "768 \u5747\u8861", 2304, 2304 + TEXT_LEN, 256),
    ("1024", "1K \u9ad8\u6e05", 4096, 4096 + TEXT_LEN, 192),
    ("fhd", "FHD \u5168\u9ad8\u6e05", 8192, 8192 + TEXT_LEN, 1024),
    ("2k", "2K \u8d85\u6e05", 12288, 12288 + TEXT_LEN, 1024),
]

QUANTS = ("int4_wo_g128", "w4a8_g128")


class MossRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight


class QwenRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * (1.0 + self.weight)


class QwenRMSNormGated(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x, gate):
        y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return (y.to(x.dtype) * self.weight) * F.silu(gate.to(x.dtype))


def moss_situ(hidden, gate):
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


def moss_rotate(x, rope):
    sin, cos = rope.chunk(2, -1)
    sin = torch.cat((sin, sin), -1).unsqueeze(-2)
    cos = torch.cat((cos, cos), -1).unsqueeze(-2)
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


def _moss_attn_qchunk(q, k, v, rope, heads, mask, q_chunk, fp16_sdpa=False):
    b, s, d = q.shape
    hd = d // heads
    shape = (b, s, heads, hd)
    out_dt = v.dtype
    sdpa_dt = torch.float16 if fp16_sdpa else out_dt
    qh = moss_rotate(q.reshape(shape), rope).transpose(1, 2).to(sdpa_dt)
    kh = moss_rotate(k.reshape(shape), rope).transpose(1, 2).to(sdpa_dt)
    vh = v.reshape(shape).transpose(1, 2).to(sdpa_dt)
    if s <= q_chunk:
        return F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask).transpose(1, 2).flatten(2).to(out_dt)
    outs = []
    for start in range(0, s, q_chunk):
        end = min(start + q_chunk, s)
        outs.append(F.scaled_dot_product_attention(qh[:, :, start:end, :], kh, vh, attn_mask=mask))
    return torch.cat(outs, dim=2).transpose(1, 2).flatten(2).to(out_dt)


def _apply_head_rmsnorm_safe(norm_mod, x, heads, max_rows=2112):
    b, s, d = x.shape
    if s * heads <= 60000:
        return norm_mod(x.unflatten(-1, (heads, -1))).flatten(2)
    outs = []
    for i in range(0, s, max_rows):
        outs.append(norm_mod(x[:, i : i + max_rows, :].unflatten(-1, (heads, -1))).flatten(2))
    return torch.cat(outs, dim=1)


class MossTextBlock(nn.Module):
    def __init__(self, dim=3072, ffn_dim=8192, heads=24):
        super().__init__()
        self.heads = heads
        self.norm1 = MossRMSNorm(dim)
        self.norm2 = MossRMSNorm(dim)
        self.q_norm = MossRMSNorm(dim // heads)
        self.k_norm = MossRMSNorm(dim // heads)
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.ffn_gate = nn.Linear(dim, ffn_dim, bias=True)
        self.ffn_up = nn.Linear(dim, ffn_dim, bias=True)
        self.ffn_down = nn.Linear(ffn_dim, dim, bias=True)

    def forward(self, x, rope, mask):
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = self.q_norm(q.unflatten(-1, (self.heads, -1))).flatten(2)
        k = self.k_norm(k.unflatten(-1, (self.heads, -1))).flatten(2)
        x = x + self.proj(_moss_attn_qchunk(q, k, v, rope, self.heads, mask, 512))
        y = self.norm2(x)
        return x + self.ffn_down(moss_situ(self.ffn_up(y), self.ffn_gate(y)))


class MossTextEmbedder(nn.Module):
    def __init__(self, text_dim=4096, dim=3072, ffn_dim=8192, heads=24):
        super().__init__()
        self.proj = nn.Linear(text_dim, dim, bias=True)
        self.blocks = nn.ModuleList([MossTextBlock(dim, ffn_dim, heads) for _ in range(2)])

    def forward(self, x, rope, mask):
        x = self.proj(x)
        for blk in self.blocks:
            x = blk(x, rope, mask)
        return x


class MossDiTStem(nn.Module):
    def __init__(self, dim=3072, ffn_dim=8192, heads=24, text_dim=4096, latent_ch=128):
        super().__init__()
        self.video_embedder = nn.Linear(latent_ch, dim, bias=True)
        self.text_embedder = MossTextEmbedder(text_dim, dim, ffn_dim, heads)
        self.time_embedding = nn.Sequential(
            nn.Linear(256, dim, bias=True),
            nn.SiLU(),
            nn.Linear(dim, dim, bias=True),
        )
        self.shared_block_modulation = nn.Linear(dim, 6 * dim, bias=True)
        self.video_head_modulation = nn.Linear(dim, 2 * dim, bias=True)
        half = 128
        freqs = torch.exp(-math.log(10000.0) * torch.arange(0, half, dtype=torch.float32) / half)
        self.register_buffer("time_freqs", freqs, persistent=False)

    def forward(self, latents, timestep, text_emb, txt_rope, txt_mask):
        args = timestep[:, None].float() * self.time_freqs[None]
        t_emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        vec = self.time_embedding(t_emb)
        mod = self.shared_block_modulation(vec).reshape(1, 6, 3072)
        head_mod = self.video_head_modulation(vec).reshape(1, 2, 3072)
        vid = self.video_embedder(latents.flatten(2).transpose(1, 2))
        txt = self.text_embedder(text_emb, txt_rope, txt_mask)
        return torch.cat([vid, txt], dim=1), mod, head_mod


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

    def forward(self, x, rope, modulation, attn_bias):
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unbind(1)
        y = self.norm1(x) * (1.0 + scale_a[:, None]) + shift_a[:, None]
        q = _apply_head_rmsnorm_safe(self.q_norm, self.proj["q"](y), self.heads)
        k = _apply_head_rmsnorm_safe(self.k_norm, self.proj["k"](y), self.heads)
        x = x + self.proj["o"](_moss_attn_qchunk(q, k, self.proj["v"](y), rope, self.heads, attn_bias, self.q_chunk, fp16_sdpa=True)) * gate_a[:, None]
        y = self.norm2(x) * (1.0 + scale_f[:, None]) + shift_f[:, None]
        hidden, gate = self.proj["ffn_up_gate"](y).chunk(2, -1)
        return x + self.proj["ffn_down"](moss_situ(hidden, gate)) * gate_f[:, None]


class MossDiTChunkQ(nn.Module):
    def __init__(self, count, q_chunk, dim=3072, ffn_dim=8192, heads=24):
        super().__init__()
        self.blocks = nn.ModuleList([MossDiTBlockQChunk(q_chunk, dim, ffn_dim, heads) for _ in range(count)])

    def forward(self, x, rope, mod, mask):
        attn_bias = torch.where(
            mask,
            torch.zeros((), dtype=torch.float16, device=mask.device),
            torch.full((), -1e4, dtype=torch.float16, device=mask.device),
        )
        for blk in self.blocks:
            x = blk(x, rope, mod, attn_bias)
        return x


class LoraLinearBypass(nn.Module):
    def __init__(self, in_d, out_d, rank=LORA_BYPASS_RANK):
        super().__init__()
        self.base = nn.Linear(in_d, out_d, bias=False)
        self.lora_down = nn.Linear(in_d, rank, bias=False, dtype=torch.float16)
        self.lora_up = nn.Linear(rank, out_d, bias=False, dtype=torch.float16)

    def forward(self, x):
        return self.base(x) + self.lora_up(self.lora_down(x.to(torch.float16))).to(x.dtype)


class MossDiTBlockLoraQChunk(nn.Module):
    def __init__(self, q_chunk, rank=LORA_BYPASS_RANK, dim=3072, ffn_dim=8192, heads=24):
        super().__init__()
        self.heads = heads
        self.q_chunk = q_chunk
        self.norm1 = MossRMSNorm(dim)
        self.norm2 = MossRMSNorm(dim)
        self.q_norm = MossRMSNorm(dim // heads)
        self.k_norm = MossRMSNorm(dim // heads)
        self.proj = nn.ModuleDict({
            "q": LoraLinearBypass(dim, dim, rank),
            "k": LoraLinearBypass(dim, dim, rank),
            "v": LoraLinearBypass(dim, dim, rank),
            "o": LoraLinearBypass(dim, dim, rank),
            "ffn_up_gate": LoraLinearBypass(dim, 2 * ffn_dim, rank),
            "ffn_down": LoraLinearBypass(ffn_dim, dim, rank),
        })

    def forward(self, x, rope, modulation, attn_bias):
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unbind(1)
        y = self.norm1(x) * (1.0 + scale_a[:, None]) + shift_a[:, None]
        q = _apply_head_rmsnorm_safe(self.q_norm, self.proj["q"](y), self.heads)
        k = _apply_head_rmsnorm_safe(self.k_norm, self.proj["k"](y), self.heads)
        x = x + self.proj["o"](_moss_attn_qchunk(q, k, self.proj["v"](y), rope, self.heads, attn_bias, self.q_chunk, fp16_sdpa=True)) * gate_a[:, None]
        y = self.norm2(x) * (1.0 + scale_f[:, None]) + shift_f[:, None]
        hidden, gate = self.proj["ffn_up_gate"](y).chunk(2, -1)
        return x + self.proj["ffn_down"](moss_situ(hidden, gate)) * gate_f[:, None]


class MossDiTChunkLoraQ(nn.Module):
    def __init__(self, count, q_chunk, rank=LORA_BYPASS_RANK, dim=3072, ffn_dim=8192, heads=24):
        super().__init__()
        self.blocks = nn.ModuleList([MossDiTBlockLoraQChunk(q_chunk, rank, dim, ffn_dim, heads) for _ in range(count)])

    def forward(self, x, rope, mod, mask):
        attn_bias = torch.where(
            mask,
            torch.zeros((), dtype=torch.float16, device=mask.device),
            torch.full((), -1e4, dtype=torch.float16, device=mask.device),
        )
        for blk in self.blocks:
            x = blk(x, rope, mod, attn_bias)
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


def _softplus_vk(x):
    ax = torch.abs(x)
    u = torch.exp(0.0 - ax)
    z = u / (2.0 + u)
    z2 = z * z
    ln1pu = 2.0 * z * (1.0 + z2 * ((1.0 / 3.0) + z2 * ((1.0 / 5.0) + z2 * ((1.0 / 7.0) + z2 * (1.0 / 9.0)))))
    return torch.clamp(x, min=0.0) + ln1pu


def _invert_unit_lower_64(m, eye2):
    bhc = m.shape[0]
    diag2 = torch.cat([m[:, 2 * p : 2 * p + 2, 2 * p : 2 * p + 2].unsqueeze(1) for p in range(32)], dim=1)
    inv = eye2 - diag2
    for k in (2, 4, 8, 16, 32):
        n_pairs = 64 // (2 * k)
        inv_pair = inv.reshape(bhc * n_pairs, 2, k, k)
        inv00 = inv_pair[:, 0]
        inv11 = inv_pair[:, 1]
        l10 = torch.cat(
            [m[:, (2 * p + 1) * k : (2 * p + 2) * k, (2 * p) * k : (2 * p + 1) * k].unsqueeze(1) for p in range(n_pairs)],
            dim=1,
        ).reshape(bhc * n_pairs, k, k)
        inv10 = 0.0 - torch.bmm(torch.bmm(inv11, l10), inv00)
        zeros = inv00 * 0.0
        top = torch.cat([inv00, zeros], dim=-1)
        bot = torch.cat([inv10, inv11], dim=-1)
        inv = torch.cat([top, bot], dim=-2).reshape(bhc, n_pairs, 2 * k, 2 * k)
    return inv.reshape(bhc, 64, 64)


class Qwen35DeltaNet(nn.Module):
    def __init__(self, hidden=4096, num_k=16, num_v=32, hd=128, conv_k=4, chunk_size=64):
        super().__init__()
        self.num_k = num_k
        self.num_v = num_v
        self.hd = hd
        self.k_dim = num_k * hd
        self.v_dim = num_v * hd
        self.chunk_size = chunk_size
        conv_dim = self.k_dim * 2 + self.v_dim
        self.in_proj_qkv = nn.Linear(hidden, conv_dim, bias=False)
        self.in_proj_z = nn.Linear(hidden, self.v_dim, bias=False)
        self.in_proj_b = nn.Linear(hidden, num_v, bias=False)
        self.in_proj_a = nn.Linear(hidden, num_v, bias=False)
        self.out_proj = nn.Linear(self.v_dim, hidden, bias=False)
        self.dt_bias = nn.Parameter(torch.zeros(num_v))
        self.A_log = nn.Parameter(torch.zeros(num_v))
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, kernel_size=conv_k, groups=conv_dim, padding=conv_k - 1, bias=False)
        self.norm = QwenRMSNormGated(hd)
        self.register_buffer("tril_strict", torch.tril(torch.ones(chunk_size, chunk_size, dtype=torch.float32), diagonal=-1), persistent=False)
        self.register_buffer("tril_incl", torch.tril(torch.ones(chunk_size, chunk_size, dtype=torch.float32), diagonal=0), persistent=False)
        self.register_buffer("triu_incl", torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.float32), diagonal=0), persistent=False)
        self.register_buffer("eye2", torch.eye(2, dtype=torch.float32), persistent=False)

    def _chunk_delta(self, query, key, value, g, beta):
        cs = self.chunk_size
        query = F.normalize(query, dim=-1)
        key = F.normalize(key, dim=-1)
        query = query.transpose(1, 2).float()
        key = key.transpose(1, 2).float()
        value = value.transpose(1, 2).float()
        beta = beta.transpose(1, 2).float()
        g = g.transpose(1, 2).float()

        b, h, s, kd = key.shape
        vd = value.shape[-1]
        n_chunks = s // cs
        bh = b * h
        bhc = bh * n_chunks
        query = query * (kd ** -0.5)
        v_beta = value * beta.unsqueeze(-1)
        k_beta = key * beta.unsqueeze(-1)

        q4 = query.reshape(bhc, cs, kd)
        k4 = key.reshape(bhc, cs, kd)
        kb4 = k_beta.reshape(bhc, cs, kd)
        vb4 = v_beta.reshape(bhc, cs, vd)
        g4 = torch.matmul(g.reshape(bhc, 1, cs), self.triu_incl).squeeze(1)

        g_diff = (g4.unsqueeze(-1) - g4.unsqueeze(-2)).clamp(max=0.0) * self.tril_incl
        decay_mask = torch.exp(g_diff) * self.tril_incl
        m_attn = (torch.bmm(kb4, k4.transpose(-1, -2)) * decay_mask) * self.tril_strict
        inv_mat = _invert_unit_lower_64(m_attn, self.eye2)

        val_chunks = torch.bmm(inv_mat, vb4).reshape(bh, n_chunks * cs, vd).split(cs, dim=1)
        kc_chunks = torch.bmm(inv_mat, kb4 * torch.exp(g4.clamp(max=0.0)).unsqueeze(-1)).reshape(bh, n_chunks * cs, kd).split(cs, dim=1)
        q_chunks = q4.reshape(bh, n_chunks * cs, kd).split(cs, dim=1)
        k_chunks = k4.reshape(bh, n_chunks * cs, kd).split(cs, dim=1)
        g_chunks = g4.reshape(bh, n_chunks * cs).split(cs, dim=1)
        dm_chunks = decay_mask.reshape(bh, n_chunks * cs, cs).split(cs, dim=1)

        state = torch.zeros(bh, kd, vd, dtype=torch.float32, device=query.device)
        outs = []
        for i in range(n_chunks):
            q_i = q_chunks[i]
            k_i = k_chunks[i]
            v_i = val_chunks[i]
            g_i = g_chunks[i]
            dm_i = dm_chunks[i]
            kc_i = kc_chunks[i]

            attn_i = torch.bmm(q_i, k_i.transpose(-1, -2)) * dm_i
            v_prime = torch.bmm(kc_i, state)
            v_new = v_i - v_prime
            attn_inter = torch.bmm(q_i * torch.exp(g_i.clamp(max=0.0)).unsqueeze(-1), state)
            outs.append(attn_inter + torch.bmm(attn_i, v_new))

            g_last = g_i[:, -1:]
            k_scaled = k_i * torch.exp((g_last - g_i).clamp(max=0.0)).unsqueeze(-1)
            state = state * torch.exp(g_last.clamp(max=0.0)).unsqueeze(-1) + torch.bmm(k_scaled.transpose(-1, -2), v_new)

        out = torch.cat(outs, dim=1).reshape(b, h, s, vd)
        return out.transpose(1, 2).contiguous()

    def forward(self, x):
        b, s, _ = x.shape
        proj = self.in_proj_qkv(x)
        z = self.in_proj_z(x)
        bb = self.in_proj_b(x)
        aa = self.in_proj_a(x)
        mixed = F.silu(self.conv1d(proj.transpose(1, 2))[:, :, :s]).transpose(1, 2)
        q, k, v = mixed.split([self.k_dim, self.k_dim, self.v_dim], dim=-1)
        g_decay = 0.0 - torch.exp(self.A_log.float())
        beta = torch.sigmoid(bb.float())
        g = g_decay * _softplus_vk(aa.float() + self.dt_bias.float())
        q = q.reshape(b, s, self.num_k, self.hd).repeat_interleave(self.num_v // self.num_k, dim=2)
        k = k.reshape(b, s, self.num_k, self.hd).repeat_interleave(self.num_v // self.num_k, dim=2)
        v = v.reshape(b, s, self.num_v, self.hd)
        out = self._chunk_delta(q, k, v, g, beta)
        out = self.norm(out.reshape(b * s * self.num_v, self.hd), z.reshape(b * s * self.num_v, self.hd))
        return self.out_proj(out.reshape(b, s, self.v_dim))


class Qwen35FullAttn(nn.Module):
    def __init__(self, hidden=4096, heads=16, kv_heads=4, hd=256, rot_dim=64, text_len=TEXT_LEN, theta=10000000.0):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.hd = hd
        self.rot_dim = rot_dim
        self.q_proj = nn.Linear(hidden, heads * hd * 2, bias=False)
        self.k_proj = nn.Linear(hidden, kv_heads * hd, bias=False)
        self.v_proj = nn.Linear(hidden, kv_heads * hd, bias=False)
        self.o_proj = nn.Linear(heads * hd, hidden, bias=False)
        self.q_norm = QwenRMSNorm(hd)
        self.k_norm = QwenRMSNorm(hd)
        inv_freq = 1.0 / (theta ** (torch.arange(0, rot_dim, 2, dtype=torch.float64) / rot_dim))
        pos = torch.arange(0, text_len, dtype=torch.float64)
        freqs = torch.outer(pos, inv_freq).float()
        cos = torch.cos(freqs)[None, None, :, :]
        sin = torch.sin(freqs)[None, None, :, :]
        self.register_buffer("rope_cos", torch.cat([cos, cos], dim=-1), persistent=False)
        self.register_buffer("rope_sin", torch.cat([sin, sin], dim=-1), persistent=False)

    def _rot(self, t):
        r = t[..., : self.rot_dim]
        p = t[..., self.rot_dim :]
        a, b = r.chunk(2, dim=-1)
        rot = r * self.rope_cos + torch.cat([-b, a], dim=-1) * self.rope_sin
        return torch.cat([rot, p], dim=-1)

    def forward(self, x):
        b, s, _ = x.shape
        qg = self.q_proj(x).reshape(b, s, self.heads, self.hd * 2)
        q, gate = qg[..., : self.hd], qg[..., self.hd :]
        gate = gate.reshape(b, s, self.heads * self.hd)
        k = self.k_proj(x).reshape(b, s, self.kv_heads, self.hd)
        v = self.v_proj(x).reshape(b, s, self.kv_heads, self.hd)
        q = self._rot(self.q_norm(q).transpose(1, 2))
        k = self._rot(self.k_norm(k).transpose(1, 2))
        v = v.transpose(1, 2)
        rep = self.heads // self.kv_heads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).reshape(b, s, self.heads * self.hd) * torch.sigmoid(gate)
        return self.o_proj(out)


class Qwen35MLP(nn.Module):
    def __init__(self, hidden=4096, inter=12288):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen35Layer(nn.Module):
    def __init__(self, is_full_attn, text_len=TEXT_LEN):
        super().__init__()
        self.is_full_attn = is_full_attn
        if is_full_attn:
            self.self_attn = Qwen35FullAttn(text_len=text_len)
        else:
            self.linear_attn = Qwen35DeltaNet()
        self.mlp = Qwen35MLP()
        self.input_layernorm = QwenRMSNorm(4096)
        self.post_attention_layernorm = QwenRMSNorm(4096)

    def forward(self, x):
        h = self.self_attn(self.input_layernorm(x)) if self.is_full_attn else self.linear_attn(self.input_layernorm(x))
        x = x + h
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen35Chunk(nn.Module):
    def __init__(self, has_final_norm=False, text_len=TEXT_LEN):
        super().__init__()
        self.layers = nn.ModuleList([
            Qwen35Layer(is_full_attn=(i == 3), text_len=text_len) for i in range(4)
        ])
        self.norm = QwenRMSNorm(4096) if has_final_norm else None

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        if self.norm is not None:
            x = self.norm(x)
        return x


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
    if model_kind in ("dit_chunk", "dit_chunk_lora"):
        parts = param_name.split(".")
        if parts[0] == "blocks":
            li = int(parts[1])
            rest = ".".join(parts[2:])
            if rest.endswith(".base.weight"):
                rest = rest[:-len(".base.weight")] + ".weight"
            if rest == "proj.q.weight":
                return ("layers.{L}.proj.q.weight", "layers.{L}.proj.qkv.weight", li, 0, 3072)
            if rest == "proj.k.weight":
                return ("layers.{L}.proj.k.weight", "layers.{L}.proj.qkv.weight", li, 3072, 3072)
            if rest == "proj.v.weight":
                return ("layers.{L}.proj.v.weight", "layers.{L}.proj.qkv.weight", li, 6144, 3072)
            if rest == "proj.q.lora_up.weight":
                return ("layers.{L}.proj.q.lora_up.weight", "layers.{L}.proj.qkv.lora_up.weight", li, 0, 3072)
            if rest == "proj.k.lora_up.weight":
                return ("layers.{L}.proj.k.lora_up.weight", "layers.{L}.proj.qkv.lora_up.weight", li, 3072, 3072)
            if rest == "proj.v.lora_up.weight":
                return ("layers.{L}.proj.v.lora_up.weight", "layers.{L}.proj.qkv.lora_up.weight", li, 6144, 3072)
            if rest == "proj.q.lora_down.weight":
                return ("layers.{L}.proj.q.lora_down.weight", "layers.{L}.proj.qkv.lora_down.weight", li, 0, 0)
            if rest == "proj.k.lora_down.weight":
                return ("layers.{L}.proj.k.lora_down.weight", "layers.{L}.proj.qkv.lora_down.weight", li, 0, 0)
            if rest == "proj.v.lora_down.weight":
                return ("layers.{L}.proj.v.lora_down.weight", "layers.{L}.proj.qkv.lora_down.weight", li, 0, 0)
            return (f"layers.{{L}}.{rest}", "", li, 0, 0)
    if model_kind == "qwen35_te":
        parts = param_name.split(".")
        if parts[0] == "layers":
            li = int(parts[1])
            rest = ".".join(parts[2:])
            return (f"layers.{{L}}.{rest}", "", li, 0, 0)
        return (param_name, "", -1, 0, 0)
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

        if pname.endswith(".lora_down.weight") or pname.endswith(".lora_up.weight"):
            tr = "lora_down_f16" if pname.endswith(".lora_down.weight") else "lora_up_f16"
            ba = ta.to(torch.float16).contiguous().numpy().astype("<f2").tobytes()
            del ta
            hits = _find_all_slots_single(buf_a, ba)
            if len(hits) != 1:
                raise RuntimeError(f"Single-export lora slot {pname} ({tr}) hits={len(hits)}")
            off = hits[0]
            if covered[off : off + len(ba)].any():
                raise RuntimeError(f"Overlapping lora slot {pname} ({tr}) off={off}")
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
                "pad_to": 0,
            })
            continue

        raw_f32_len = int(ta.numel()) * 4
        candidates = [
            ("f32_raw", ta.float().contiguous().numpy().astype("<f4").tobytes(), 0),
            ("f32_plus1_raw", (ta.float() + 1.0).contiguous().numpy().astype("<f4").tobytes(), 0),
            ("neg_exp_f32", (-torch.exp(ta.float())).contiguous().numpy().astype("<f4").tobytes(), 0),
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
    if model_kind == "dit_chunk_lora":
        expected_slots = layer_count * ((22 if quant == "w4a8_g128" else 16) + 12)
        if len(slots) != expected_slots:
            raise RuntimeError(f"Unexpected lora slot count: got={len(slots)} exp={expected_slots}")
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


def build_template(name, model_kind, build_fn, inputs, quant, dynamic_shapes=None, layer_count=0, width=0, height=0, out_dir=OUT_DIR):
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
        "width": int(width),
        "height": int(height),
        "text_len": int(TEXT_LEN),
        "layer_count": int(layer_count),
    }
    entry = _pack_at2t_gz(out_path, buf_a, slots, meta, max_static_bytes=16 * 1024 * 1024)
    entry.update(meta)
    del buf_a
    gc.collect()
    return entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", default=["te", "stem", "head", "dit"])
    ap.add_argument("--quants", nargs="+", default=list(QUANTS))
    ap.add_argument("--tiers", nargs="+", default=[t[0] for t in TIERS])
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    idx_path = OUT_DIR / "templates_index.json"
    index = json.loads(idx_path.read_text(encoding="utf-8"))
    templates = index.setdefault("templates", {})
    out_entries = {}

    def save_index():
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(out_entries, indent=2) + "\n", encoding="utf-8")
            return
        index["text_len"] = int(TEXT_LEN)
        index["version"] = "3.3.0"
        index["template_version"] = "3.3.0"
        index["lora_bypass_rank"] = int(LORA_BYPASS_RANK)
        index["tiers"] = [
            {"id": tid, "label": lbl, "hw_cap": hw_c, "s_cap": s_c, "q_chunk": q_c}
            for tid, lbl, hw_c, s_c, q_c in TIERS
        ]
        idx_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")

    if "te" in args.only:
        te_in = (torch.randn(1, TEXT_LEN, 4096, dtype=torch.float32),)
        for quant in args.quants:
            templates[f"qwen35_c4_{quant}"] = build_template(
                f"qwen35_c4_{quant}",
                "qwen35_te",
                lambda: Qwen35Chunk(has_final_norm=False, text_len=TEXT_LEN),
                te_in,
                quant,
                layer_count=4,
            )
            save_index()
            templates[f"qwen35_c4_last_{quant}"] = build_template(
                f"qwen35_c4_last_{quant}",
                "qwen35_te",
                lambda: Qwen35Chunk(has_final_norm=True, text_len=TEXT_LEN),
                te_in,
                quant,
                layer_count=4,
            )
            save_index()

    if "stem" in args.only:
        h_dim = torch.export.Dim("h_lat", min=8, max=160)
        w_dim = torch.export.Dim("w_lat", min=8, max=160)
        stem_in = (
            torch.randn(1, 128, 32, 32, dtype=torch.float32),
            torch.tensor([500.0], dtype=torch.float32),
            torch.randn(1, TEXT_LEN, 4096, dtype=torch.float32),
            torch.randn(1, TEXT_LEN, 128, dtype=torch.float32),
            torch.ones(1, 1, 1, TEXT_LEN, dtype=torch.bool),
        )
        stem_dyn = ({2: h_dim, 3: w_dim}, None, None, None, None)
        for quant in args.quants:
            templates[f"moss_stem_dyn_{quant}"] = build_template(
                f"moss_stem_dyn_{quant}",
                "moss_stem",
                lambda: MossDiTStem(),
                stem_in,
                quant,
                dynamic_shapes=stem_dyn,
                layer_count=0,
            )
            save_index()

    if "head" in args.only:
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

    if "dit" in args.only:
        tier_map = {t[0]: t for t in TIERS}
        for tid in args.tiers:
            _, _, hw_cap, s_cap, q_chunk = tier_map[tid]
            dit_in = (
                torch.randn(1, s_cap, 3072, dtype=torch.float32),
                torch.randn(1, s_cap, 128, dtype=torch.float32),
                torch.randn(1, 6, 3072, dtype=torch.float32),
                torch.ones(1, 1, 1, s_cap, dtype=torch.bool),
            )
            for quant in args.quants:
                for cnt in (1, 8, 11):
                    name = f"moss_c{cnt}_t{tid}_{quant}"
                    existing = templates.get(name)
                    if args.skip_existing and existing and existing.get("text_len") == TEXT_LEN and (OUT_DIR / f"{name}.at2t.gz").is_file():
                        out_entries[name] = existing
                        print(f"[skip] {name}", flush=True)
                        continue
                    ent = build_template(
                        name,
                        "dit_chunk",
                        lambda c=cnt, qc=q_chunk: MossDiTChunkQ(c, qc),
                        dit_in,
                        quant,
                        layer_count=cnt,
                        width=hw_cap,
                        height=s_cap,
                    )
                    templates[name] = ent
                    out_entries[name] = ent
                    save_index()

    if "dit_lora" in args.only:
        tier_map = {t[0]: t for t in TIERS}
        for tid in args.tiers:
            _, _, hw_cap, s_cap, q_chunk = tier_map[tid]
            dit_in = (
                torch.randn(1, s_cap, 3072, dtype=torch.float32),
                torch.randn(1, s_cap, 128, dtype=torch.float32),
                torch.randn(1, 6, 3072, dtype=torch.float32),
                torch.ones(1, 1, 1, s_cap, dtype=torch.bool),
            )
            for quant in args.quants:
                for cnt in (1, 8, 11):
                    name = f"moss_c{cnt}_t{tid}_{quant}_lora_r{LORA_BYPASS_RANK}"
                    existing = templates.get(name)
                    if args.skip_existing and existing and existing.get("text_len") == TEXT_LEN and (OUT_DIR / f"{name}.at2t.gz").is_file():
                        out_entries[name] = existing
                        print(f"[skip] {name}", flush=True)
                        continue
                    ent = build_template(
                        name,
                        "dit_chunk_lora",
                        lambda c=cnt, qc=q_chunk: MossDiTChunkLoraQ(c, qc, LORA_BYPASS_RANK),
                        dit_in,
                        quant,
                        layer_count=cnt,
                        width=hw_cap,
                        height=s_cap,
                    )
                    ent["lora_rank"] = int(LORA_BYPASS_RANK)
                    templates[name] = ent
                    out_entries[name] = ent
                    save_index()

    save_index()
    print(f"[done] updated {idx_path} with {len(templates)} templates (TEXT_LEN={TEXT_LEN})", flush=True)


if __name__ == "__main__":
    main()
