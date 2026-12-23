import math
import torch
import torch.nn as nn
import torch.nn.functional as F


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


def moss_attention(q, k, v, rope, heads):
    shape = (q.shape[0], q.shape[1], heads, q.shape[2] // heads)
    q = moss_rotate(q.reshape(shape), rope).transpose(1, 2)
    k = moss_rotate(k.reshape(shape), rope).transpose(1, 2)
    v = v.reshape(shape).transpose(1, 2)
    return F.scaled_dot_product_attention(q.to(v.dtype), k.to(v.dtype), v).transpose(1, 2).flatten(2)


class MossDiTBlock(nn.Module):
    def __init__(self, dim=256, ffn_dim=768, heads=8):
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

    def forward(self, x, rope, modulation):
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unbind(1)
        y = self.norm1(x) * (1 + scale_a[:, None]) + shift_a[:, None]
        dtype = self.proj["q"].weight.dtype
        y = y.to(dtype)
        q = self.q_norm(self.proj["q"](y).unflatten(-1, (self.heads, -1))).flatten(2)
        k = self.k_norm(self.proj["k"](y).unflatten(-1, (self.heads, -1))).flatten(2)
        x = x + self.proj["o"](moss_attention(q, k, self.proj["v"](y), rope, self.heads)) * gate_a[:, None]
        y = self.norm2(x) * (1 + scale_f[:, None]) + shift_f[:, None]
        hidden, gate = self.proj["ffn_up_gate"](y.to(dtype)).chunk(2, -1)
        return x + self.proj["ffn_down"](moss_situ(hidden, gate)) * gate_f[:, None]


class MossRoPEAndTime(nn.Module):
    def __init__(self, dim=256, heads=8, freq_dim=256, height=4, width=4, text_len=16, base=10000.0):
        super().__init__()
        self.dim = dim
        self.head_dim = dim // heads
        self.num_bands = self.head_dim // 8
        self.freq_dim = freq_dim
        self.height = height
        self.width = width
        self.text_len = text_len
        exponent = torch.arange(self.num_bands, dtype=torch.float32) / self.num_bands
        self.register_buffer("bands", 1.0 / (base ** exponent))
        self.time_mlp = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.mod_proj = nn.Linear(dim, 6 * dim)

    def forward(self, timestep):
        half = self.freq_dim // 2
        freq = 10000.0 ** (-torch.arange(half, device=timestep.device, dtype=torch.float64) / half)
        phase = timestep.double().reshape(-1, 1) * freq
        emb = torch.cat((phase.cos(), phase.sin()), -1).float()
        t = self.time_mlp(emb.to(self.time_mlp[0].weight.dtype)).float()
        mod = self.mod_proj(t.to(self.mod_proj.weight.dtype)).view(timestep.shape[0], 6, self.dim)
        h, w = torch.meshgrid(
            torch.arange(self.height, device=timestep.device),
            torch.arange(self.width, device=timestep.device),
            indexing="ij",
        )
        img = torch.stack((torch.zeros_like(h), torch.full_like(h, self.text_len), h, w), -1).flatten(0, 1).float()
        img_h = img[:, 2:3] - (self.height - 1) / 2.0
        img_w = img[:, 3:4] - (self.width - 1) / 2.0
        img = torch.cat((img[:, :2], img_h, img_w), -1)
        txt = torch.cat((
            torch.zeros(self.text_len, 1, device=timestep.device),
            torch.arange(self.text_len, device=timestep.device, dtype=torch.float32).unsqueeze(-1),
            torch.zeros(self.text_len, 2, device=timestep.device),
        ), -1)
        rphase = torch.cat((img, txt), 0).unsqueeze(-1) * self.bands
        rope = torch.cat((rphase.sin(), rphase.cos()), -2).flatten(-2).unsqueeze(0)
        return rope, mod


class MossQwen35HybridBlock(nn.Module):
    def __init__(self, hidden=256, intermediate=768, num_heads=8, kv_heads=2, head_dim=32, conv_k=4):
        super().__init__()
        self.num_heads = num_heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.norm1 = MossRMSNorm(hidden)
        self.norm2 = MossRMSNorm(hidden)
        self.lin_in = nn.Linear(hidden, hidden * 2, bias=False)
        self.conv1d = nn.Conv1d(hidden, hidden, kernel_size=conv_k, groups=hidden, padding=conv_k - 1)
        self.lin_gate = nn.Linear(hidden, hidden, bias=False)
        self.lin_out = nn.Linear(hidden, hidden, bias=False)
        self.q_proj = nn.Linear(hidden, num_heads * head_dim * 2, bias=False)
        self.k_proj = nn.Linear(hidden, kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden, bias=False)
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x):
        h = self.norm1(x)
        seq_len = h.shape[1]
        u, z = self.lin_in(h).chunk(2, dim=-1)
        c = self.conv1d(u.transpose(1, 2))[:, :, :seq_len].transpose(1, 2)
        c = F.silu(c)
        g = torch.sigmoid(self.lin_gate(h))
        decay = torch.cumsum(g, dim=1)
        lin_state = c * torch.sigmoid(z) * (decay / (seq_len + 1.0))
        x = x + self.lin_out(lin_state)
        h2 = self.norm2(x)
        qg = self.q_proj(h2).view(h2.shape[0], seq_len, self.num_heads, self.head_dim * 2)
        q, og = qg.chunk(2, dim=-1)
        k = self.k_proj(h2).view(h2.shape[0], seq_len, self.kv_heads, self.head_dim)
        v = self.v_proj(h2).view(h2.shape[0], seq_len, self.kv_heads, self.head_dim)
        groups = self.num_heads // self.kv_heads
        k = k.repeat_interleave(groups, dim=2)
        v = v.repeat_interleave(groups, dim=2)
        attn = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        attn = (attn.transpose(1, 2) * torch.sigmoid(og)).reshape(h2.shape[0], seq_len, -1)
        x = x + self.o_proj(attn)
        return x + self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MossFlux2VAEBlock(nn.Module):
    def __init__(self, in_ch=96, out_ch=96, groups=32):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch, eps=1e-6)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_ch, eps=1e-6)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.mid_norm = nn.GroupNorm(groups, out_ch, eps=1e-6)
        self.mid_q = nn.Conv2d(out_ch, out_ch, kernel_size=1)
        self.mid_k = nn.Conv2d(out_ch, out_ch, kernel_size=1)
        self.mid_v = nn.Conv2d(out_ch, out_ch, kernel_size=1)
        self.mid_out = nn.Conv2d(out_ch, out_ch, kernel_size=1)

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        x = x + h
        m = self.mid_norm(x)
        b, c, ht, wd = m.shape
        q = self.mid_q(m).flatten(2).transpose(1, 2)
        k = self.mid_k(m).flatten(2).transpose(1, 2)
        v = self.mid_v(m).flatten(2).transpose(1, 2)
        a = F.scaled_dot_product_attention(q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1))
        a = a.squeeze(1).transpose(1, 2).reshape(b, c, ht, wd)
        x = x + self.mid_out(a)
        return F.interpolate(x, scale_factor=2.0, mode="nearest")


class Krea2RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        dtype = x.dtype
        out = F.rms_norm(x.float(), (self.dim,), weight=self.weight + 1.0, eps=self.eps)
        return out.to(dtype)


def krea2_apply_rope(x, cos, sin):
    cos = cos.unsqueeze(0).unsqueeze(2)
    sin = sin.unsqueeze(0).unsqueeze(2)
    x_real, x_imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
    x_rot = torch.stack((-x_imag, x_real), dim=-1).flatten(-2)
    return x * cos + x_rot * sin


class Krea2Attention(nn.Module):
    def __init__(self, hidden_size=256, num_heads=8, num_kv_heads=2, eps=1e-5):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads
        self.to_q = nn.Linear(hidden_size, self.head_dim * num_heads, bias=False)
        self.to_k = nn.Linear(hidden_size, self.head_dim * num_kv_heads, bias=False)
        self.to_v = nn.Linear(hidden_size, self.head_dim * num_kv_heads, bias=False)
        self.to_gate = nn.Linear(hidden_size, hidden_size, bias=False)
        self.norm_q = Krea2RMSNorm(self.head_dim, eps=eps)
        self.norm_k = Krea2RMSNorm(self.head_dim, eps=eps)
        self.to_out = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x, cos=None, sin=None, attn_mask=None):
        q = self.norm_q(self.to_q(x).unflatten(-1, (self.num_heads, self.head_dim)))
        k = self.norm_k(self.to_k(x).unflatten(-1, (self.num_kv_heads, self.head_dim)))
        v = self.to_v(x).unflatten(-1, (self.num_kv_heads, self.head_dim))
        gate = self.to_gate(x)
        if cos is not None and sin is not None:
            q = krea2_apply_rope(q, cos, sin)
            k = krea2_apply_rope(k, cos, sin)
        groups = self.num_heads // self.num_kv_heads
        if groups > 1:
            k = k.repeat_interleave(groups, dim=2)
            v = v.repeat_interleave(groups, dim=2)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=attn_mask
        ).transpose(1, 2).flatten(2, 3)
        return self.to_out(out * torch.sigmoid(gate))


class Krea2SwiGLU(nn.Module):
    def __init__(self, dim=256, hidden_dim=1024):
        super().__init__()
        self.gate = nn.Linear(dim, hidden_dim, bias=False)
        self.up = nn.Linear(dim, hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Krea2DiTBlock(nn.Module):
    def __init__(self, hidden_size=256, intermediate_size=1024, num_heads=8, num_kv_heads=2, eps=1e-5):
        super().__init__()
        self.scale_shift_table = nn.Parameter(torch.zeros(6, hidden_size))
        self.norm1 = Krea2RMSNorm(hidden_size, eps=eps)
        self.norm2 = Krea2RMSNorm(hidden_size, eps=eps)
        self.attn = Krea2Attention(hidden_size, num_heads, num_kv_heads, eps=eps)
        self.ff = Krea2SwiGLU(hidden_size, intermediate_size)

    def forward(self, x, temb, cos, sin, attn_mask):
        modulation = temb.unflatten(-1, (6, -1)) + self.scale_shift_table
        prescale, preshift, pregate, postscale, postshift, postgate = modulation.unbind(-2)
        attn_out = self.attn(
            (1.0 + prescale) * self.norm1(x) + preshift, cos=cos, sin=sin, attn_mask=attn_mask
        )
        x = x + pregate * attn_out
        ff_out = self.ff((1.0 + postscale) * self.norm2(x) + postshift)
        return x + postgate * ff_out


class Krea2TextFusionModule(nn.Module):
    def __init__(self, num_text_layers=12, dim=128, num_heads=4, num_kv_heads=4, intermediate_size=384, eps=1e-5):
        super().__init__()
        self.l_norm1 = Krea2RMSNorm(dim, eps=eps)
        self.l_attn = Krea2Attention(dim, num_heads, num_kv_heads, eps=eps)
        self.l_norm2 = Krea2RMSNorm(dim, eps=eps)
        self.l_ff = Krea2SwiGLU(dim, intermediate_size)
        self.projector = nn.Linear(num_text_layers, 1, bias=False)
        self.r_norm1 = Krea2RMSNorm(dim, eps=eps)
        self.r_attn = Krea2Attention(dim, num_heads, num_kv_heads, eps=eps)
        self.r_norm2 = Krea2RMSNorm(dim, eps=eps)
        self.r_ff = Krea2SwiGLU(dim, intermediate_size)

    def forward(self, enc, mask):
        b, s, n_layers, d = enc.shape
        h = enc.reshape(b * s, n_layers, d)
        h = h + self.l_attn(self.l_norm1(h))
        h = h + self.l_ff(self.l_norm2(h))
        h = h.reshape(b, s, n_layers, d).permute(0, 1, 3, 2)
        h = self.projector(h).squeeze(-1)
        h = h + self.r_attn(self.r_norm1(h), attn_mask=mask)
        return h + self.r_ff(self.r_norm2(h))


class Krea2VAEBlock(nn.Module):
    def __init__(self, ch=96, groups=32):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, ch, eps=1e-6)
        self.conv1 = nn.Conv3d(ch, ch, kernel_size=3, padding=(0, 1, 1))
        self.norm2 = nn.GroupNorm(groups, ch, eps=1e-6)
        self.conv2 = nn.Conv3d(ch, ch, kernel_size=3, padding=(0, 1, 1))

    def forward(self, x):
        h = F.pad(F.silu(self.norm1(x)), (0, 0, 0, 0, 2, 0))
        h = self.conv1(h)
        h = F.pad(F.silu(self.norm2(h)), (0, 0, 0, 0, 2, 0))
        h = self.conv2(h)
        return x + h


def build_proxy_suite():
    torch.manual_seed(42)
    b, seq, dim, heads = 1, 32, 256, 8
    rope_mod = MossRoPEAndTime(dim=dim, heads=heads, freq_dim=256, height=4, width=4, text_len=16).eval()
    t_in = torch.tensor([0.5], dtype=torch.float32)
    rope_ex, mod_ex = rope_mod(t_in)
    rope_ex = rope_ex.detach()
    mod_ex = mod_ex.detach()
    x_moss = torch.randn(b, seq, dim)
    k_cos = torch.cos(torch.randn(seq, 32))
    k_sin = torch.sin(torch.randn(seq, 32))
    k_mask = torch.ones(b, 1, 1, seq, dtype=torch.bool)
    return [
        ("moss_dit_block", MossDiTBlock(dim=dim, ffn_dim=768, heads=heads).eval(), (x_moss, rope_ex, mod_ex), True),
        ("moss_rope_time", rope_mod, (t_in,), False),
        ("moss_te_hybrid", MossQwen35HybridBlock(hidden=dim, intermediate=768, num_heads=8, kv_heads=2, head_dim=32).eval(), (x_moss,), True),
        ("moss_vae_block", MossFlux2VAEBlock(in_ch=96, out_ch=96, groups=32).eval(), (torch.randn(1, 96, 16, 16),), True),
        ("krea2_dit_block", Krea2DiTBlock(hidden_size=dim, intermediate_size=1024, num_heads=8, num_kv_heads=2).eval(), (x_moss, torch.randn(1, 1, 6 * dim), k_cos, k_sin, k_mask), True),
        ("krea2_text_fusion", Krea2TextFusionModule(num_text_layers=12, dim=128, num_heads=4, num_kv_heads=4, intermediate_size=384).eval(), (torch.randn(1, 16, 12, 128), torch.ones(1, 1, 1, 16, dtype=torch.bool)), True),
        ("krea2_vae_block", Krea2VAEBlock(ch=96, groups=32).eval(), (torch.randn(1, 96, 1, 16, 16),), True),
    ]


def build_realwidth_moss_block():
    torch.manual_seed(42)
    dim, ffn_dim, heads, seq = 3072, 8192, 24, 64
    head_dim = dim // heads
    m = MossDiTBlock(dim=dim, ffn_dim=ffn_dim, heads=heads).eval().half()
    x = torch.randn(1, seq, dim, dtype=torch.float16)
    rope = torch.randn(1, seq, head_dim, dtype=torch.float16)
    mod = torch.randn(1, 6, dim, dtype=torch.float16)
    return m, (x, rope, mod)


def dummy_angle_scale():
    return math.sqrt(2.0)
