import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SepConv1d(nn.Module):
    """Depthwise Separable Conv1d: depthwise k + pointwise 1x1."""

    def __init__(self, d, k=3):
        super().__init__()
        self.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.pw = nn.Conv1d(d, d, 1)

    def forward(self, x):
        return self.pw(self.dw(x.transpose(1, 2))).transpose(1, 2)


class ConvNeXtBlock(nn.Module):
    def __init__(self, d, r=3, k=7):
        super().__init__()
        self.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.norm = nn.LayerNorm(d)
        self.pw1 = nn.Linear(d, r * d)
        self.pw2 = nn.Linear(r * d, d)

    def forward(self, x):
        y = self.dw(x.transpose(1, 2)).transpose(1, 2)
        return x + self.pw2(F.gelu(self.pw1(self.norm(y))))


def rotary(x, pos):
    d = x.shape[-1]
    inv = 1.0 / (10000 ** (torch.arange(0, d, 2, device=x.device).float() / d))
    ang = pos[:, None].float() * inv[None]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, d, heads, ff, ada=False, rope=False, sep_k=0):
        super().__init__()
        self.h, self.rope = heads, rope
        self.n1 = nn.LayerNorm(d, elementwise_affine=not ada)
        self.n2 = nn.LayerNorm(d, elementwise_affine=not ada)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.f1, self.f2 = nn.Linear(d, ff), nn.Linear(ff, d)
        self.ada = nn.Linear(d, 6 * d) if ada else None
        self.sep = SepConv1d(d, sep_k) if sep_k > 0 else None

    def forward(self, x, mask=None, t=None):
        B, T, D = x.shape
        if self.ada is not None:
            s1, b1, g1, s2, b2, g2 = self.ada(F.silu(t))[:, None].chunk(6, -1)
        else:
            s1 = b1 = s2 = b2 = 0
            g1 = g2 = 1
        h = self.n1(x) * (1 + s1) + b1
        if self.sep is not None:
            h = h + self.sep(h)
        q, k, v = self.qkv(h).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        if self.rope:
            pos = torch.arange(T, device=x.device)
            q, k = rotary(q, pos), rotary(k, pos)
        am = None if mask is None else mask[:, None, None, :]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=am)
        x = x + g1 * self.o(a.transpose(1, 2).reshape(B, T, D))
        h = self.n2(x) * (1 + s2) + b2
        return x + g2 * self.f2(F.gelu(self.f1(h)))


class TextEncoder(nn.Module):
    def __init__(self, vocab=100, d=256, n_spk=4):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.spk = nn.Embedding(n_spk, d)
        self.conv = nn.ModuleList(ConvNeXtBlock(d) for _ in range(4))
        self.tr = nn.ModuleList(Block(d, 4, 1024) for _ in range(2))
        self.out = nn.Linear(d, d)

    def forward(self, txt, spk, mask):
        x = self.emb(txt) + self.spk(spk)[:, None]
        for b in self.conv:
            x = b(x)
        for b in self.tr:
            x = b(x, mask)
        return self.out(x)


class DurationPredictor(nn.Module):
    def __init__(self, d=256):
        super().__init__()
        self.c1 = SepConv1d(d, k=3)
        self.c2 = SepConv1d(d, k=3)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.out = nn.Linear(d, 1)

    def forward(self, x):
        x = self.n1(F.relu(self.c1(x)))
        x = self.n2(F.relu(self.c2(x)))
        return self.out(x).squeeze(-1)  # log(durasi dalam frame)


def length_regulate(h, dur):
    """h: (B,L,D); dur: (B,L) bilangan bulat frame. Mengembalikan (B,T,D), padding nol."""
    outs = [torch.repeat_interleave(h[b], dur[b], dim=0) for b in range(h.shape[0])]
    return nn.utils.rnn.pad_sequence(outs, batch_first=True)


@torch.no_grad()
def monotonic_alignment_search(log_p, txt_mask, mel_mask):
    """MAS internal (VITS/Matcha-TTS): mencari jalur monoton optimal tanpa MFA eksternal."""
    B, L_max, T_max = log_p.shape
    attn = torch.zeros_like(log_p)
    lp_np = log_p.cpu().numpy()
    l_lens = txt_mask.sum(dim=1).cpu().tolist()
    t_lens = mel_mask.sum(dim=1).cpu().tolist()

    for b in range(B):
        L, T = int(l_lens[b]), int(t_lens[b])
        if L == 0 or T == 0:
            continue
        val = lp_np[b, :L, :T]
        Q = np.full((L, T), -1e9, dtype=np.float32)
        Q[0, 0] = val[0, 0]
        for t in range(1, T):
            Q[0, t] = Q[0, t - 1] + val[0, t]
        for i in range(1, L):
            for t in range(i, T):
                Q[i, t] = max(Q[i, t - 1], Q[i - 1, t - 1]) + val[i, t]
        idx = L - 1
        path = np.zeros((L, T), dtype=np.float32)
        for t in range(T - 1, -1, -1):
            path[idx, t] = 1.0
            if idx > 0 and t > 0 and Q[idx - 1, t - 1] >= Q[idx, t - 1]:
                idx -= 1
        attn[b, :L, :T] = torch.from_numpy(path).to(log_p.device)
    return attn


class FlowDecoder(nn.Module):
    def __init__(self, n_mel=100, d_cond=256, d=320, layers=6, heads=4):
        super().__init__()
        self.tmlp = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.inp = nn.Linear(n_mel + d_cond, d)
        self.blocks = nn.ModuleList(
            Block(d, heads, 3 * d, ada=True, rope=True, sep_k=5) for _ in range(layers)
        )
        self.nf = nn.LayerNorm(d)
        self.out = nn.Linear(d, n_mel)

    def temb(self, t):
        f = torch.exp(-math.log(10000) * torch.arange(128, device=t.device) / 128)
        a = 1000 * t[:, None] * f[None]
        return self.tmlp(torch.cat([a.sin(), a.cos()], -1))

    def forward(self, x, t, cond, mask=None):
        te = self.temb(t)
        h = self.inp(torch.cat([x, cond], -1))
        for b in self.blocks:
            h = b(h, mask, te)
        return self.out(self.nf(h))


class TTS(nn.Module):
    def __init__(self, vocab=100, n_spk=4, n_mel=100):
        super().__init__()
        self.enc = TextEncoder(vocab, 256, n_spk)
        self.dur = DurationPredictor(256)
        self.proj = nn.Linear(256, n_mel)  # hanya dipakai saat pelatihan untuk MAS
        self.dec = FlowDecoder(n_mel)

    def infer_params(self):
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("proj."))

    def loss(self, txt, spk, mel, txt_mask, mel_mask=None, lam_dur=1.0, lam_align=0.5):
        """Alignment-free training via internal MAS: tidak butuh durasi MFA eksternal."""
        if mel_mask is None:
            mel_mask = torch.ones(mel.shape[:2], dtype=torch.bool, device=mel.device)
        h = self.enc(txt, spk, txt_mask)
        mu = self.proj(h)  # (B, L, n_mel)

        # Log-probabilitas negatif jarak L2 + prior diagonal ringan agar MAS cepat terkunci
        diff = (mu.unsqueeze(2) - mel.unsqueeze(1)).pow(2).sum(-1)  # (B, L, T)
        L_idx = torch.linspace(0, 1, txt.shape[1], device=mel.device)[None, :, None]
        T_idx = torch.linspace(0, 1, mel.shape[1], device=mel.device)[None, None, :]
        prior = -2.0 * (L_idx - T_idx).pow(2)
        log_p = -0.5 * diff + prior

        attn = monotonic_alignment_search(log_p, txt_mask, mel_mask)
        dur = attn.sum(dim=-1).long()  # (B, L)

        l_align = F.mse_loss(torch.bmm(attn.transpose(1, 2), mu)[mel_mask], mel[mel_mask])
        l_dur = F.mse_loss(self.dur(h.detach())[txt_mask], torch.log(dur[txt_mask].float().clamp(min=1)))

        cond = length_regulate(h, dur)
        if cond.shape[1] < mel.shape[1]:
            cond = F.pad(cond, (0, 0, 0, mel.shape[1] - cond.shape[1]))
        else:
            cond = cond[:, :mel.shape[1]]

        t = torch.rand(mel.shape[0], device=mel.device)
        x0 = torch.randn_like(mel)
        xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * mel
        l_flow = F.mse_loss(self.dec(xt, t, cond, mel_mask)[mel_mask], (mel - x0)[mel_mask])
        total = l_flow + lam_dur * l_dur + lam_align * l_align
        return total, l_flow, l_dur, l_align

    @torch.no_grad()
    def synth(self, txt, spk, steps=8):
        mask = torch.ones_like(txt, dtype=torch.bool)
        h = self.enc(txt, spk, mask)
        dur = self.dur(h).exp().round().clamp(min=1).long()
        cond = length_regulate(h, dur)
        x = torch.randn(cond.shape[0], cond.shape[1], 100, device=cond.device)
        for i in range(steps):
            t = torch.full((x.shape[0],), i / steps, device=x.device)
            x = x + self.dec(x, t, cond) / steps
        return x
