import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

_VENV_PY = Path(__file__).resolve().parent.parent.parent / "f5tts" / ".venv" / "bin" / "python"
if _VENV_PY.is_file() and Path(sys.prefix) != _VENV_PY.parent.parent:
    os.execv(str(_VENV_PY), [str(_VENV_PY), *sys.argv])

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from vocos import Vocos

ROOT = Path(__file__).resolve().parent.parent.parent
MODEL_PATH = ROOT / "model" / "best.pt"
VOCAB_JSON = ROOT / "model" / "char_vocab.json"
VOCOS_DIR = ROOT / "model" / "vocos"
LEIPZIG_CSV = ROOT / "dataset" / "leipzig" / "kalimat_leipzig.csv"
TEKS_UJI_TXT = Path(__file__).resolve().parent / "teks-uji.txt"
OUT_WAV = Path(__file__).resolve().parent / "hasil_uji.wav"


class SepConv1d(nn.Module):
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
        return self.out(x).squeeze(-1)


def length_regulate(h, dur):
    outs = [torch.repeat_interleave(h[b], dur[b], dim=0) for b in range(h.shape[0])]
    return nn.utils.rnn.pad_sequence(outs, batch_first=True)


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
        self.proj = nn.Linear(256, n_mel)
        self.dec = FlowDecoder(n_mel)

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


def load_vocab():
    if VOCAB_JSON.is_file():
        return json.loads(VOCAB_JSON.read_text(encoding="utf-8"))
    rows = list(csv.DictReader(open(LEIPZIG_CSV, encoding="utf-8")))
    return ["<pad>"] + sorted({c for r in rows for c in r["teks_asli"]})


def main():
    ap = argparse.ArgumentParser(description="Uji inferensi lokal model/best.pt")
    ap.add_argument("--teks", default="", help="Teks langsung; kosongkan untuk membaca teks-uji.txt")
    ap.add_argument("--spk", type=int, default=0)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--out", default=str(OUT_WAV))
    args = ap.parse_args()

    if args.teks.strip():
        daftar_teks = [args.teks.strip()]
    elif TEKS_UJI_TXT.is_file():
        daftar_teks = [
            l.strip() for l in TEKS_UJI_TXT.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.lstrip().startswith("#")
        ]
    else:
        daftar_teks = ["Selamat pagi, silakan menuju loket pendaftaran."]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab_list = load_vocab()
    stoi = {c: i for i, c in enumerate(vocab_list)}

    model = TTS(vocab=max(100, len(vocab_list)), n_spk=4, n_mel=100)
    st = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    sd = st["model"] if isinstance(st, dict) and "model" in st else st
    model.load_state_dict(sd)
    model.to(device).eval()

    if (VOCOS_DIR / "config.yaml").is_file() and (VOCOS_DIR / "pytorch_model.bin").is_file():
        vocos = Vocos.from_hparams(str(VOCOS_DIR / "config.yaml"))
        vocos.load_state_dict(torch.load(VOCOS_DIR / "pytorch_model.bin", map_location=device, weights_only=True))
        vocos = vocos.to(device).eval()
    else:
        vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(device).eval()
    spk_id = torch.tensor([args.spk], dtype=torch.long, device=device)

    print(f"Device : {device}")
    print(f"Model  : {MODEL_PATH}")

    out_base = Path(args.out)
    for idx, teks in enumerate(daftar_teks):
        tokens = torch.tensor([[stoi[c] for c in teks if c in stoi]], dtype=torch.long, device=device)
        t0 = time.perf_counter()
        with torch.no_grad():
            mel = model.synth(tokens, spk_id, steps=args.steps).transpose(1, 2)
            wav = vocos.decode(mel).squeeze().cpu().numpy()
        dt = time.perf_counter() - t0
        dur = len(wav) / 24000
        out_path = out_base if len(daftar_teks) == 1 else out_base.with_name(f"{out_base.stem}_{idx+1:03d}{out_base.suffix}")
        sf.write(str(out_path), wav, 24000, subtype="PCM_16")
        print(f"[{idx+1}/{len(daftar_teks)}] {out_path.name} ({dur:.2f}s) | {dt*1000:.1f} ms | RTF={dt/max(dur, 1e-6):.3f}")


if __name__ == "__main__":
    main()
