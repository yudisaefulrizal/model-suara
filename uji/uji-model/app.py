import asyncio
import csv
import json
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path

_VENV_PY = Path(__file__).resolve().parent.parent.parent / "f5tts" / ".venv" / "bin" / "python"
if _VENV_PY.is_file() and Path(sys.prefix) != _VENV_PY.parent.parent:
    os.execv(str(_VENV_PY), [str(_VENV_PY), *sys.argv])

import edge_tts
import gradio as gr
import librosa
import numpy as np
import psutil
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from speechmos import dnsmos
from vocos import Vocos


def _load_soundfile(path, *args, **kwargs):
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(wav.T.copy()), sr


torchaudio.load = _load_soundfile

ROOT = Path(__file__).resolve().parent.parent.parent
MODEL_PATH = ROOT / "model" / "best.pt"
VOCAB_JSON = ROOT / "model" / "char_vocab.json"
VOCOS_DIR = ROOT / "model" / "vocos"
LEIPZIG_CSV = ROOT / "dataset" / "leipzig" / "kalimat_leipzig.csv"
REF_DIR = ROOT / "referensi"
TEKS_UJI_TXT = Path(__file__).resolve().parent / "teks-uji.txt"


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


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if VOCAB_JSON.is_file():
    VOCAB_LIST = json.loads(VOCAB_JSON.read_text(encoding="utf-8"))
else:
    rows = list(csv.DictReader(open(LEIPZIG_CSV, encoding="utf-8")))
    VOCAB_LIST = ["<pad>"] + sorted({c for r in rows for c in r["teks_asli"]})
STOI = {c: i for i, c in enumerate(VOCAB_LIST)}

MODEL = TTS(vocab=max(100, len(VOCAB_LIST)), n_spk=4, n_mel=100)
_st = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
MODEL.load_state_dict(_st["model"] if isinstance(_st, dict) and "model" in _st else _st)
MODEL.to(DEVICE).eval()

VOCOS = Vocos.from_hparams(str(VOCOS_DIR / "config.yaml"))
VOCOS.load_state_dict(torch.load(VOCOS_DIR / "pytorch_model.bin", map_location=DEVICE, weights_only=True))
VOCOS = VOCOS.to(DEVICE).eval()

PROC = psutil.Process(os.getpid())
N_CPU = psutil.cpu_count(logical=True) or 1
MODEL_RAM_MB = PROC.memory_info().rss / (1024 ** 2)
F5_RAM_MB = None
_F5_CACHE = None
_WHISPER_CACHE = None
_WAVLM_CACHE = None


def get_f5tts():
    global _F5_CACHE, F5_RAM_MB
    if _F5_CACHE is None:
        from f5_tts.api import F5TTS
        from huggingface_hub import hf_hub_download
        rss_before = PROC.memory_info().rss / (1024 ** 2)
        ckpt = ROOT / "f5tts" / "f5_tts_indo_v2.pt"
        vocab = ROOT / "f5tts" / "vocab.txt"
        repo = "Eempostor/F5-TTS-INDO-FINETUNE-V2"
        ckpt_path = str(ckpt) if ckpt.is_file() else hf_hub_download(repo, "f5_tts_indo_v2.pt")
        vocab_path = str(vocab) if vocab.is_file() else hf_hub_download(repo, "vocab.txt")
        _F5_CACHE = F5TTS(model="F5TTS_v1_Base", ckpt_file=ckpt_path, vocab_file=vocab_path)
        F5_RAM_MB = max(0.0, PROC.memory_info().rss / (1024 ** 2) - rss_before)
    return _F5_CACHE


def get_whisper():
    global _WHISPER_CACHE
    if _WHISPER_CACHE is None:
        from transformers import pipeline
        _WHISPER_CACHE = pipeline(
            "automatic-speech-recognition",
            model="openai/whisper-small",
            device=0 if DEVICE.type == "cuda" else -1,
        )
    return _WHISPER_CACHE


def get_wavlm():
    global _WAVLM_CACHE
    if _WAVLM_CACHE is None:
        from transformers import AutoFeatureExtractor, WavLMForXVector
        name = "microsoft/wavlm-base-plus-sv"
        fe = AutoFeatureExtractor.from_pretrained(name)
        mod = WavLMForXVector.from_pretrained(name).to(DEVICE).eval()
        _WAVLM_CACHE = (fe, mod)
    return _WAVLM_CACHE


def _cpu_pct(c0, c1, wall_dt):
    cpu_s = (c1.user - c0.user) + (c1.system - c0.system)
    pct = (cpu_s / max(wall_dt, 1e-6)) * 100.0 / N_CPU
    return min(100.0, max(0.0, pct))


def _norm_words(txt):
    return re.sub(r"[^\w\s]", "", txt.lower()).split()


def _wer(ref_txt, hyp_txt):
    r, h = _norm_words(ref_txt), _norm_words(hyp_txt)
    if not r:
        return 0.0
    dp = np.zeros((len(r) + 1, len(h) + 1), dtype=np.int32)
    dp[:, 0] = np.arange(len(r) + 1)
    dp[0, :] = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + cost)
    return float(dp[len(r), len(h)]) / len(r)


def hitung_dnsmos(audio_path):
    w, _ = librosa.load(audio_path, sr=16000)
    pk = float(np.max(np.abs(w))) if len(w) else 0.0
    if pk > 0.99:
        w = w * (0.99 / pk)
    res = dnsmos.run(np.clip(w, -1.0, 1.0), sr=16000)
    return float(res["ovrl_mos"]), float(res["sig_mos"]), float(res["bak_mos"])


def hitung_wer(audio_path, ref_txt):
    asr = get_whisper()
    w, _ = librosa.load(audio_path, sr=16000)
    out = asr({"array": w, "sampling_rate": 16000}, generate_kwargs={"language": "indonesian"})
    hyp = out["text"].strip()
    return _wer(ref_txt, hyp) * 100.0, hyp


@torch.no_grad()
def _wavlm_emb(audio_path):
    fe, mod = get_wavlm()
    w, _ = librosa.load(audio_path, sr=16000)
    inp = fe(w, sampling_rate=16000, return_tensors="pt").to(DEVICE)
    emb = mod(**inp).embeddings
    return F.normalize(emb, dim=-1).squeeze(0)


def hitung_sim(audio_path, ref_wav_path):
    e1, e2 = _wavlm_emb(audio_path), _wavlm_emb(ref_wav_path)
    return float((e1 * e2).sum().item())


def hitung_mcd(gen_path, ref_path):
    w1, _ = librosa.load(gen_path, sr=24000)
    w2, _ = librosa.load(ref_path, sr=24000)
    m1 = librosa.feature.mfcc(y=w1, sr=24000, n_mfcc=25, hop_length=256)[1:25]
    m2 = librosa.feature.mfcc(y=w2, sr=24000, n_mfcc=25, hop_length=256)[1:25]
    _, wp = librosa.sequence.dtw(m1, m2, metric="euclidean")
    diff = m1[:, wp[:, 0]] - m2[:, wp[:, 1]]
    dist = np.sqrt((diff ** 2).sum(axis=0))
    return float((10.0 * math.sqrt(2.0) / math.log(10.0)) * dist.mean())


def list_refs():
    if not REF_DIR.is_dir():
        return []
    return sorted(
        d.name for d in REF_DIR.iterdir()
        if d.is_dir() and (d / "ref.wav").is_file() and (d / "ref.txt").is_file()
    )


async def _edge_synth(teks, voice, out_mp3):
    comm = edge_tts.Communicate(teks, voice)
    await comm.save(out_mp3)


def _format_tabel(state):
    urutan = ["model", "edge", "f5"]
    return [state[k] for k in urutan if k in state]


def gen_model(teks, steps, state):
    teks = (teks or "").strip()
    if not teks:
        raise gr.Error("Masukkan teks terlebih dahulu.")
    tokens = torch.tensor([[STOI[c] for c in teks if c in STOI]], dtype=torch.long, device=DEVICE)
    if tokens.shape[1] == 0:
        raise gr.Error("Tidak ada karakter valid di vocab.")
    spk_id = torch.zeros(1, dtype=torch.long, device=DEVICE)
    c0, t0 = PROC.cpu_times(), time.perf_counter()
    with torch.no_grad():
        mel = MODEL.synth(tokens, spk_id, steps=int(steps)).transpose(1, 2)
        wav = VOCOS.decode(mel).squeeze().cpu().numpy()
    dt = time.perf_counter() - t0
    cpu = _cpu_pct(c0, PROC.cpu_times(), dt)
    dur = len(wav) / 24000
    p_out = str(Path(tempfile.mkdtemp(prefix="tts_m_")) / "model_anda.wav")
    sf.write(p_out, wav, 24000, subtype="PCM_16")
    state = dict(state or {})
    state["model"] = ["Model Anda (14,21M)", f"{dur:.2f} dtk", f"{dt*1000:.0f} ms", f"{dt/max(dur,1e-6):.3f}", f"{cpu:.0f}%", f"{MODEL_RAM_MB:.0f} MB", f"Offline ({DEVICE.type})"]
    return p_out, state, _format_tabel(state)


def gen_edge(teks, edge_voice, state):
    teks = (teks or "").strip()
    if not teks:
        raise gr.Error("Masukkan teks terlebih dahulu.")
    p_edge = str(Path(tempfile.mkdtemp(prefix="tts_e_")) / "edge_tts.mp3")
    c0, t0 = PROC.cpu_times(), time.perf_counter()
    asyncio.run(_edge_synth(teks, edge_voice, p_edge))
    dt = time.perf_counter() - t0
    cpu = _cpu_pct(c0, PROC.cpu_times(), dt)
    try:
        w_e, sr_e = sf.read(p_edge)
        dur_e = len(w_e) / sr_e
    except Exception:
        dur_e = 0.0
    state = dict(state or {})
    state["edge"] = [f"Edge TTS ({edge_voice})", f"{dur_e:.2f} dtk" if dur_e else "-", f"{dt*1000:.0f} ms", f"{dt/dur_e:.3f}" if dur_e else "-", f"{cpu:.0f}%", "Cloud (klien ~0 MB)", "Online (Cloud)"]
    return p_edge, state, _format_tabel(state)


def gen_f5(teks, ref_name, f5_nfe, state):
    teks = (teks or "").strip()
    if not teks:
        raise gr.Error("Masukkan teks terlebih dahulu.")
    if not ref_name:
        raise gr.Error("Folder referensi untuk F5-TTS tidak ditemukan.")
    rf = REF_DIR / ref_name
    ref_txt = (rf / "ref.txt").read_text(encoding="utf-8").strip()
    p_f5 = str(Path(tempfile.mkdtemp(prefix="tts_f_")) / "f5tts.wav")
    f5 = get_f5tts()
    c0, t0 = PROC.cpu_times(), time.perf_counter()
    wav_f5, sr_f5, _ = f5.infer(str(rf / "ref.wav"), ref_txt, teks, nfe_step=int(f5_nfe),
                                seed=0, file_wave=p_f5, show_info=lambda *x: None)
    dt = time.perf_counter() - t0
    cpu = _cpu_pct(c0, PROC.cpu_times(), dt)
    dur_f5 = len(wav_f5) / sr_f5
    state = dict(state or {})
    ram_str = f"~{F5_RAM_MB:.0f} MB" if F5_RAM_MB is not None else "-"
    state["f5"] = [f"F5-TTS (nfe={int(f5_nfe)})", f"{dur_f5:.2f} dtk", f"{dt*1000:.0f} ms", f"{dt/max(dur_f5,1e-6):.3f}", f"{cpu:.0f}%", ram_str, f"Offline ({DEVICE.type})"]
    return p_f5, state, _format_tabel(state)


def eval_tab1(teks, p_model, p_edge, p_f5, ref_name, state, pakai_wer, pakai_sim):
    ref_wav = str(REF_DIR / ref_name / "ref.wav") if ref_name else None
    kandidat = [("Model Anda", p_model, "model"), ("Edge TTS", p_edge, "edge"), ("F5-TTS", p_f5, "f5")]
    hasil = []
    for nama, path, key in kandidat:
        if not path or not os.path.exists(path):
            continue
        ovrl, sig, bak = hitung_dnsmos(path)
        wer_str, hyp = ("-", "-")
        if pakai_wer and teks.strip():
            w_pct, hyp = hitung_wer(path, teks)
            wer_str = f"{w_pct:.1f}%"
        sim_str = "-"
        if pakai_sim and ref_wav and os.path.exists(ref_wav):
            sim_str = f"{hitung_sim(path, ref_wav):.3f}"
        mcd_str = "-"
        if p_f5 and os.path.exists(p_f5) and key != "f5":
            mcd_str = f"{hitung_mcd(path, p_f5):.2f} dB"
        rtf_str = state[key][3] if state and key in state else "-"
        hasil.append([nama, f"{ovrl:.3f}", f"{sig:.3f}", f"{bak:.3f}", wer_str, sim_str, mcd_str, rtf_str, hyp])
    if not hasil:
        raise gr.Error("Belum ada audio yang di-generate di Tab Perbandingan.")
    return hasil


def eval_batch_uji(jumlah, steps, ref_name, pakai_wer, pakai_sim, cmp_model, cmp_edge, cmp_f5, f5_nfe, edge_voice):
    if not LEIPZIG_CSV.is_file():
        raise gr.Error(f"Dataset tidak ditemukan: {LEIPZIG_CSV}")
    if not (cmp_model or cmp_edge or cmp_f5):
        raise gr.Error("Pilih minimal 1 model untuk dievaluasi.")
    uji_rows = [r for r in csv.DictReader(open(LEIPZIG_CSV, encoding="utf-8")) if r["split"] == "uji"][:int(jumlah)]
    ref_wav = str(REF_DIR / ref_name / "ref.wav") if ref_name else None
    ref_txt = (REF_DIR / ref_name / "ref.txt").read_text(encoding="utf-8").strip() if ref_name else ""
    tmp_dir = Path(tempfile.mkdtemp(prefix="eval_batch_"))
    spk_id = torch.zeros(1, dtype=torch.long, device=DEVICE)

    f5_paths = {}
    if cmp_f5:
        f5 = get_f5tts()

    stats = {}
    detail = []

    for r in uji_rows:
        teks_in = r["teks_asli"]
        teks_ref = r["teks_huruf"]
        kandidat = []

        if cmp_f5:
            p_f5 = str(tmp_dir / f"f5_{r['id']}.wav")
            t0 = time.perf_counter()
            w_f5, sr_f5, _ = f5.infer(ref_wav, ref_txt, teks_ref, nfe_step=int(f5_nfe),
                                      seed=0, file_wave=p_f5, show_info=lambda *x: None)
            dt = time.perf_counter() - t0
            dur = len(w_f5) / sr_f5
            f5_paths[r["id"]] = p_f5
            kandidat.append(("F5-TTS Teacher", p_f5, dt / max(dur, 1e-6), teks_ref))

        if cmp_model:
            tokens = torch.tensor([[STOI[c] for c in teks_in if c in STOI]], dtype=torch.long, device=DEVICE)
            t0 = time.perf_counter()
            with torch.no_grad():
                mel = MODEL.synth(tokens, spk_id, steps=int(steps)).transpose(1, 2)
                wav = VOCOS.decode(mel).squeeze().cpu().numpy()
            dt = time.perf_counter() - t0
            dur = len(wav) / 24000
            p_m = str(tmp_dir / f"m_{r['id']}.wav")
            sf.write(p_m, wav, 24000, subtype="PCM_16")
            kandidat.append((f"Model Anda (step={int(steps)})", p_m, dt / max(dur, 1e-6), teks_ref))

        if cmp_edge:
            p_e = str(tmp_dir / f"e_{r['id']}.mp3")
            t0 = time.perf_counter()
            asyncio.run(_edge_synth(teks_in, edge_voice, p_e))
            dt = time.perf_counter() - t0
            w_e, sr_e = sf.read(p_e)
            dur = len(w_e) / sr_e
            kandidat.append((f"Edge TTS ({edge_voice})", p_e, dt / max(dur, 1e-6), teks_ref))

        for nama, p_wav, rtf, target_wer in kandidat:
            s = stats.setdefault(nama, {"dns": [], "wer": [], "sim": [], "mcd": [], "rtf": []})
            s["rtf"].append(rtf)
            ovrl, _, _ = hitung_dnsmos(p_wav)
            s["dns"].append(ovrl)

            wer_str, hyp = "-", "-"
            if pakai_wer:
                w_pct, hyp = hitung_wer(p_wav, target_wer)
                s["wer"].append(w_pct)
                wer_str = f"{w_pct:.1f}%"

            sim_str = "-"
            if pakai_sim and ref_wav and os.path.exists(ref_wav):
                sim = hitung_sim(p_wav, ref_wav)
                s["sim"].append(sim)
                sim_str = f"{sim:.3f}"

            mcd_str = "-"
            if r["id"] in f5_paths and nama != "F5-TTS Teacher":
                mcd = hitung_mcd(p_wav, f5_paths[r["id"]])
                s["mcd"].append(mcd)
                mcd_str = f"{mcd:.2f}"

            detail.append([r["id"], nama, r["kategori"], f"{ovrl:.3f}", wer_str, sim_str, mcd_str, f"{rtf:.3f}", hyp[:55]])

    ringkasan = []
    for nama, s in stats.items():
        ringkasan.append([
            f"{nama} ({len(uji_rows)} kal.)",
            f"{np.mean(s['dns']):.3f}",
            f"{np.mean(s['wer']):.1f}%" if s["wer"] else "-",
            f"{np.mean(s['sim']):.3f}" if s["sim"] else "-",
            f"{np.mean(s['mcd']):.2f} dB" if s["mcd"] else "-",
            f"{np.mean(s['rtf']):.3f}",
        ])
    return ringkasan, detail


default_teks = "Selamat pagi, silakan menuju loket pendaftaran."
if TEKS_UJI_TXT.is_file():
    lines = [l.strip() for l in TEKS_UJI_TXT.read_text(encoding="utf-8").splitlines() if l.strip()]
    if lines:
        default_teks = lines[0]

refs = list_refs()
default_ref = "ref_peneliti" if "ref_peneliti" in refs else (refs[0] if refs else None)

with gr.Blocks(title="Uji & Evaluasi TTS: Model Anda (14,21M)") as demo:
    gr.Markdown("## Uji & Evaluasi TTS: Model Anda (14,21M) vs Edge TTS vs F5-TTS")
    state_tbl = gr.State({})

    with gr.Tabs():
        with gr.Tab("1. Perbandingan Suara"):
            teks_in = gr.Textbox(label="Teks Bahasa Indonesia", value=default_teks, lines=3)
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### 1. Model Anda (Offline)")
                    sl_steps = gr.Slider(4, 16, value=8, step=1, label="ODE Steps")
                    btn_model = gr.Button("Generate Model Anda", variant="primary")
                    out_model = gr.Audio(label="Model Anda (14,21M)", type="filepath", interactive=False)
                with gr.Column():
                    gr.Markdown("### 2. Edge TTS (Online)")
                    dd_edge = gr.Dropdown(["id-ID-ArdiNeural", "id-ID-GadisNeural"], value="id-ID-ArdiNeural", label="Suara Edge TTS")
                    btn_edge = gr.Button("Generate Edge TTS")
                    out_edge = gr.Audio(label="Edge TTS", type="filepath", interactive=False)
                with gr.Column():
                    gr.Markdown("### 3. F5-TTS Teacher (Offline)")
                    dd_ref = gr.Dropdown(refs, value=default_ref, label="Referensi")
                    sl_nfe = gr.Slider(8, 32, value=16, step=4, label="NFE Steps")
                    btn_f5 = gr.Button("Generate F5-TTS")
                    out_f5 = gr.Audio(label="F5-TTS", type="filepath", interactive=False)

            tabel = gr.Dataframe(
                headers=["Model", "Durasi Audio", "Waktu Proses", "RTF", "CPU", "RAM", "Mode"],
                label="Ringkasan Kecepatan, CPU, & RAM",
                interactive=False,
            )

        with gr.Tab("2. Evaluasi 5 Metrik"):
            gr.Markdown("Menghitung **DNSMOS** (↑), **WER** Whisper (↓), **Speaker Similarity** WavLM (↑), **MCD** vs F5-TTS (↓), dan **RTF** (↓).")
            with gr.Row():
                cb_wer = gr.Checkbox(label="Hitung WER (Whisper small)", value=True)
                cb_sim = gr.Checkbox(label="Hitung Speaker Similarity (WavLM)", value=True)

            gr.Markdown("### A. Evaluasi Audio dari Tab Perbandingan")
            btn_eval1 = gr.Button("Evaluasi Audio yang Sudah Di-generate", variant="primary")
            tbl_eval1 = gr.Dataframe(
                headers=["Model", "DNSMOS OVRL", "SIG", "BAK", "WER", "Similarity", "MCD (vs F5)", "RTF", "Transkrip Whisper"],
                interactive=False,
            )

            gr.Markdown("### B. Evaluasi Batch Split `uji` (`kalimat_leipzig.csv`)")
            with gr.Row():
                cb_b_model = gr.Checkbox(label="Model Anda (14,21M)", value=True)
                cb_b_edge = gr.Checkbox(label="Edge TTS (Pembanding Cloud)", value=True)
                cb_b_f5 = gr.Checkbox(label="F5-TTS Teacher (Lambat di CPU; aktifkan untuk MCD)", value=False)
            with gr.Row():
                sl_n_uji = gr.Slider(5, 100, value=10, step=5, label="Jumlah Kalimat Uji")
                sl_eval_steps = gr.Slider(4, 16, value=8, step=1, label="ODE Steps (Model Anda)")
            btn_eval_batch = gr.Button("Jalankan Evaluasi Batch & Bandingkan", variant="primary")
            tbl_ringkas = gr.Dataframe(
                headers=["Model", "DNSMOS OVRL (↑)", "WER (↓)", "WavLM Similarity (↑)", "MCD vs F5 (↓)", "RTF (↓)"],
                label="Rata-rata Metrik Perbandingan",
                interactive=False,
            )
            tbl_detail = gr.Dataframe(
                headers=["ID", "Model", "Kategori", "DNSMOS", "WER", "Similarity", "MCD", "RTF", "Transkrip Whisper"],
                label="Detail Per Kalimat",
                interactive=False,
            )

    btn_model.click(gen_model, inputs=[teks_in, sl_steps, state_tbl], outputs=[out_model, state_tbl, tabel])
    btn_edge.click(gen_edge, inputs=[teks_in, dd_edge, state_tbl], outputs=[out_edge, state_tbl, tabel])
    btn_f5.click(gen_f5, inputs=[teks_in, dd_ref, sl_nfe, state_tbl], outputs=[out_f5, state_tbl, tabel])

    btn_eval1.click(
        eval_tab1,
        inputs=[teks_in, out_model, out_edge, out_f5, dd_ref, state_tbl, cb_wer, cb_sim],
        outputs=[tbl_eval1],
    )
    btn_eval_batch.click(
        eval_batch_uji,
        inputs=[sl_n_uji, sl_eval_steps, dd_ref, cb_wer, cb_sim, cb_b_model, cb_b_edge, cb_b_f5, sl_nfe, dd_edge],
        outputs=[tbl_ringkas, tbl_detail],
    )

if __name__ == "__main__":
    demo.launch(inbrowser=True)
