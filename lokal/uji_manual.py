import argparse
from pathlib import Path
import time

import soundfile as sf
import torch
import torchaudio
from f5_tts.api import F5TTS


def _load_soundfile(path, *args, **kwargs):
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(wav.T.copy()), sr


torchaudio.load = _load_soundfile

ROOT = Path(__file__).resolve().parent.parent
REF_DIR = ROOT / "referensi"
F5_DIR = ROOT / "f5tts"
OUT_DIR = Path(__file__).resolve().parent / "hasil"


def daftar_referensi():
    if not REF_DIR.is_dir():
        return []
    return sorted(
        d for d in REF_DIR.iterdir()
        if d.is_dir() and (d / "ref.wav").is_file() and (d / "ref.txt").is_file()
    )


def pilih_referensi(nama=""):
    refs = daftar_referensi()
    if not refs:
        raise FileNotFoundError(f"Tidak ada folder referensi valid di {REF_DIR}")
    if nama:
        for d in refs:
            if d.name == nama:
                return d
        raise ValueError(f"Referensi '{nama}' tidak ditemukan. Pilihan: {[d.name for d in refs]}")

    print("\nDaftar folder referensi:")
    for i, d in enumerate(refs, 1):
        teks = (d / "ref.txt").read_text(encoding="utf-8").strip()
        print(f"  {i}. {d.name}  ({teks[:60]}{'...' if len(teks) > 60 else ''})")

    while True:
        pilihan = input(f"Pilih referensi [1-{len(refs)}]: ").strip()
        if pilihan.isdigit() and 1 <= int(pilihan) <= len(refs):
            return refs[int(pilihan) - 1]
        for d in refs:
            if d.name == pilihan:
                return d
        print("Pilihan tidak valid, coba lagi.")


def resolusi_model(ckpt_arg, vocab_arg):
    ckpt = Path(ckpt_arg) if ckpt_arg else F5_DIR / "f5_tts_indo_v2.pt"
    vocab = Path(vocab_arg) if vocab_arg else F5_DIR / "vocab.txt"
    if not ckpt.is_file() or not vocab.is_file():
        from huggingface_hub import hf_hub_download
        repo = "Eempostor/F5-TTS-INDO-FINETUNE-V2"
        if not ckpt.is_file():
            ckpt = Path(hf_hub_download(repo, "f5_tts_indo_v2.pt"))
        if not vocab.is_file():
            vocab = Path(hf_hub_download(repo, "vocab.txt"))
    return str(ckpt), str(vocab)


def main():
    ap = argparse.ArgumentParser(description="Uji manual F5-TTS lokal dengan pilihan folder referensi")
    ap.add_argument("--ref", default="", help="Nama folder di referensi/ (kosongkan untuk memilih interaktif)")
    ap.add_argument("--teks", default="", help="Teks langsung; kosongkan untuk mode interaktif")
    ap.add_argument("--ckpt", default="", help="Path checkpoint .pt (default: f5tts/f5_tts_indo_v2.pt)")
    ap.add_argument("--vocab", default="", help="Path vocab.txt (default: f5tts/vocab.txt)")
    ap.add_argument("--nfe", type=int, default=32)
    args = ap.parse_args()

    ref_folder = pilih_referensi(args.ref)
    ref_wav = str(ref_folder / "ref.wav")
    ref_text = (ref_folder / "ref.txt").read_text(encoding="utf-8").strip()
    print(f"Memakai referensi: {ref_folder.name}")

    ckpt, vocab = resolusi_model(args.ckpt, args.vocab)
    tts = F5TTS(model="F5TTS_v1_Base", ckpt_file=ckpt, vocab_file=vocab)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    def synth(teks, idx):
        wav_path = OUT_DIR / f"{ref_folder.name}_{idx:03d}.wav"
        t0 = time.perf_counter()
        wav, sr, _ = tts.infer(ref_wav, ref_text, teks, nfe_step=args.nfe,
                               seed=idx, file_wave=str(wav_path), show_info=lambda *x: None)
        print(f"Tersimpan: {wav_path} ({len(wav) / sr:.2f}s audio, proses {time.perf_counter() - t0:.2f}s)")

    if args.teks:
        synth(args.teks.strip(), 0)
        return

    idx = 0
    while True:
        try:
            teks = input("\nMasukkan teks (kosong/Ctrl+C untuk keluar): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not teks:
            break
        synth(teks, idx)
        idx += 1


if __name__ == "__main__":
    main()
