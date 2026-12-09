import argparse
import os
import time

from f5_tts.api import F5TTS


def main():
    ap = argparse.ArgumentParser(description="Uji F5-TTS dengan referensi upload dan input teks manual")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--ref_wav", required=True, help="Path file audio referensi (.wav)")
    ap.add_argument("--ref_txt", default="", help="Path file transkrip referensi (.txt)")
    ap.add_argument("--ref_teks", default="", help="Teks transkrip referensi langsung (jika tanpa file .txt)")
    ap.add_argument("--teks", default="", help="Teks yang ingin disintesis; kosongkan untuk mode interaktif")
    ap.add_argument("--out", default="hasil_manual")
    ap.add_argument("--nfe", type=int, default=32)
    args = ap.parse_args()

    ref_text = args.ref_teks.strip()
    if not ref_text and args.ref_txt:
        ref_text = open(args.ref_txt, encoding="utf-8").read().strip()
    if not ref_text:
        ref_text = input("Masukkan transkrip audio referensi: ").strip()

    os.makedirs(args.out, exist_ok=True)
    tts = F5TTS(model="F5TTS_v1_Base", ckpt_file=args.ckpt, vocab_file=args.vocab)

    def synth(teks, idx):
        wav_path = f"{args.out}/manual_{idx:03d}.wav"
        t0 = time.perf_counter()
        wav, sr, _ = tts.infer(args.ref_wav, ref_text, teks, nfe_step=args.nfe,
                               seed=idx, file_wave=wav_path, show_info=lambda *x: None)
        print(f"Tersimpan: {wav_path} ({len(wav) / sr:.2f}s audio, proses {time.perf_counter() - t0:.2f}s)")

    if args.teks:
        synth(args.teks.strip(), 0)
        return

    idx = 0
    while True:
        try:
            teks = input("Masukkan teks (kosong/Ctrl+C untuk keluar): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not teks:
            break
        synth(teks, idx)
        idx += 1


if __name__ == "__main__":
    main()
