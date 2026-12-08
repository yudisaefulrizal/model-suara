import argparse
import os
import random
import re

import soundfile as sf
from f5_tts.api import F5TTS

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--vocab", required=True)
ap.add_argument("--ref_wav", default="referensi/ref.wav")
ap.add_argument("--ref_txt", default="referensi/ref.txt")
ap.add_argument("--out", default="dataset_f5")
ap.add_argument("--jam", type=float, default=5.0, help="target total durasi audio (jam)")
ap.add_argument("--speaker", type=int, default=0)
ap.add_argument("--nfe", type=int, default=32)
ap.add_argument("--maks", type=int, default=0, help="batas jumlah kalimat (0 = tanpa batas)")
a = ap.parse_args()

os.makedirs(f"{a.out}/wavs", exist_ok=True)
vocab = set(open(a.vocab, encoding="utf-8").read().split("\n"))
texts_path = f"{a.out}/texts.txt"

if not os.path.exists(texts_path):
    from datasets import load_dataset

    ds = load_dataset("wikimedia/wikipedia", "20231101.id", split="train", streaming=True)
    seen, out = set(), []
    for row in ds:
        for s in re.split(r"(?<=[.!?])\s+", row["text"].replace("\n", " ")):
            s = s.strip()
            if 40 <= len(s) <= 180 and s not in seen and all(c in vocab for c in s):
                seen.add(s)
                out.append(s)
        if len(out) >= 20000:
            break
    random.Random(0).shuffle(out)
    open(texts_path, "w", encoding="utf-8").write("\n".join(out))

texts = open(texts_path, encoding="utf-8").read().split("\n")
meta_path = f"{a.out}/metadata.tsv"
done, total = 0, 0.0
if os.path.exists(meta_path):
    for l in open(meta_path, encoding="utf-8"):
        done += 1
        total += float(l.rstrip("\n").split("\t")[3])

tts = F5TTS(model="F5TTS_v1_Base", ckpt_file=a.ckpt, vocab_file=a.vocab)
ref_text = open(a.ref_txt, encoding="utf-8").read().strip()
meta = open(meta_path, "a", encoding="utf-8")

for i in range(done, len(texts)):
    if total >= a.jam * 3600 or (a.maks and i >= a.maks):
        break
    wav, sr, _ = tts.infer(a.ref_wav, ref_text, texts[i], nfe_step=a.nfe, seed=i,
                           file_wave=f"{a.out}/wavs/{i:06d}.wav", show_info=lambda *x: None)
    dur = len(wav) / sr
    total += dur
    meta.write(f"{i:06d}\t{a.speaker}\t{texts[i]}\t{dur:.3f}\n")
    meta.flush()
    if i % 50 == 0:
        print(f"{i} kalimat, {total / 3600:.2f} jam", flush=True)
print(f"selesai: {total / 3600:.2f} jam")
