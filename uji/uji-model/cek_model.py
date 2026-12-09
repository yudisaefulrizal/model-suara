import os
import torch

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "model", "best.pt")

def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Model tidak ditemukan di: {MODEL_PATH}")
        return

    print(f"Memuat checkpoint: {os.path.abspath(MODEL_PATH)}")
    st = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)

    # Dukung format raw state_dict (best.pt) maupun dict checkpoint (last.pt)
    if isinstance(st, dict) and "model" in st and isinstance(st["model"], dict):
        print(f"Format checkpoint : Full dict (epoch={st.get('epoch')}, best_val={st.get('best_val')})")
        sd = st["model"]
    else:
        print("Format checkpoint : Raw state_dict (bobot model saja)")
        sd = st

    total_params = 0
    nan_count = 0
    inf_count = 0
    for k, v in sd.items():
        if torch.is_tensor(v):
            total_params += v.numel()
            if torch.isnan(v).any():
                nan_count += 1
            if torch.isinf(v).any():
                inf_count += 1

    print(f"Total tensor      : {len(sd)}")
    print(f"Total parameter   : {total_params:,} ({total_params / 1e6:.2f} juta)")
    print(f"Tensor NaN / Inf  : {nan_count} NaN, {inf_count} Inf")

    # Ringkasan dimensi utama arsitektur TTS
    key_shapes = [
        ("Vocab Embedding (enc.emb.weight)", "enc.emb.weight"),
        ("Speaker Embedding (enc.spk.weight)", "enc.spk.weight"),
        ("Encoder Out (enc.out.weight)", "enc.out.weight"),
        ("Duration Out (dur.out.weight)", "dur.out.weight"),
        ("Projection (proj.weight)", "proj.weight"),
        ("Decoder Input (dec.inp.weight)", "dec.inp.weight"),
        ("Decoder Output / Mel (dec.out.weight)", "dec.out.weight"),
    ]
    print("\nDimensi Lapisan Utama:")
    for label, key in key_shapes:
        if key in sd:
            print(f"  - {label:38s}: {tuple(sd[key].shape)} ({sd[key].dtype})")

    if nan_count == 0 and inf_count == 0:
        print("\nStatus: OK — Bobot model sehat (bebas NaN/Inf) dan siap diuji inferensi.")
    else:
        print("\nStatus: PERINGATAN — Ditemukan nilai NaN/Inf pada bobot model!")

if __name__ == "__main__":
    main()
