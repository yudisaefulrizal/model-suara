# Panduan Uji Model (`model/best.pt`)

Perintah terminal berikut memakai *path* absolut sehingga bisa langsung di-copas dari direktori mana saja.

## 1. Cek Kesehatan Bobot & Dimensi Model (`cek_model.py`)

```bash
python3 "/home/nuscode/nuscode/model-suara/uji/uji-model/cek_model.py"
```

## 2. Jalankan Skrip Inferensi TTS (`infer_tts.py`)

*(Pastikan kelas `TTS`, `vocab_list`, dan vocoder dari `train.ipynb` sudah ditempelkan ke `infer_tts.py` terlebih dahulu)*

```bash
python3 "/home/nuscode/nuscode/model-suara/uji/uji-model/infer_tts.py"
```
