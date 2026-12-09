# Tahap 2: Analisis Perkembangan Model TTS

Sumber: 22 jurnal di folder `jurnal/`. Kutipan memakai format APA; lihat Daftar Pustaka di bagian akhir.

## 1. Perkembangan model TTS

Perkembangan model TTS dimulai dari pendekatan formant dan concatenative sebelum 2000-an. Formant (Klatt, DECtalk) sulit mengekstrak parameter, sedangkan concatenative/PSOLA bergantung pada anotasi pitch dan sambungan antar unit (Ning dkk., 2019). Pendekatan berikutnya adalah statistical parametric (HMM, lalu DNN) dengan pipeline analisis teks, prediksi parameter akustik (F0, spektral, durasi), dan vocoder (STRAIGHT, WORLD). HMM menghasilkan suara teredam (over-smoothing); DNN/BLSTM memperbaiki hal itu tetapi tetap butuh vocoder (Ning dkk., 2019).

Seq2seq autoregresif (AR) dengan atensi, yaitu Tacotron dan Tacotron 2 (mel + WaveNet, kemudian HiFi-GAN), mencapai MOS mendekati manusia, tetapi mahal dilatih, lambat, dan rawan salah atensi (fonem terlewat atau berulang) (Liu dkk., 2020; Ning dkk., 2019). Model paralel dan non-autoregresif (NAR) seperti Transformer, konvolusi (Deep Voice 3, DCTTS), dan FastSpeech/FastPitch membuat pelatihan dan inferensi cepat, tetapi regresi L1/L2 menimbulkan over-smoothing dan butuh durasi fonem (Liu dkk., 2026; Ning dkk., 2019; Zhao dkk., 2021).

Model end-to-end satu tahap (VAE, flow, GAN) seperti VITS, EfficientTTS 2, dan NaturalSpeech menggabungkan model akustik dan vocoder. NaturalSpeech pertama kali tidak berbeda signifikan dari rekaman manusia pada LJSpeech (CMOS -0,01) (Miao dkk., 2024; Tan dkk., 2024). Model diffusion (Grad-TTS, DiffProsody, CMG-TTS) berkualitas tinggi, tetapi biasanya butuh ratusan langkah sampling sehingga sulit real-time; solusinya adalah diffusion GAN atau shallow diffusion dengan 1 langkah (Bang & Chun, 2023; Deng dkk., 2025; Oh dkk., 2024).

Codec language model / LLM-TTS (AudioLM, VALL-E, VioLA) memodelkan token codec dengan decoder AR; model ini zero-shot dan serbaguna, tetapi lambat, tidak stabil (ulang/lompat kata), dan butuh data sangat besar (Borsos dkk., 2023; Raditya Pratama Roosadi dkk., 2024; Wang dkk., 2024). Arus utama 2025-2026 adalah flow matching NAR tanpa alignment (Voicebox, Matcha-TTS, E2-TTS, F5-TTS, CosyVoice), yang meregresi vector field pada lintasan optimal transport sehingga pelatihan stabil dan inferensi cepat (Guo dkk., 2026; Liu dkk., 2026). F5-TTS memakai text-guided speech infilling tanpa duration aligner/fonem, ConvNeXt V2 untuk teks, dan Sway Sampling (Liang dkk., 2025).

## 2. Perbandingan paradigma

| Paradigma | Contoh (sumber) | Ukuran model | Kelebihan | Kekurangan |
|---|---|---|---|---|
| SPSS (HMM/DNN) | (Ning dkk., 2019) | Tidak dilaporkan | Fleksibel, ringan | Suara teredam, butuh vocoder terpisah |
| Seq2seq AR (Tacotron 2 + vocoder) | (Azizah & Jatmiko, 2022; Ning dkk., 2019) | Tidak dilaporkan | Natural, relatif sederhana | Lambat, mahal dilatih, atensi gagal pada data sedikit |
| Paralel NAR (Transformer, FastSpeech) | (Singh dkk., 2024; Zhao dkk., 2021) | Model ringan 1,4–4,3 juta parameter (Singh dkk., 2024); LIMMITS membatasi model <5 juta | Cepat, stabil | Butuh durasi/alignment, over-smoothing |
| VAE/flow/GAN satu tahap | (Miao dkk., 2024; Sun dkk., 2025; Tan dkk., 2024) | NaturalSpeech 28,7 juta; VITS 28,26 juta; Q-VITS 28,89 juta (parameter saat inferensi) | Kualitas tinggi, RTF rendah (NaturalSpeech 0,013) | Arsitektur kompleks; kelemahan VITS: durasi, prediksi pitch, decoder |
| Diffusion | (Bang & Chun, 2023; Deng dkk., 2025; Oh dkk., 2024) | DiffProsody 53 juta | Detail spektral baik, ekspresif | Langkah banyak (kecuali shallow/GAN) |
| Codec LM (AR) | (Borsos dkk., 2023; Raditya Pratama Roosadi dkk., 2024; Wang dkk., 2024) | AudioLM 0,3 miliar per tahap; VioLA 178 juta (12 lapis) dan 250 juta (18 lapis) | Zero-shot, in-context, multitugas | Lambat, halusinasi, butuh data masif (VALL-E 60K jam) |
| Hibrid NAR + SSL/token | (Lee dkk., 2025; Yang dkk., 2025) | HierSpeech++ 63 juta saat inferensi (+34 juta hanya saat pelatihan) | Robust, cepat, zero-shot, multibahasa | Bergantung model SSL/codec pra-latih |
| Flow matching | (Guo dkk., 2026; Liang dkk., 2025; Liu dkk., 2026) | Tidak dilaporkan | Stabil, cepat, tanpa aligner fonem | Detail spektral halus masih direkonstruksi tidak sempurna (Liu dkk., 2026) |

## 3. Sintesis: target utama penelitian terdahulu

Target utama penelitian terdahulu pertama adalah naturalness mendekati manusia, lewat perbaikan VITS (Sun dkk., 2025), NaturalSpeech (Tan dkk., 2024), HierSpeech++ (Lee dkk., 2025), dan pendekatan hybrid lightweight convolution (Zhao dkk., 2021). Target kedua adalah kecepatan dan ketahanan (robustness): beralih dari AR ke NAR (Lee dkk., 2025; Yang dkk., 2025), mengurangi langkah diffusion (Deng dkk., 2025; Oh dkk., 2024), mempercepat decoder lewat iSTFT dan multi-band (Sun dkk., 2025), dan mengkritik kelemahan AR (ulang/lompat) (Lee dkk., 2025).

Target ketiga adalah efisiensi data dan bahasa low-resource. Transfer learning bertahap dipakai untuk Indonesia, Jawa, Sunda (data <1 jam hingga 11 jam) (Azizah & Jatmiko, 2022); seleksi data berbasis SNR, kecepatan bicara, dan metrik atensi menunjukkan 3 jam dari model pra-latih setara model dari nol pada data besar (González-Docasal & Álvarez, 2023); LIMMITS menunjukkan 5 jam per pengisi suara cukup untuk TTS multibahasa berkualitas tinggi (Singh dkk., 2024); dan label ASR yang noisy dapat dipakai untuk melatih TTS (Yang dkk., 2025). Target keempat adalah efisiensi model: LIMMITS membuat model <5 juta parameter, terbaik dengan knowledge distillation dari teacher DelightfulTTS (naturalness 4,56) (Singh dkk., 2024); Transformer-HLC lebih kompak dari Transformer-Large (Zhao dkk., 2021); dan EfficientTTS 2 berukuran lebih kecil (Miao dkk., 2024).

Target kelima adalah zero-shot pembicara dan voice cloning, dengan speaker encoder, information perturbation, speaker consistency loss, dan SSL multibahasa (Azizah & Jatmiko, 2022; Bang & Chun, 2023; Lee dkk., 2025); VALL-E untuk Indonesia mencapai MOS naturalness 3,489, similarity 3,521, dan WER 19,71% (Raditya Pratama Roosadi dkk., 2024). Target keenam adalah ekspresivitas, prosodi, dan emosi, melalui phrase break (Liu dkk., 2020), prosodi diffusion (Oh dkk., 2024), prompt gaya bahasa alami (Yang dkk., 2024), gaya berbasis AdaIN (Li dkk., 2025), dan emosi di atas F5-TTS (Liang dkk., 2025).

Target ketujuh adalah model serbaguna, yaitu satu model untuk banyak tugas (ASR, terjemahan, TTS) (Wang dkk., 2024). Terakhir, bahasa Indonesia baru digarap oleh dua jurnal dalam kumpulan ini: Tacotron 2 low-resource (Azizah & Jatmiko, 2022) dan VALL-E (Raditya Pratama Roosadi dkk., 2024).

## 4. SOTA saat ini

- **Arah dominan: NAR berbasis flow matching tanpa alignment fonem** (F5-TTS, E2-TTS, CosyVoice, Matcha-TTS) (Guo dkk., 2026; Liang dkk., 2025; Liu dkk., 2026), dengan variasi terbaru pada jadwal interpolasi (FAFM) (Liu dkk., 2026), pelatihan loss berbobot, dan kontrol emosi (Liang dkk., 2025).
- **Alternatif utama:** codec LM AR (keluarga VALL-E) yang unggul dalam in-context learning tetapi lambat dan tidak stabil (Guo dkk., 2026; Wang dkk., 2024); hibrid SSL + VAE hierarkis NAR (HierSpeech++) yang mengklaim kualitas human-level zero-shot dan melampaui LLM-based dan diffusion-based (Lee dkk., 2025); SimpleSpeech 2 yang menggabungkan keunggulan AR dan NAR tanpa alignment fonem (Yang dkk., 2025).
- **Tolok ukur umum:** MOS/CMOS, WER/CER (Whisper, FunASR), speaker similarity (SECS/WavLM), RTF, MCD/LSD (Liu dkk., 2026; Tan dkk., 2024).
- **Catatan:** hasil antar-jurnal tidak setara karena dataset, bahasa, dan metrik berbeda (LJSpeech, LibriTTS, ESD, Mandarin). Klaim human-level bergantung pada dataset dan protokol (Lee dkk., 2025; Tan dkk., 2024).

# Tahap 3: Rancangan Arsitektur Model TTS

## 1. Tujuan dan batasan

Model yang dirancang adalah TTS bahasa Indonesia yang ringan dan cepat, dilatih dari data sintetis hasil F5-TTS sebagai teacher. Pilihan ini mengikuti temuan Tahap 2: arah SOTA adalah flow matching NAR tanpa aligner fonem (Liang dkk., 2025; Liu dkk., 2026), tetapi model flow matching besar mahal dijalankan, sedangkan knowledge distillation terbukti menghasilkan model di bawah 5 juta parameter dengan naturalness 4,56 (Singh dkk., 2024). Target ukuran adalah di bawah 30 juta parameter saat inferensi, setara NaturalSpeech (28,7 juta) dan VITS (28,26 juta) (Sun dkk., 2025; Tan dkk., 2024), dan dapat dilatih di Google Colab. Cakupan awal adalah satu hingga beberapa suara tetap (speaker ID), bukan zero-shot untuk pembicara baru.

## 2. Komponen arsitektur

| Komponen | Rancangan | Alasan (sumber) |
|---|---|---|
| Input teks | Karakter/grafem bahasa Indonesia, tanpa G2P dan fonem | Ejaan Indonesia hampir fonemis; F5-TTS juga bekerja tanpa fonem (Liang dkk., 2025) |
| Text encoder | Konvolusi (ConvNeXt/lightweight convolution) dengan sedikit lapisan self-attention | Konvolusi lokal memperbaiki dependensi lokal dengan model lebih kompak (Zhao dkk., 2021) |
| Speaker | Tabel embedding speaker ID | Cukup untuk suara tetap; menghindari speaker encoder besar |
| Durasi & Penjajaran | *Depthwise Separable Conv1D* pada *duration predictor*, dilatih *alignment-free* lewat *Monotonic Alignment Search* (MAS) internal + *prior* diagonal | Menghilangkan kebutuhan MFA eksternal yang rawan gagal pada teks berangka sekaligus mencegah lompat/ulang kata (Lee dkk., 2025) |
| Decoder | Flow matching (OT-CFM) ringan pada mel-spectrogram dengan 6 blok hybrid (*Depthwise Separable Conv1D* + *Transformer* `d=320`), 4–8 langkah ODE | Pelatihan stabil dan inferensi cepat (Liu dkk., 2026); konvolusi lokal meringankan decoder seperti *Transformer-HLC* (Zhao dkk., 2021) |
| Pelatihan | Distilasi dari teacher F5-TTS: target mel berasal dari audio sintetis F5-TTS, dengan `teks_asli` sebagai masukan model | Distilasi teacher terbaik pada model ringan (Singh dkk., 2024) |
| Vocoder | Vocoder iSTFT pra-latih, tidak dilatih ulang | Decoder berbasis iSTFT mempercepat inferensi (Sun dkk., 2025) |

## 3. Diagram blok dan spesifikasi lapisan

```
 TEKS (karakter) ──► Embedding(100×256)
                        │
                        ▼
              ┌─────────────────────┐        Speaker ID ──► Embedding(N×256)
              │ Text Encoder        │                              │
              │ 4× ConvNeXt (k=7)   │                              │ (ditambahkan)
              │ 2× Transformer      │◄─────────────────────────────┘
              └─────────┬───────────┘
                        │ h_teks (L×256)
              ┌─────────┼───────────┐ (saat pelatihan: Linear(256→100) + MAS vs mel target)
              │ Duration Predictor  │ ──► durasi per karakter (loss L_dur vs MAS)
              │ 2× SepConv1D (k=3)  │
              └─────────┬───────────┘
                        ▼
                Length Regulator (ulang h_teks sesuai durasi) ──► kondisi c (T×256)
                        │
   noise x0 ~ N(0,I)    │            waktu t ──► Sinusoidal ──► MLP ──► adaLN
   (T×100)  ──► x_t ────┼──────────────────────────────┐
                        ▼                              ▼
              ┌───────────────────────────────────────────┐
              │ Decoder Flow Matching Ringan              │
              │ Linear(356→320)                           │
              │ 6× Blok Hybrid (d=320, 4 head, FF 960,    │
              │    SepConv1D k=5, adaLN dari t, RoPE)     │
              │ LayerNorm + Linear(320→100)               │
              └─────────────────┬─────────────────────────┘
                                │ vector field v(x_t, t, c)
                                ▼
                 ODE solver 4–8 langkah ──► mel (T×100)
                                │
                                ▼
                Vocoder iSTFT pra-latih (tidak dilatih) ──► suara 24 kHz
```

Loss pelatihan: $L = L_{\text{flow}} + \lambda_{\text{dur}} L_{\text{dur}} + \lambda_{\text{align}} L_{\text{align}}$, dengan $L_{\text{flow}} = \|v(x_t, t, c) - (x_1 - x_0)\|^2$ pada lintasan linier (OT-CFM) dan $x_1$ = mel dari audio sintetis F5-TTS. Penjajaran $L \leftrightarrow T$ dipelajari otomatis secara internal lewat MAS (*alignment-free*) tanpa durasi eksternal. Parameter audio mengikuti teacher: 24 kHz, 100 bin mel, hop 256, supaya mel dan vocoder kompatibel dengan F5-TTS.

| Modul | Lapisan dan dimensi | Parameter |
|---|---|---|
| Text encoder (+ char & speaker embedding) | Embedding 100×256, Speaker N×256, 4 ConvNeXt (k=7), 2 Transformer (d=256, 4 head, FF 1024), Linear | 3,26 juta |
| Duration predictor | 2 SepConv1D (k=3, 256) + LayerNorm + Linear | 0,13 juta |
| Decoder flow matching ringan | Linear 356→320, 6 Blok Hybrid (d=320, 4 head, FF 960, SepConv1D k=5, adaLN, RoPE), embedding waktu, Linear 320→100 | 10,82 juta |
| **Total (inferensi)** | *(lapisan proyeksi MAS 0,03M hanya aktif saat pelatihan)* | **14,21 juta** |

Jumlah parameter dihitung langsung dari implementasi di `colab/pelatihan_model/train.ipynb` (**14,21 juta** saat inferensi: text encoder 3,26; duration predictor 0,13; decoder 10,82). Nilai ini jauh di bawah target 30 juta serta sekitar separuh dari NaturalSpeech (28,7 juta) (Tan dkk., 2024) dan VITS (28,26 juta).

## 4. Alur data dan inferensi

Pada pelatihan, teks karakter masuk ke text encoder, dikondisikan dengan speaker embedding, lalu diselaraskan otomatis ke panjang mel target melalui MAS internal untuk menghasilkan durasi latih *duration predictor* dan loss penjajaran; setelah itu *length regulator* memperluas fitur teks ke panjang mel dan decoder flow matching memetakan noise ke mel target. Pada inferensi, teks dan speaker ID menghasilkan durasi dari *duration predictor* dan kondisi, decoder menyelesaikan ODE dalam beberapa langkah, dan vocoder mengubah mel menjadi gelombang suara.

## 5. Kebutuhan data (masukan untuk Tahap 4)

Setiap sampel hanya membutuhkan: teks (`teks_asli` berangka/singkatan untuk pelatihan *student*, dan `teks_huruf` untuk membangkitkan audio di F5-TTS), audio sintetis F5-TTS, dan speaker ID — **tanpa perlu file durasi MFA eksternal**. Volume awal 5 jam per suara, mengikuti hasil LIMMITS bahwa 5 jam per pengisi suara cukup (Singh dkk., 2024); seleksi data memakai SNR, kecepatan bicara, dan metrik atensi (González-Docasal & Álvarez, 2023). Kalimat harus beragam (angka, singkatan, tanda baca) karena model tidak memakai G2P.

## 6. Hipotesis untuk evaluasi (Tahap 6)

Model yang dirancang mempertahankan naturalness dan keterbacaan (WER) mendekati teacher F5-TTS dengan RTF jauh lebih kecil dan parameter jauh lebih sedikit. Pilihan yang diuji: jumlah langkah ODE, ukuran decoder, dan dengan atau tanpa loss distilasi.

# Tahap 4: Pembuatan Dataset

## 1. Uji awal F5-TTS

Dataset dibuat dengan F5-TTS (Eempostor/F5-TTS-INDO-FINETUNE-V2) di Google Colab (T4 GPU), memakai satu suara referensi. Uji awal pada 5 kalimat Wikipedia bahasa Indonesia menghasilkan rata-rata WER sekitar 0,19 (Whisper small). Setiap kalimat butuh 3-7 detik. Temuan lain: kecepatan bicara hampir konstan (sekitar 12,4 huruf per detik pada semua kalimat), jeda di awal dan akhir audio tidak seragam (0-0,79 detik), sebagian audio berakhir tanpa jeda dan akhir katanya terpotong, dan puncak sinyal dapat mencapai 1,00.

## 2. Uji bentuk teks

Untuk mengetahui bentuk teks yang gagal dibaca F5-TTS, diuji 63 kalimat dari 37 kategori (tahun, rentang, angka, desimal, persen, uang, tanggal, jam, ordinal, Romawi, telepon, satuan, singkatan, akronim, kata asing, tanda baca, simbol, huruf kapital, panjang kalimat, dan lainnya), masing-masing dengan versi angka dan versi huruf bila relevan. Daftar kalimat ada di `colab/uji_f5tts_penelitian/uji_teks.tsv`. Audio ditranskripsi balik dengan Whisper medium. Whisper menuliskan angka yang dibaca dengan angka, sehingga WER pada versi huruf tidak valid dan versi huruf dinilai dari apakah kata-katanya terdengar benar. Sebagian hasil dapat meleset karena kesalahan dengar Whisper, dan belum ada yang diperiksa dengan didengarkan langsung.

| Bentuk teks | Contoh | Hasil | Teks aman untuk F5-TTS |
|---|---|---|---|
| Tahun | 1948, 1945 | Gagal (2005 benar) | seribu sembilan ratus empat puluh delapan |
| Rentang angka | 1948-1956 | Gagal | dari tahun ... sampai ... |
| Angka besar | 1.250.000; 3500 | Gagal | satu juta dua ratus lima puluh ribu |
| Desimal | 3,14; 0,5 | Gagal | tiga koma satu empat |
| Persen | 25% | Tidak pasti | dua puluh lima persen |
| Uang | Rp 25.000 | Benar | dua puluh lima ribu rupiah |
| Uang | Rp1.500.000; US$ 100 juta | Salah | huruf |
| Tanggal | 17 Agustus 1945; 17/08/1945 | Gagal | tujuh belas Agustus seribu sembilan ratus empat puluh lima |
| Jam | 08.30; 20:15 | Gagal | delapan lewat tiga puluh menit |
| Ordinal | ke-3 benar; ke-20 salah | Sebagian | kedua puluh |
| Telepon | 0812-3456-7890 | Gagal | nol delapan satu dua, tiga empat lima enam, ... |
| Satuan | 120 km; 25°C; 70 kg; 175 cm | Gagal | seratus dua puluh kilometer |
| Singkatan bertitik | dll.; Ir. | Salah; Dr. terbaca "Dokter" | tulis penuh |
| Angka Romawi | II benar; XX meragukan | Sebagian | huruf |
| WIB | WIB | Salah | tulis penuh |
| Akronim lain | TNI, DPR RI, BPK, NATO, PLN | Benar | tetap |
| Simbol | `&` benar; `+` `=` gagal | Sebagian | tulis `dan`, `tambah`, `sama dengan` |
| Huruf kapital semua | PENGUMUMAN | Gagal total | huruf kecil atau kapital awal |
| Kata asing, nama asing, kata ulang, tanda baca | smartphone; Einstein; kejar-kejaran | Benar | tetap |
| Panjang kalimat | 0,8 detik; 19,5 detik | Benar, tetapi kalimat panjang melewatkan satu frasa | 40-180 karakter |

## 3. Kesimpulan untuk pembuatan dataset

Semua versi yang ditulis dengan huruf terbaca benar. Karena itu teks yang dikirim ke F5-TTS ditulis dengan huruf untuk angka, satuan, simbol, dan singkatan; huruf kapital semua dan simbol `+` `=` dihindari. Bentuk yang terbukti aman (akronim, kata asing, tanda baca, kata ulang) boleh tetap. Dataset khusus angka dibuat dengan mengulang pola yang berhasil pada angka yang bervariasi, dengan teks berangka sebagai label dan teks huruf sebagai masukan F5-TTS. Penyaringan hasil memakai ASR dan hanya membuang kalimat dengan WER tinggi, ditambah pemangkasan jeda awal dan akhir serta normalisasi puncak sinyal.

## 4. Rencana dataset

**Target.** 2.520 kalimat (sekitar 5 jam, satu suara referensi), dipisah menjadi 2.320 latih, 100 validasi, dan 100 uji dengan stratifikasi per kategori. Kalimat uji tidak dipakai melatih.

**Alokasi kalimat.** Seluruh kalimat diambil dari **Leipzig Corpora Collection** (`ind_news_2022_10K` dan `ind_wikipedia_2021_10K`) untuk menghindari ketergantungan pada teks buatan LLM dan menjaga keterulangan sumber akademis. Kalimat disaring pada panjang 40–180 karakter, seluruh karakter tersedia di `f5tts/vocab.txt`, dan dialokasikan pada 11 kategori termasuk pola batasan F5-TTS:

| Kategori | Jumlah | Sumber |
|---|---|---|
| Umum | 1.685 | Leipzig Corpora |
| Tahun | 150 | Leipzig Corpora |
| Tanggal | 120 | Leipzig Corpora |
| Angka besar | 100 | Leipzig Corpora |
| Desimal dan persen | 100 | Leipzig Corpora |
| Singkatan dan akronim | 100 | Leipzig Corpora |
| Uang | 80 | Leipzig Corpora |
| Ordinal | 60 | Leipzig Corpora |
| Jam | 50 | Leipzig Corpora |
| Satuan | 45 | Leipzig Corpora |
| Rentang tahun | 30 | Leipzig Corpora |
| **Total** | **2.520** | |

**Aturan teks.**
1. Teks masukan F5-TTS (`teks_huruf`) ditulis dengan huruf untuk angka, satuan, simbol (`&` → `dan`), singkatan bertitik, `WIB`/`WITA`/`WIT`, dan angka Romawi; huruf kapital semua dan simbol `+` `=` tidak dipakai.
2. Teks asli yang berangka/singkatan (`teks_asli`) disimpan sebagai label latih model *student*.
3. Panjang kalimat 40–180 karakter, semua karakter ada di `vocab.txt`, dan tidak ada kalimat kembar.
4. Daftar akhir disimpan di `dataset/leipzig/kalimat_leipzig.csv` (kolom: `id, kategori, teks_asli, teks_huruf, split, sumber`).

**Prosedur.**
1. Hasilkan audio dari kolom `teks_huruf` dengan F5-TTS di Colab.
2. Pangkas jeda diam di awal dan akhir audio (ambang $-40\text{ dB}$, padding $30\text{ ms}$) dan normalkan puncak sinyal ke $0{,}92$ (`< 0,95`).
3. Simpan sebagai pasangan `(id.wav, metadata.csv)` sesuai kolom `split` (`latih`, `validasi`, `uji`). Penjajaran durasi dilakukan secara internal saat pelatihan menggunakan MAS sehingga tidak memerlukan *forced alignment* eksternal.

**Pelaksanaan.** Pembangkitan seluruh **2.520 kalimat** telah selesai dijalankan di Google Colab (T4 GPU) melalui `colab/generate_dataset/generate_dataset.ipynb` menggunakan suara referensi peneliti (`referensi/ref_peneliti/`, durasi `7,36 detik`, `24 kHz` mono) dengan kecepatan rata-rata `~4–6 detik` per kalimat dan tersimpan langsung ke Google Drive (`dataset_f5/`).

# Tahap 5: Pelatihan Model

## 1. Konfigurasi pelatihan

Pelatihan dijalankan di Google Colab melalui `colab/pelatihan_model/train.ipynb` pada split `latih` (2.320 sampel) dan `validasi` (100 sampel), sementara split `uji` (100 sampel) dijaga steril di luar pelatihan. Kamus karakter dibangun langsung dari `teks_asli` menghasilkan **105 token karakter** (`char_vocab.json`), dan target *mel-spectrogram* (`24 kHz`, 100 bin, hop 256) diekstraksi menggunakan `vocos.feature_extractor` (`charactr/vocos-mel-24khz`) lalu disimpan dalam cache `mel_cache.pt`.

Model (`14,21 juta` parameter inferensi) dilatih menggunakan **AdamW** (`lr = 3e-4`, `weight_decay = 1e-2`), penjadwalan `CosineAnnealingLR` (`eta_min = 1e-5`) untuk **120 epoch**, `batch_size = 16`, pemangkasan gradien `1,0`, *mixed precision* `bfloat16`, dan fungsi MAS yang dikompilasi dengan `@njit` (`numba`). Bobot terbaik disimpan otomatis ke `checkpoints/best.pt` berdasarkan nilai `val_loss` terendah.

## 2. Progres pelatihan dan uji awal inferensi lokal

Pada pemantauan pelatihan yang sedang berjalan (dilanjutkan dari L4 ke T4 GPU), nilai loss menunjukkan penurunan yang stabil tanpa gejala *overfitting*: `Epoch 001` (`train = 4,6006`, `val = 3,4854`), `Epoch 015` (`train = 1,4850`, `val = 1,5129`), `Epoch 025` (`train = 1,3289`, `best = 1,4306`), hingga `Epoch 045` (`train = 1,1520`, `val = 1,4779`, `129,1 detik/epoch`).

Untuk pengujian lokal, model terbaik sementara (checkpoint `Epoch 25`) dibundel secara **100% offline** di folder `model/` bersama `char_vocab.json` dan vocoder `Vocos` (`55 MB` bobot model + `52 MB` Vocos berlisensi MIT). Pengujian awal di **CPU** melalui `uji/uji-model/infer_tts.py` dan antarmuka perbandingan `uji/uji-model/app.py` menunjukkan hasil berikut:
- **Kecepatan CPU:** membangkitkan `3,02 detik` audio dalam `1,055–1,901 detik` (**`RTF = 0,349`** pada 8 langkah ODE; **`RTF = 0,630`** pada 16 langkah ODE), atau sekitar **10× lebih cepat** dibanding Edge TTS cloud (`10,868 detik`, `RTF = 2,866`) pada kalimat uji yang sama (`"Baik laut dan gunung melambangkan hidup dan kehidupan."`).
- **Temuan kualitas awal:** pada checkpoint Epoch 25, kalimat kata-kata umum sudah terdengar jelas, sedangkan angka berdigit (`1945`) masih terdengar terburu-buru karena 4 digit memampatkan durasi ejaan yang panjang—menjadi bahan evaluasi dan perbaikan setelah pelatihan 120 epoch tuntas.

# Metrik Evaluasi

Evaluasi model pada Tahap 6 dirancang **sepenuhnya objektif dan otomatis** tanpa uji dengar manusia (*listening test*), dijalankan pada seluruh 100 kalimat split `uji` di `dataset/leipzig/kalimat_leipzig.csv` dengan audio *teacher* F5-TTS dan `ref.wav` sebagai acuan. Lima metrik utama dipilih karena paling konsisten dipakai pada jurnal-jurnal di `jurnal/`: **DNSMOS**, **WER**, **Speaker Similarity (WavLM)**, **MCD**, dan **RTF**.

## 1. DNSMOS (Deep Noise Suppression Mean Opinion Score)

DNSMOS adalah model prediktor kualitas suara berbasis jaringan saraf tiruan yang dilatih dari ribuan penilaian MOS manusia (standar ITU-T P.835) untuk memperkirakan seberapa alami dan bersih suara yang didengar tanpa memerlukan responden manusia; metrik ini dipakai pada SimpleSpeech 2 (Yang dkk., 2025) dan FAFM (Liu dkk., 2026) untuk menilai kualitas perseptual audio sintetis. Dalam perhitungannya, audio masukan di-*resample* ke 16 kHz, diekstraksi fitur spektralnya (log-power mel/STFT), lalu dilewatkan ke model DNSMOS pra-latih untuk menghasilkan tiga skor pada skala 1–5: kualitas sinyal ucapan (**SIG**), tingkat kebisingan latar (**BAK**), dan kualitas keseluruhan (**OVRL**). Nilai yang dilaporkan umumnya adalah rata-rata **OVRL** (lebih tinggi lebih baik, $\uparrow$).

## 2. Word Error Rate (WER)

WER mengukur tingkat keterbacaan (*intelligibility*) suara sintetis dengan menghitung seberapa banyak kata yang salah diucapkan, hilang, atau berulang menurut sistem *Automatic Speech Recognition* (ASR), dan digunakan secara luas pada HierSpeech++, ECE-TTS, SimpleSpeech 2, FAFM, serta VALL-E Indonesia (Lee dkk., 2025; Liang dkk., 2025; Raditya Pratama Roosadi dkk., 2024). Audio hasil sintesis ditranskripsi balik menggunakan model ASR pra-latih (seperti Whisper), lalu teks target dan transkripsi sama-sama dinormalisasi (huruf kecil, tanda baca dibersihkan, dan keseragaman format angka) sebelum dihitung jarak edit tingkat kata (*Levenshtein distance*):

$$\text{WER} = \frac{S + D + I}{N}$$

dengan $S$ jumlah substitusi (kata terganti), $D$ delesi (kata terlewat), $I$ insersi (kata berulang/muncul tambahan), dan $N$ jumlah kata pada teks acuan. Nilai lebih rendah berarti pelafalan lebih jelas ($\downarrow$).

## 3. Speaker Similarity (WavLM)

*Speaker Similarity* (sering ditulis **SECS** atau **SS**) mengukur kemiripan identitas dan warna suara pembicara antara audio hasil sintesis dan audio acuan, terlepas dari isi kalimatnya (Lee dkk., 2025; Liu dkk., 2026). Kedua audio—keluaran model dan audio acuan (`ref.wav` atau keluaran F5-TTS)—dimasukkan ke encoder suara pra-latih **WavLM Large** untuk menghasilkan vektor representasi pembicara (*speaker embedding*) berdimensi tetap yang dinormalisasi L2, lalu dihitung *cosine similarity*-nya:

$$\text{Similarity}(e_{\text{gen}}, e_{\text{ref}}) = \frac{e_{\text{gen}} \cdot e_{\text{ref}}}{\|e_{\text{gen}}\| \, \|e_{\text{ref}}\|}$$

Rentang nilainya dari $-1$ hingga $1$ (pada suara manusia umumnya $0$–$1$), di mana nilai mendekati $1$ menandakan warna suara sangat mirip dengan pembicara acuan ($\uparrow$).

## 4. Mel-Cepstral Distortion (MCD)

MCD mengukur jarak akustik/spektral antara suara hasil sintesis dan suara target pada kalimat yang sama, sehingga sensitif mendeteksi suara yang terdengar mendem, cempreng, atau terdistorsi secara spektral (Azizah & Jatmiko, 2022; Deng dkk., 2025; Yang dkk., 2025). Dari pasangan audio model dan audio target F5-TTS diekstraksi koefisien *Mel-Frequency Cepstral Coefficients* (MFCC, umumnya koefisien ke-1 sampai ke-24 tanpa koefisien energi ke-0). Karena durasi ucapan kedua audio dapat berbeda beberapa milidetik, deret *frame* terlebih dahulu diselaraskan dengan *Dynamic Time Warping* (DTW) agar pergeseran tempo tidak mengacaukan perbandingan, lalu dihitung jarak Euclidean rata-rata dalam satuan desibel (dB):

$$\text{MCD} = \frac{10\sqrt{2}}{\ln 10} \cdot \frac{1}{T} \sum_{t=1}^{T} \sqrt{\sum_{k=1}^{K} \left( c_k^{(t)} - \hat{c}_k^{(t)} \right)^2}$$

dengan $c_k^{(t)}$ dan $\hat{c}_k^{(t)}$ adalah koefisien MFCC ke-$k$ pada *frame* ke-$t$ hasil penjajaran DTW. Nilai lebih kecil berarti spektrum suara lebih dekat ke target ($\downarrow$).

## 5. Real-Time Factor (RTF)

RTF adalah standar pengukuran kecepatan inferensi untuk menilai apakah model layak berjalan cepat atau *real-time* di perangkat target (Deng dkk., 2025; Tan dkk., 2024; Yang dkk., 2025). Waktu komputasi diukur mulai dari teks masuk hingga gelombang suara selesai dibangkitkan ($t_{\text{inferensi}}$)—setelah *warm-up* dan dengan sinkronisasi GPU (`torch.cuda.synchronize()`) agar waktu pemuatan awal tidak ikut terhitung—lalu dibagi dengan durasi audio yang dihasilkan ($t_{\text{audio}}$):

$$\text{RTF} = \frac{t_{\text{inferensi}}}{t_{\text{audio}}}$$

Nilai $\text{RTF} < 1{,}0$ berarti model lebih cepat dari *real-time* (misalnya $\text{RTF} = 0{,}05$ artinya membangkitkan 1 detik audio hanya butuh 0,05 detik). Nilai lebih kecil berarti lebih cepat ($\downarrow$), dan harus diukur pada perangkat keras yang sama agar adil antar-model.

# Daftar Pustaka

Azizah, K., & Jatmiko, W. (2022). Transfer Learning, Style Control, and Speaker Reconstruction Loss for Zero-Shot Multilingual Multi-Speaker Text-to-Speech on Low-Resource Languages. *IEEE Access*, *10*, 5895-5911. https://doi.org/10.1109/ACCESS.2022.3141200

Bang, C. W., & Chun, C. (2023). Effective Zero-Shot Multi-Speaker Text-to-Speech Technique Using Information Perturbation and a Speaker Encoder. *Sensors*, *23*(23), 9591. https://doi.org/10.3390/s23239591

Borsos, Z., Marinier, R., Vincent, D., Kharitonov, E., Pietquin, O., Sharifi, M., Roblek, D., Teboul, O., Grangier, D., Tagliasacchi, M., & Zeghidour, N. (2023). AudioLM: A Language Modeling Approach to Audio Generation. *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, *31*, 2523-2533. https://doi.org/10.1109/taslp.2023.3288409

Deng, J., Hou, R., Deng, Y., Long, Y., & Wu, N. (2025). High-Quality Text-to-Speech Implementation via Active Shallow Diffusion Mechanism. *Sensors*, *25*(3), 833. https://doi.org/10.3390/s25030833

González-Docasal, A., & Álvarez, A. (2023). Enhancing Voice Cloning Quality through Data Selection and Alignment-Based Metrics. *Applied Sciences*, *13*(14), 8049. https://doi.org/10.3390/app13148049

Guo, Y., Li, Z., Wang, H., Li, B., Shao, C., Zhang, H., Du, C., Chen, X., Liu, S., & Yu, K. (2026). Recent Advances in Discrete Speech Tokens: A Review. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, *48*(4), 4184-4204. https://doi.org/10.1109/tpami.2025.3643619

Lee, S. H., Choi, H. Y., Kim, S. B., & Lee, S. W. (2025). HierSpeech++: Bridging the Gap Between Semantic and Acoustic Representation of Speech by Hierarchical Variational Inference for Zero-Shot Speech Synthesis. *IEEE Transactions on Neural Networks and Learning Systems*, *36*(10), 18422-18436. https://doi.org/10.1109/tnnls.2025.3584944

Li, Y. A., Han, C., & Mesgarani, N. (2025). StyleTTS: A Style-Based Generative Model for Natural and Diverse Text-to-Speech Synthesis. *IEEE Journal of Selected Topics in Signal Processing*, *19*(1), 283-296. https://doi.org/10.1109/jstsp.2025.3530171

Liang, S., Zhou, R., & Yuan, Q. (2025). ECE-TTS: A Zero-Shot Emotion Text-to-Speech Model with Simplified and Precise Control. *Applied Sciences*, *15*(9), 5108. https://doi.org/10.3390/app15095108

Liu, R., Sisman, B., Bao, F., Gao, G., & Li, H. (2020). Modeling Prosodic Phrasing With Multi-Task Learning in Tacotron-Based TTS. *IEEE Signal Processing Letters*, *27*, 1470-1474. https://doi.org/10.1109/LSP.2020.3016564

Liu, C., Lu, P., Chen, H., Su, J., & Guo, H. (2026). Frequency-Adaptive Flow Matching for High-Fidelity Text-to-Speech Synthesis. *Electronics*, *15*(22), 5210. https://doi.org/10.3390/electronics15225210

Miao, C., Zhu, Q., Chen, M., Ma, J., Wang, S., & Xiao, J. (2024). EfficientTTS 2: Variational End-to-End Text-to-Speech Synthesis and Voice Conversion. *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, *32*, 1650-1661. https://doi.org/10.1109/TASLP.2024.3369528

Ning, Y., He, S., Wu, Z., Xing, C., & Zhang, L. J. (2019). A Review of Deep Learning Based Speech Synthesis. *Applied Sciences*, *9*(19), 4050. https://doi.org/10.3390/app9194050

Oh, H. S., Lee, S. H., & Lee, S. W. (2024). DiffProsody: Diffusion-Based Latent Prosody Generation for Expressive Speech Synthesis With Prosody Conditional Adversarial Training. *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, *32*, 2654-2666. https://doi.org/10.1109/taslp.2024.3395994

Raditya Pratama Roosadi, H., Rivai Ginanjar, R., & Puji Lestari, D. (2024). Indonesian Voice Cloning Text-to-Speech System With Vall-E-Based Model and Speech Enhancement. *IEEE Access*, *12*, 193131-193140. https://doi.org/10.1109/ACCESS.2024.3519870

Singh, A., Nagireddi, A., Jayakumar, A., G, D., Bandekar, J., R, R., Badiger, S., Udupa, S., Kumar, S., Ghosh, P. K., Murthy, H. A., Zen, H., Kumar, P., Kant, K., Bole, A., Singh, B. C., Tokuda, K., Hasegawa-Johnson, M., & Olbrich, P. (2024). Lightweight, Multi-Speaker, Multi-Lingual Indic Text-to-Speech. *IEEE Open Journal of Signal Processing*, *5*, 790-798. https://doi.org/10.1109/OJSP.2024.3379092

Sun, H., Song, J., & Jiang, Y. (2025). Fast Inference End-to-End Speech Synthesis with Style Diffusion. *Electronics*, *14*(14), 2829. https://doi.org/10.3390/electronics14142829

Tan, X., Chen, J., Liu, H., Cong, J., Zhang, C., Liu, Y., Wang, X., Leng, Y., Yi, Y., He, L., Zhao, S., Qin, T., Soong, F., & Liu, T. Y. (2024). NaturalSpeech: End-to-End Text-to-Speech Synthesis With Human-Level Quality. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, *46*(6), 4234-4245. https://doi.org/10.1109/tpami.2024.3356232

Wang, T., Zhou, L., Zhang, Z., Wu, Y., Liu, S., Gaur, Y., Chen, Z., Li, J., & Wei, F. (2024). VioLA: Conditional Language Models for Speech Recognition, Synthesis, and Translation. *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, *32*, 3709-3716. https://doi.org/10.1109/taslp.2024.3434425

Yang, D., Liu, S., Huang, R., Weng, C., & Meng, H. (2024). InstructTTS: Modelling Expressive TTS in Discrete Latent Space With Natural Language Style Prompt. *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, *32*, 2913-2925. https://doi.org/10.1109/taslp.2024.3402088

Yang, D., Huang, R., Wang, Y., Guo, H., Chong, D., Liu, S., Wu, X., & Meng, H. (2025). SimpleSpeech 2: Towards Simple and Efficient Text-to-Speech With Flow-Based Scalar Latent Transformer Diffusion Models. *IEEE Transactions on Audio, Speech and Language Processing*, *33*, 2634-2646. https://doi.org/10.1109/taslpro.2025.3574847

Zhao, W., He, T., & Xu, L. (2021). Enhancing Local Dependencies for Transformer-Based Text-to-Speech via Hybrid Lightweight Convolution. *IEEE Access*, *9*, 42762-42770. https://doi.org/10.1109/ACCESS.2021.3065736
