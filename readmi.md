# Tahap

- Tahap 1: cari jurnal bereputasi yang sudah terbit bukan yang belum terbit seperti arxiv tentang model tts
- Tahap 2: analisis perkembangan model tts, membuat perbandingan, sintesis yang menjadi target utama penelitian terdahulu dan menjelaskan sota saat ini
- Tahap 3: merancang arsitektur model tts yang akan dibuat
- Tahap 4: membuat dataset yang butuhkan arsitektur
- Tahap 5: melatih model
- Tahap 6: evaluasi dan membuat rekomendasi perbaikan model

# Aturan

1. jurnal wajib open acces dan bisa didowload jika tidak bisa maka cari yang lain
2. ketika melakukan analisis hanya membaca jurnal yang sudah didowload secara mendalam bukan hanya baca abstrak aja
3. jangan menambah hal yang sebenarnya tidak perlu
4. jangan pernah simpan sampah

# Struktur Folder

```
- model suara/
├── readmi.md        # tahap dan aturan
├── jurnal/                   # PDF jurnal open access yang sudah didownload
├── penelitian.md             # analisis, perbandingan, sintesis, sota, dan rancangan arsitektur model
├── dataset/                  # dataset sesuai kebutuhan arsitektur
├── colab/                    # kode untuk diupload ke Google Colab (generate dataset dan model)
└── f5tts/                    # F5-TTS untuk generate dataset
    ├── .venv/                # lingkungan Python
    ├── f5_tts_indo_v2.pt     # model
    ├── vocab.txt
    ├── referensi-cloning/
    │   ├── ref_potong.wav    # referensi suara
    │   └── ref_potong.txt    # transkrip referensi
    └── out/                  # hasil generate
```

# Pengecualian

Jurnal yang sudah terbit tetapi salinan unduhannya dari arXiv:

1. NaturalSpeech: End-to-End Text-to-Speech Synthesis With Human-Level Quality. IEEE TPAMI, 2024. https://doi.org/10.1109/tpami.2024.3356232
2. AudioLM: A Language Modeling Approach to Audio Generation. IEEE/ACM TASLP, 2023. https://doi.org/10.1109/taslp.2023.3288409
3. VioLA: Conditional Language Models for Speech Recognition, Synthesis, and Translation. IEEE/ACM TASLP, 2024. https://doi.org/10.1109/taslp.2024.3434425
4. InstructTTS: Modelling Expressive TTS in Discrete Latent Space With Natural Language Style Prompt. IEEE/ACM TASLP, 2024. https://doi.org/10.1109/taslp.2024.3402088
5. DiffProsody: Diffusion-Based Latent Prosody Generation for Expressive Speech Synthesis. IEEE/ACM TASLP, 2024. https://doi.org/10.1109/taslp.2024.3395994
6. StyleTTS: A Style-Based Generative Model for Natural and Diverse Text-to-Speech Synthesis. IEEE JSTSP, 2025. https://doi.org/10.1109/jstsp.2025.3530171
7. SimpleSpeech 2: Towards Simple and Efficient Text-to-Speech With Flow-Based Scalar Latent Transformer Diffusion Models. IEEE TASLP, 2025. https://doi.org/10.1109/taslpro.2025.3574847
8. HierSpeech++: Bridging the Gap Between Semantic and Acoustic Representation of Speech. IEEE TNNLS, 2025. https://doi.org/10.1109/tnnls.2025.3584944
9. Recent Advances in Discrete Speech Tokens: A Review. IEEE TPAMI, 2025. https://doi.org/10.1109/tpami.2025.3643619
