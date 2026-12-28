# Rancangan: Audio Live Commerce Menjadi Teks Bersih

Status: rancangan. Belum diuji dengan audio asli.

## Alur

1. Rekaman live berbahasa Indonesia, dipotong per klip pendek.
2. Transkripsi dengan `whisper-large-v3-turbo`, bahasa `id`. Hasil mentah disimpan.
3. Koreksi dengan `IndonesianLiveASRCorrector`. Nama merek diisi lewat `known_brands`.
4. Opsional: normalisasi dengan `IndoNormalizer` preset `live_commerce`.
5. Evaluasi terhadap transkrip manual dengan `compute_wer` dan `compute_cer`.

## Skenario yang dibandingkan

| Skenario | Proses |
|---|---|
| A | Whisper saja |
| B | Whisper + korektor |
| C | Whisper + korektor + normalisasi |

Korektor berguna jika WER skenario B lebih rendah daripada A pada rekaman
yang tidak dipakai untuk membuat aturan. Periksa juga kalimat yang menjadi
salah setelah dikoreksi.

## Contoh skrip

Butuh `pip install transformers torch` dan ffmpeg. Siapkan `rekaman.wav`
dan `transkrip_manual.txt`. Skrip ini belum pernah dijalankan.

```python
from transformers import pipeline

from indoslang import (
    IndoNormalizer,
    IndonesianLiveASRCorrector,
    compute_cer,
    compute_wer,
)

# 1. Muat model Whisper
speech_to_text = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-large-v3-turbo",
)

# 2. Ubah audio menjadi teks
whisper_output = speech_to_text(
    "rekaman.wav",
    return_timestamps=True,
    generate_kwargs={"language": "indonesian", "task": "transcribe"},
)
raw_text = whisper_output["text"]

# 3. Koreksi hasil Whisper
corrector = IndonesianLiveASRCorrector(known_brands=["Cap Gajah"])
corrected_text = corrector.correct(raw_text).corrected_text

# 4. Normalisasi teks
normalizer = IndoNormalizer.from_preset("live_commerce")
normalized_text = normalizer.process(corrected_text).text

# 5. Baca transkrip manual
with open("transkrip_manual.txt", encoding="utf-8") as reference_file:
    reference_text = reference_file.read()

# 6. Bandingkan ketiga skenario
all_scenarios = [
    ("A", raw_text),
    ("B", corrected_text),
    ("C", normalized_text),
]
for scenario_name, scenario_text in all_scenarios:
    word_error_rate = compute_wer(reference_text, scenario_text)
    character_error_rate = compute_cer(reference_text, scenario_text)
    print(scenario_name, "WER:", word_error_rate, "CER:", character_error_rate)
```

---

## Rancangan Eksperimen 1–3 Hari (Dual-Pipeline / Shadow Logging)

Untuk dijalankan di rumah / server lokal menggunakan audio asli live commerce (misalnya Studio 1 & Studio 3) selama 1–3 hari sebagai bahan skripsi atau jurnal.

### 1. Pilihan Model STT API Pembanding
- **Utama (Rekomendasi): Groq — `whisper-large-v3-turbo`**
  - Satu keluarga arsitektur dengan `whisper-base` lokal sehingga perbandingan *apple-to-apple* (74M lokal vs 809M cloud).
  - Latensi rendah (~0,3 detik/klip), free tier ~2.000 request/hari, sudah terintegrasi di `coaching.py` lewat `GROQ_API_KEY`.
- **Alternatif non-Whisper: Deepgram `Nova-2 / Nova-3` (`language=id`)**
  - Cocok jika ingin membandingkan arsitektur di luar keluarga Whisper.
- *Catatan:* Hindari memakai LLM multimodal sebagai satu-satunya pembanding *verbatim ASR* karena cenderung memparafrase kalimat host secara bebas.

### 2. Skenario Shadow Mode (Pada Klip Audio yang Sama)
Untuk setiap segmen ucapan (10 detik), simpan hasil keempat skenario ke log `JSONL` / SQLite beserta latensi (detik), Real-Time Factor (RTF), jumlah koreksi (`traces`), dan skor sinyal jualan (`LiveCommerceExtractor`):

| Skenario | Pipeline |
|---|---|
| **A** | `Whisper-base` lokal (mentah) |
| **B** | `Whisper-base` lokal + `IndonesianLiveASRCorrector` |
| **C** | `Whisper-large-v3-turbo` API (mentah) |
| **D** | `Whisper-large-v3-turbo` API + `IndonesianLiveASRCorrector` |

### 3. Gold Standard Manual (Held-Out Test Set)
- Jangan menjadikan output API sebagai satu-satunya *ground truth* tanpa verifikasi manusia.
- Simpan **50–100 klip `.wav` acak** (durasi 10 detik/klip, total ±10–15 menit audio dari Studio 1 & Studio 3 selama 1–3 hari).
- Transkrip manual 50–100 klip tersebut sebagai referensi *unseen* (tidak dipakai saat menyusun aturan korektor).
- Hitung **WER & CER** keempat skenario (A, B, C, D) terhadap referensi manual menggunakan `compute_wer` dan `compute_cer`.
- Ribuan segmen lainnya selama 1–3 hari dipakai untuk analisis skala besar (frekuensi slang, sinyal promo/CTA, stabilitas latensi, dan cek *over-correction*).

### 4. Output Siap Olah untuk Bab 4 (Hasil & Pembahasan)
1. **Tabel Akurasi (WER & CER):** perbandingan Skenario A vs B vs C vs D pada data uji *unseen*.
2. **Tabel Efisiensi vs Akurasi:** VPS lokal 1 vCPU (Rp 0, RTF ~1,49×) vs Cloud API (RTF ~0,03×, CPU VPS 0%).
3. **Ablation Study `indoslang-nlp`:** kontribusi tiap tahap (*hallucination filter*, *phrase rules*, *fuzzy phonetic matcher*) dan laju *over-correction* pada kata baku Indonesia.
4. **Dampak Downstream Live Commerce:** peningkatan deteksi sinyal `benefit`, `promo`, `CTA`, `urgency`, dan `brand_mention` sebelum vs sesudah koreksi (termasuk temuan istilah Indoglish seperti `"best deal"`).

### 5. Pengumpul Otomatis ke Google Drive
Script siap pakai tersedia di [`scripts/asr_dataset_collector.py`](../scripts/asr_dataset_collector.py):
- Menarik audio 16 kHz dari OBS RTSP (`STUDIO_AUDIO_URI_K02/K05/K06/K08`) secara round-robin dengan *voice gate* (`rms_db >= -42 dBFS`).
- Menjalankan Skenario A (`whisper-small`/`whisper-base`), B (`IndonesianLiveASRCorrector`), C (`LiveCommerceExtractor`), serta opsional Groq (`GROQ_API_KEY`).
- Mengunggah file `.wav`, metadata `.json`, dan rekap harian `manifest_YYYY-MM-DD_N*.csv` (siap dibuka di Google Sheets untuk mengisi `transkrip_manual_anda` dan `status_benar_salah`) ke folder Google Drive **`SBA ASR Dataset / <Tanggal> / <Studio>`**.
- Jalankan uji sekali: `python3 scripts/asr_dataset_collector.py --once`.
- Jalankan otomatis terus-menerus: `python3 scripts/asr_dataset_collector.py` (atur `ASR_CLIP_SECONDS`, `ASR_COLLECT_INTERVAL`, `WHISPER_MODEL_DIR`, dan `ASR_CPU_THREADS` di `.env.cctv`).
