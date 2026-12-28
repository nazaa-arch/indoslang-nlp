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
