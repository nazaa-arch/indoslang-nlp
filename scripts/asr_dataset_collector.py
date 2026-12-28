"""Automatic Live-Commerce ASR Dataset Collector for thesis/journal evaluation.

Captures real 16 kHz mono Indonesian host speech clips from OBS RTSP streams
(Studio 1-4), applies a strict voice-activity energy gate, runs:
  - Scenario A: Local Whisper (whisper-small if present, else whisper-base) RAW
  - Scenario B: IndonesianLiveASRCorrector (from indoslang-nlp)
  - Scenario C: LiveCommerceExtractor (normalized text + selling signals)
  - Optional: Groq whisper-large-v3-turbo if GROQ_API_KEY is configured

Uploads each clip (.wav), structured metadata (.json), and periodic reviewable
daily CSV manifest snapshots to Google Drive via POST /api/cctv/asr-sample.

Usage:
  python3 asr_dataset_collector.py          # continuous round-robin daemon
  python3 asr_dataset_collector.py --once   # capture & upload 1 clip then exit
"""
from __future__ import annotations

import argparse
import base64
import http.client
import io
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
import wave as wavlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WIB = timezone(timedelta(hours=7))


def load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def _ffmpeg_bin() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def _log(msg: str) -> None:
    ts = datetime.now(WIB).strftime("%H:%M:%S")
    print(f"[asr-collector {ts}] {msg}", flush=True)


def _tcp_open(url: str, timeout: float = 2.0) -> bool:
    try:
        host_port = url.split("//", 1)[1].split("/", 1)[0]
        if ":" in host_port:
            host, port_s = host_port.rsplit(":", 1)
            port = int(port_s)
        else:
            host, port = host_port, 554
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except Exception:
        return False


def capture_pcm16k(url: str, seconds: int) -> bytes:
    cmd = [
        _ffmpeg_bin(),
        "-nostdin",
        "-loglevel",
        "error",
        "-rtsp_transport",
        "tcp",
        "-timeout",
        "5000000",
        "-i",
        url,
        "-map",
        "0:a:0",
        "-vn",
        "-af",
        "highpass=f=85,lowpass=f=7600",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "s16le",
        "pipe:1",
    ]
    target_bytes = 16000 * 2 * seconds
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        assert proc.stdout is not None
        chunks: list[bytes] = []
        got = 0
        deadline = time.monotonic() + seconds + 8.0
        while got < target_bytes and time.monotonic() < deadline:
            data = proc.stdout.read(min(16000, target_bytes - got))
            if not data:
                break
            chunks.append(data)
            got += len(data)
        return b"".join(chunks)
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def pcm_to_wav_bytes(pcm: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wavlib.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def voice_metrics(pcm: bytes, sample_rate: int = 16000) -> tuple[float, float]:
    """Return (overall_rms_db, active_ratio_above_-45dB)."""
    if len(pcm) < 6400:
        return -100.0, 0.0
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(x * x)))
    rms_db = round(20.0 * math.log10(max(rms, 1e-5)), 1)
    frame_len = int(sample_rate * 0.2)  # 200 ms windows
    n_frames = len(x) // frame_len
    if n_frames == 0:
        return rms_db, 1.0 if rms_db >= -45.0 else 0.0
    active = 0
    for i in range(n_frames):
        seg = x[i * frame_len : (i + 1) * frame_len]
        s_rms = float(np.sqrt(np.mean(seg * seg)))
        s_db = 20.0 * math.log10(max(s_rms, 1e-5))
        if s_db >= -45.0:
            active += 1
    return rms_db, active / float(n_frames)


def build_prompt(brands: list[str]) -> str:
    base = (
        "Transkrip host live TikTok Shop dan Shopee Live Bahasa Indonesia. "
        "Istilah: flash sale, keranjang kuning, etalase, checkout, voucher, gratis ongkir, "
        "COD, diskon, promo, best deal, spill, gercep, stok terbatas, bunda, aunty, kakak."
    )
    if brands:
        return f"Brand dan produk: {', '.join(brands)}. {base}"
    return base


def transcribe_groq(wav_bytes: bytes, prompt: str) -> str:
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        return ""
    boundary = "----SBAGroq" + uuid.uuid4().hex
    parts: list[bytes] = []

    def add_field(name: str, val: str) -> None:
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{val}\r\n".encode("utf-8")
        )

    add_field("model", os.environ.get("GROQ_STT_MODEL", "whisper-large-v3-turbo"))
    add_field("language", "id")
    add_field("temperature", "0")
    add_field("prompt", prompt[:220])
    parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\n"
        f"Content-Type: audio/wav\r\n\r\n".encode("utf-8")
        + wav_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)
    conn = http.client.HTTPSConnection("api.groq.com", timeout=20)
    try:
        conn.request(
            "POST",
            "/openai/v1/audio/transcriptions",
            body,
            {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
        )
        resp = conn.getresponse()
        raw = resp.read(200000).decode("utf-8", errors="ignore")
        if resp.status == 200:
            return str(json.loads(raw).get("text", "")).strip()
        _log(f"Groq HTTP {resp.status}: {raw[:140]}")
    except Exception as exc:
        _log(f"Groq error: {exc}")
    finally:
        conn.close()
    return ""


def post_sample(server_url: str, token: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{server_url.rstrip('/')}/api/cctv/asr-sample",
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "X-CCTV-Key": token,
            "Authorization": f"Bearer {token}",
            "User-Agent": "SBA-ASR-Collector/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        return json.loads(resp.read().decode("utf-8", errors="ignore") or "{}")


def resolve_whisper_dir(base_dir: Path) -> tuple[Path, str]:
    env_dir = os.environ.get("WHISPER_MODEL_DIR", "").strip()
    if env_dir and (Path(env_dir) / "model.bin").is_file():
        p = Path(env_dir)
        return p, p.name
    for cand in (base_dir / "model" / "whisper-small", base_dir / "model" / "whisper"):
        if (cand / "model.bin").is_file():
            return cand, "whisper-small" if "small" in cand.name else "whisper-base"
    raise FileNotFoundError("Tidak ada model Whisper lokal di model/whisper-small atau model/whisper")


def main() -> int:
    parser = argparse.ArgumentParser(description="Automatic Indonesian Live-Commerce ASR Dataset Collector")
    parser.add_argument("--once", action="store_true", help="Capture and upload 1 active speech clip then exit")
    parser.add_argument("--env", default="", help="Optional path to .env file")
    args = parser.parse_args()

    # Load env file from --env, script dir, or default VPS path
    env_candidates = [Path(args.env)] if args.env else [HERE / ".env.cctv", Path("/opt/cctv-bridge/.env.cctv")]
    for ec in env_candidates:
        if ec.is_file():
            load_env_file(ec)
            break

    server_url = os.environ.get("CCTV_SERVER_URL", "http://127.0.0.1:3100").rstrip("/")
    token = os.environ.get("CCTV_AGENT_TOKEN", "").strip()
    if len(token) < 24:
        _log("ERROR: CCTV_AGENT_TOKEN belum diset (min 24 karakter).")
        return 1

    clip_sec = max(5, min(20, int(os.environ.get("ASR_CLIP_SECONDS", "10"))))
    interval_sec = max(20, int(os.environ.get("ASR_COLLECT_INTERVAL", "75")))
    min_rms_db = float(os.environ.get("ASR_MIN_RMS_DB", "-42.0"))
    cpu_threads = max(1, int(os.environ.get("ASR_CPU_THREADS", "1")))

    studio_defs = [
        ("K02", os.environ.get("STUDIO_AUDIO_URI_K02", "").strip(), ["Cap Gajah"]),
        ("K05", os.environ.get("STUDIO_AUDIO_URI_K05", "").strip(), []),
        ("K06", os.environ.get("STUDIO_AUDIO_URI_K06", "").strip(), []),
        ("K08", os.environ.get("STUDIO_AUDIO_URI_K08", "").strip(), []),
    ]
    studios = [s for s in studio_defs if s[1]]
    if not studios:
        _log("ERROR: Tidak ada STUDIO_AUDIO_URI_K0x yang dikonfigurasi.")
        return 1

    from faster_whisper import WhisperModel
    from indoslang import IndonesianLiveASRCorrector, LiveCommerceExtractor

    model_dir, model_label = resolve_whisper_dir(HERE)
    _log(f"Memuat {model_label} dari {model_dir} (threads={cpu_threads}) ...")
    model = WhisperModel(str(model_dir), device="cpu", compute_type="int8", cpu_threads=cpu_threads, local_files_only=True)
    _log(f"Siap! {len(studios)} studio aktif, klip={clip_sec}dtk, interval={interval_sec}dtk, min_rms={min_rms_db} dBFS")

    rr_idx = 0
    while True:
        uploaded_any = False
        for offset in range(len(studios)):
            cid, url, brands = studios[(rr_idx + offset) % len(studios)]
            if not _tcp_open(url, timeout=2.0):
                continue
            pcm = capture_pcm16k(url, clip_sec)
            if len(pcm) < 16000 * 2 * 3:
                continue
            rms_db, active_ratio = voice_metrics(pcm)
            if rms_db < min_rms_db or active_ratio < 0.20:
                _log(f"Lewati {cid} (hening: rms={rms_db} dBFS, aktif={active_ratio:.0%})")
                continue

            wav_bytes = pcm_to_wav_bytes(pcm)
            wave = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
            actual_dur = round(len(wave) / 16000.0, 2)
            prompt = build_prompt(brands)

            t0 = time.monotonic()
            segs, _ = model.transcribe(
                wave,
                language="id",
                beam_size=1,
                temperature=0.0,
                initial_prompt=prompt,
                condition_on_previous_text=False,
                repetition_penalty=1.15,
                no_speech_threshold=0.55,
                compression_ratio_threshold=2.2,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 380, "speech_pad_ms": 220},
            )
            raw_txt = " ".join(s.text.strip() for s in segs if s.no_speech_prob < 0.60 and s.avg_logprob > -1.0).strip()
            dt = time.monotonic() - t0
            rtf = round(dt / max(actual_dur, 0.1), 3)

            if len(raw_txt) < 5:
                _log(f"Lewati {cid} (tidak ada teks ucapan terdeteksi)")
                continue

            corrector = IndonesianLiveASRCorrector(known_brands=brands)
            corr = corrector.correct(raw_txt)
            ext = LiveCommerceExtractor(known_brands=brands).extract(corr.corrected_text)

            groq_raw = transcribe_groq(wav_bytes, prompt)
            groq_clean = corrector.correct(groq_raw).corrected_text if groq_raw else ""

            stamp = datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S")
            payload = {
                "camId": cid,
                "stamp": stamp,
                "durationSec": actual_dur,
                "rmsDb": rms_db,
                "brand": ", ".join(brands),
                "modelStt": model_label,
                "rtf": rtf,
                "wav": base64.b64encode(wav_bytes).decode("ascii"),
                "scenarioA": raw_txt,
                "scenarioB": corr.corrected_text,
                "scenarioC": ext.normalized_text,
                "traces": [t.to_dict() for t in corr.traces],
                "groqRaw": groq_raw,
                "groqClean": groq_clean,
            }
            try:
                res = post_sample(server_url, token, payload)
                _log(
                    f"TERSIMPAN {res.get('clipId')} (#{res.get('rowCount')}) | rms={rms_db} dBFS | "
                    f"RTF={rtf}x | koreksi={len(corr.traces)} | drive={bool(res.get('audioLink'))} | "
                    f"csv={res.get('csvUploaded')} | A={raw_txt[:80]!r}"
                )
                if res.get("audioLink"):
                    _log(f"  WAV  : {res['audioLink']}")
                if res.get("csvLink"):
                    _log(f"  CSV  : {res['csvLink']}")
                uploaded_any = True
                rr_idx = (rr_idx + offset + 1) % len(studios)
                break
            except urllib.error.HTTPError as he:
                _log(f"HTTP error unggah {cid}: {he.code} {he.read().decode('utf-8', 'ignore')[:160]}")
            except Exception as exc:
                _log(f"Gagal unggah {cid}: {exc}")

        if args.once:
            return 0 if uploaded_any else 2

        sleep_s = interval_sec if uploaded_any else 25
        time.sleep(sleep_s)


if __name__ == "__main__":
    raise SystemExit(main())
