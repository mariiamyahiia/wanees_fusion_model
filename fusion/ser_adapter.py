"""Voice emotion = the WANEES SER model (frozen mHuBERT-147 + child-adapted head).

Expected layout inside the app (created by tools/setup_ser.py):
    <app>/ser_model/code/{src,configs}/...                 (vendored from SER-main/code)
    <app>/ser_model/demo_inference/ser_infer.py            (vendored, unchanged)
    <app>/ser_model/demo_inference/checkpoint/best_head.pt (the REAL 10 MB file, not the Git-LFS pointer)
The 94 M-parameter backbone is downloaded once from Hugging Face (pinned revision) and then used offline.
"""
import sys
import wave
from pathlib import Path

import numpy as np

from . import labels as L

SR = 16000


def read_wav_16k_mono(path) -> np.ndarray:
    """Reads the 16 kHz mono int16 files the app's STTWorker writes. Falls back to soundfile/soxr otherwise."""
    try:
        with wave.open(str(path), "rb") as wf:
            sr, ch, sw = wf.getframerate(), wf.getnchannels(), wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
            if ch > 1:
                x = x.reshape(-1, ch).mean(axis=1)
            if sr == SR:
                return x
    except Exception:
        pass
    import soundfile as sf
    import soxr
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    return x if sr == SR else soxr.resample(x, sr, SR, quality="VHQ").astype(np.float32)


def trim_and_window(x: np.ndarray, max_s: float, trim: bool, pad_s: float) -> np.ndarray:
    """Drop the leading/trailing silence the app's VAD leaves in (it waits ~2.8 s of silence before stopping),
    then keep at most max_s of the loudest part. Training clips were single natural utterances."""
    hop = int(0.02 * SR)
    n = len(x) // hop
    if n < 3:
        return x
    rms = np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(axis=1) + 1e-12)
    if trim:
        thr = max(0.1 * np.percentile(rms, 95), 1e-4)
        idx = np.where(rms > thr)[0]
        if len(idx):
            pad = int(pad_s / 0.02)
            a, b = max(0, idx[0] - pad), min(n, idx[-1] + 1 + pad)
            x, rms, n = x[a * hop: b * hop], rms[a:b], b - a
    win = int(max_s / 0.02)
    if n > win:                                   # keep the most energetic max_s seconds
        c = np.convolve(rms, np.ones(win), "valid")
        a = int(np.argmax(c))
        x = x[a * hop: (a + win) * hop]
    return x


def speech_stats(x: np.ndarray):
    """(p95 frame RMS, dynamic ratio p95/p20, seconds of 'voiced' frames).  The app normalises the gain of every clip,
    so absolute loudness is meaningless; what separates speech from steady noise / hum is the dynamic range."""
    hop = int(0.02 * SR)
    n = len(x) // hop
    if n < 5:
        return 0.0, 1.0, 0.0
    rms = np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(axis=1) + 1e-12)
    p95, p20 = float(np.percentile(rms, 95)), float(np.percentile(rms, 20))
    voiced = float((rms > max(0.3 * p95, 1e-4)).sum() * 0.02)
    return p95, p95 / (p20 + 1e-9), voiced


def looks_like_speech(x: np.ndarray, cfg=None) -> bool:
    cfg = cfg or {}
    p95, ratio, voiced = speech_stats(x)
    return (p95 >= float(cfg.get("min_peak_rms", 0.0)) and ratio >= float(cfg.get("min_dynamic_ratio", 2.5))
            and voiced >= float(cfg.get("min_voiced_s", 0.5)))


class SERAdapter:
    def __init__(self, app_root, checkpoint=None, device="cpu", cfg=None):
        self.cfg = cfg or {}
        self.root = Path(app_root) / "ser_model"
        self.ckpt = Path(checkpoint) if checkpoint else self.root / "demo_inference" / "checkpoint" / "best_head.pt"
        self.device = device
        self._pred = None
        self.error = None
        self.last_reject = None

    def available(self) -> bool:
        if not (self.root / "demo_inference" / "ser_infer.py").exists():
            self.error = "ser_model/ not installed (run tools/setup_ser.py)"
            return False
        if not self.ckpt.exists() or self.ckpt.stat().st_size < 100_000:
            self.error = (f"{self.ckpt} missing or is a Git-LFS pointer ({self.ckpt.stat().st_size if self.ckpt.exists() else 0} bytes) "
                          "- copy the real best_head.pt (~10 MB)")
            return False
        return True

    def load(self):
        if self._pred is not None:
            return self._pred
        import torch
        torch.set_num_threads(int(self.cfg.get("torch_threads", 2)))   # leave cores for UI/camera/behaviour
        sys.path.insert(0, str(self.root / "demo_inference"))
        import ser_infer                                    # vendored, unchanged
        self._pred = ser_infer.Predictor(self.ckpt, self.device)
        return self._pred

    def predict(self, wav16k: np.ndarray):
        """-> (p[6], covered[6], info). Raises on failure; the hub catches and logs."""
        vc = self.cfg
        self.last_reject = None
        if not looks_like_speech(wav16k, vc):
            self.last_reject = "not_speech"          # steady noise / hum / silence: the head would still output a confident label
            return None
        x = trim_and_window(wav16k, float(vc.get("max_s", 8.0)), bool(vc.get("trim_silence", True)),
                            float(vc.get("trim_pad_s", 0.25)))
        if len(x) < int(float(vc.get("min_s", 0.6)) * SR):
            self.last_reject = "too_short"
            return None
        r = self.load().predict_array(x)
        p, cov = L.vector(r["probs"])            # SER labels -> canonical; 'surprise' stays uncovered
        return p, cov, {"seconds": round(len(x) / SR, 2)}
