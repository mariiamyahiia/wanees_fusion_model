#!/usr/bin/env python3
"""Measures each model on THIS machine (run it on the Pi 5, with the app closed, then again with it running).
    python tools/benchmark_pi.py
Budgets (suggested): face < 100 ms | SER < 4 s per utterance | behaviour < 2 s (it runs every stride_s = 2 s)
"""
import json, os, resource, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent if (Path(__file__).resolve().parent.parent / "fusion").exists() else Path.cwd()
sys.path.insert(0, str(ROOT))
cfg = json.load(open(ROOT / "fusion" / "fusion_config.json"))
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
def timeit(fn, n, warm=1):
    for _ in range(warm): fn()
    t = time.time()
    for _ in range(n): fn()
    return (time.time() - t) / n

print("== face (ONNX CPU) ==")
try:
    from fusion.face_onnx import FaceEmotionONNX
    m = FaceEmotionONNX(ROOT / "models/face/child_fer_model.onnx")
    img = (np.random.rand(200, 200, 3) * 255).astype(np.uint8)
    print(f"{timeit(lambda: m.probs(img), 50) * 1000:.1f} ms   (peak RSS {rss():.0f} MB)")
except Exception as e: print("skipped:", e)
print("== voice (SER, 3 s clip) ==")
try:
    from fusion.ser_adapter import SERAdapter
    a = SERAdapter(ROOT, cfg=cfg["voice"]); assert a.available(), a.error
    t = time.time(); a.load(); print(f"load {time.time() - t:.1f} s")
    x = (np.random.randn(16000 * 3) * 0.05).astype(np.float32)
    print(f"{timeit(lambda: a.predict(x), 3):.2f} s / clip   (peak RSS {rss():.0f} MB)")
except Exception as e: print("skipped:", e)
print("== behaviour (MoViNet-A2, 13x224x224) ==")
try:
    from fusion.behavior_adapter import BehaviorAdapter
    b = BehaviorAdapter(ROOT, cfg["behavior"]); assert b.available(), b.error
    fr = [(np.random.rand(224, 224, 3) * 255).astype(np.uint8) for _ in range(13)]
    print(f"{timeit(lambda: b._predict(fr), 3):.2f} s / clip   (peak RSS {rss():.0f} MB)")
except Exception as e: print("skipped:", e)
