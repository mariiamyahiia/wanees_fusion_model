#!/usr/bin/env python3
"""Parity + speed test: face ONNX (CPU) vs face HEF (Hailo).  Run ON THE PI from the app folder:
    python tools/test_face_backends.py  path/to/hailo_calib_set_uint8.npy
Pass criteria (suggested): top-1 agreement >= 97 %, mean |dp| < 0.05.  Only then set  face.backend = "hailo".
"""
import sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent if (Path(__file__).resolve().parent.parent / "fusion").exists() else Path.cwd()
sys.path.insert(0, str(ROOT))
from fusion.face_onnx import FaceEmotionONNX
calib = np.load(sys.argv[1], mmap_mode="r")[:200]
onnx = FaceEmotionONNX(ROOT / "models" / "face" / "child_fer_model.onnx")
imgs = [np.repeat(np.array(c[:, :, 0])[..., None], 3, 2) for c in calib]
t = time.time(); P1 = np.stack([onnx.probs(i) for i in imgs]); t1 = (time.time() - t) / len(imgs) * 1000
print(f"ONNX CPU : {t1:.1f} ms / face")
hef = ROOT / "models" / "face" / "child_fer_model.hef"
if not hef.exists():
    sys.exit("no .hef found - CPU backend only")
from fusion.face_hailo import FaceEmotionHailo
h = FaceEmotionHailo(hef)
t = time.time(); P2 = np.stack([h.probs(i) for i in imgs]); t2 = (time.time() - t) / len(imgs) * 1000
print(f"Hailo HEF: {t2:.1f} ms / face")
agree = (P1.argmax(1) == P2.argmax(1)).mean(); dp = np.abs(P1 - P2).mean()
print(f"top-1 agreement {agree*100:.1f} %   mean |dp| {dp:.3f}   ->  {'OK to enable' if agree >= .97 and dp < .05 else 'DO NOT ENABLE - re-check compile/normalisation'}")
h.close()
