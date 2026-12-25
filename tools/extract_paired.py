#!/usr/bin/env python3
"""Build paired.npz from REAL paired moments (same moment, same person): manifest face_path,wav_path,label  (wav_path may be empty)
  python tools/extract_paired.py --manifest pairs.csv --out paired.npz      then:  python tools/evaluate_bundle.py --paired paired.npz"""
import argparse, csv, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / "fusion").exists() else Path.cwd()
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "third_party"))
from fusion.model import WaneesFusionModel
from fusion.ser_adapter import read_wav_16k_mono
from fusion import labels as L
ap = argparse.ArgumentParser(); ap.add_argument("--manifest", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
m = WaneesFusionModel.load(ROOT); mp = Path(a.manifest); F, V, Y = [], [], []
vcov = np.array([c != "surprise" for c in L.CANON])
import cv2
for r in csv.DictReader(open(mp, encoding="utf-8")):
    rel = lambda s: (Path(s) if Path(s).is_absolute() else mp.parent / s)
    img = cv2.imread(str(rel(r["face_path"])))
    F.append(m.face_probs(img)[0] if img is not None else np.full(L.N, np.nan, np.float32))
    v = m.voice_probs(read_wav_16k_mono(rel(r["wav_path"]))) if r.get("wav_path") else None
    if v is not None: vcov = v[1]
    V.append(v[0] if v is not None else np.full(L.N, np.nan, np.float32)); Y.append(L.canon(r["label"]))
np.savez(a.out, face_probs=np.array(F), voice_probs=np.array(V), labels=np.array(Y), voice_covered=vcov)
print(f"saved {len(Y)} paired moments to {a.out}")
