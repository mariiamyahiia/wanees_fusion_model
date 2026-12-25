#!/usr/bin/env python3
"""Run ONE channel of the model over a labelled test set and save its probabilities (so evaluation never needs the heavy models again).

  python tools/extract_probs.py --channel face  --manifest face_test.csv  --out face_test.npz
  python tools/extract_probs.py --channel voice --manifest voice_test.csv --out voice_test.npz  [--no-gate]
  python tools/extract_probs.py --channel behavior --manifest clips.csv   --out behavior_test.npz

manifest CSV (header required):  path,label        paths relative to the manifest or absolute
  face: image of a (cropped) face | voice: wav | behavior: video clip, already cropped around the person (as in training)
  labels: anger fear happy neutral sadness surprise (aliases like angry/sad/Neutral accepted) | behavior: the 5 class names
Use the TEST split of each model. Never evaluate on data the model was trained or tuned on.
"""
import argparse, csv, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / "fusion").exists() else Path.cwd()
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "third_party"))
from fusion.model import WaneesFusionModel
from fusion import labels as L

ap = argparse.ArgumentParser()
ap.add_argument("--channel", required=True, choices=["face", "voice", "behavior"])
ap.add_argument("--manifest", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--root", default=str(ROOT)); ap.add_argument("--no-gate", action="store_true", help="voice: do not apply the speech gate")
a = ap.parse_args()
m = WaneesFusionModel.load(a.root)
if a.no_gate:
    m.cfg["voice"].update(min_dynamic_ratio=0.0, min_voiced_s=0.0)
mp = Path(a.manifest)
rows = list(csv.DictReader(open(mp, encoding="utf-8")))
probs, labels, paths, rejected = [], [], [], 0
cov = np.ones(L.N, bool)
t0 = time.time()
for i, r in enumerate(rows):
    f = Path(r["path"]); f = f if f.is_absolute() else mp.parent / f
    lab = r["label"].strip()
    if a.channel == "face":
        import cv2
        img = cv2.imread(str(f))
        if img is None:
            print("unreadable image", f); continue
        p, cov = m.face_probs(img); lab = L.canon(lab)
    elif a.channel == "voice":
        from fusion.ser_adapter import read_wav_16k_mono
        out = m.voice_probs(read_wav_16k_mono(f)); lab = L.canon(lab)
        if out is None:
            rejected += 1; continue
        p, cov = out
    else:
        import cv2
        cap = cv2.VideoCapture(str(f)); fr = []
        while True:
            ok, x = cap.read()
            if not ok: break
            fr.append(cv2.cvtColor(x, cv2.COLOR_BGR2RGB))
        cap.release()
        if len(fr) < 13:
            print("clip too short", f); continue
        beh = m._beh or None
        pr = m.behavior_probs([cv2.resize(x, (256, 256), interpolation=cv2.INTER_AREA) for x in fr[:: max(1, len(fr) // 13)][:13]])
        classes = list(pr); p = np.array([pr[c] for c in classes], np.float32)
    probs.append(p); labels.append(lab); paths.append(str(f))
    if (i + 1) % 50 == 0:
        print(f"{i + 1}/{len(rows)}  ({(time.time() - t0) / (i + 1):.2f} s per item)", flush=True)
extra = {"classes": np.array(classes)} if a.channel == "behavior" else {"covered": cov}
np.savez(a.out, probs=np.array(probs, np.float32), labels=np.array(labels), paths=np.array(paths), channel=a.channel, **extra)
print(f"saved {len(probs)} items to {a.out}" + (f" ({rejected} voice clips rejected by the speech gate)" if rejected else ""))
