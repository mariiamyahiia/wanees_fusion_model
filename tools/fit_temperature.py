#!/usr/bin/env python3
"""Fit a per-channel temperature T (honest certainty) on that channel's OWN labelled validation set - no paired data needed.

  python tools/fit_temperature.py --probs face_val.npz --channel face [--apply]
Uses the same preparation as the live model (probability smoothing, then temperature). Reports negative log-likelihood and ECE
before/after. --apply writes modalities.<channel>.temperature into fusion/fusion_config.json.
Use a VALIDATION split (not the test split you will report on)."""
import argparse, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / "fusion").exists() else Path.cwd()
sys.path.insert(0, str(ROOT))
from fusion import labels as L
from fusion.engine import prepare_reading

ap = argparse.ArgumentParser(); ap.add_argument("--probs", required=True); ap.add_argument("--channel", required=True, choices=["face", "voice"])
ap.add_argument("--apply", action="store_true"); a = ap.parse_args()
d = np.load(a.probs, allow_pickle=True)
P, y = d["probs"], np.array([L.IDX[l] for l in d["labels"]]); cov = d["covered"] if "covered" in d else np.ones(L.N, bool)
cfgp = ROOT / "fusion" / "fusion_config.json"; cfg = json.load(open(cfgp)); mc = dict(cfg["modalities"][a.channel])

def stats(T):
    m = dict(mc, temperature=T)
    Q = np.stack([prepare_reading(p, cov, m) for p in P])
    nll = float(-np.mean(np.log(np.clip(Q[np.arange(len(y)), y], 1e-9, 1))))
    conf, pred = Q.max(1), Q.argmax(1); ok = pred == y
    ece = 0.0
    for lo, hi in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
        s = (conf > lo) & (conf <= hi)
        if s.any(): ece += s.mean() * abs(ok[s].mean() - conf[s].mean())
    return nll, ece, float(ok.mean()), float(conf.mean())
grid = np.round(np.arange(0.5, 6.01, 0.05), 2)
best = min(grid, key=lambda T: stats(T)[0])
n0, e0, acc, c0 = stats(mc.get("temperature", 1.0)); n1, e1, _, c1 = stats(best)
print(f"{a.channel}: {len(y)} items, accuracy {acc:.3f}")
print(f"  current  T={mc.get('temperature', 1.0):.2f}: NLL {n0:.3f}  ECE {e0:.3f}  mean certainty {c0:.3f}")
print(f"  best     T={best:.2f}: NLL {n1:.3f}  ECE {e1:.3f}  mean certainty {c1:.3f}   (mean certainty should match accuracy {acc:.3f})")
if a.apply:
    cfg["modalities"][a.channel]["temperature"] = float(best); json.dump(cfg, open(cfgp, "w"), indent=2)
    print(f"written to {cfgp}")
