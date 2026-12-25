#!/usr/bin/env python3
"""Self-test of the whole bundle (no camera, no microphone, no heavy models needed).  python tools/test_bundle.py"""
import json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from fusion.model import WaneesFusionModel, FusionResult
from fusion import labels as L
ok = True
def check(n, c):
    global ok; print(("PASS  " if c else "FAIL  ") + n); ok &= bool(c)
def sh(*a):
    return subprocess.run([sys.executable, *map(str, a)], capture_output=True, text=True, cwd=ROOT)

m = WaneesFusionModel.load(ROOT)
st = m.status()
check("status() reports every channel and the calibration", set(st) == {"face", "voice", "behavior", "calibration"})
face = np.array([0.02, 0.03, 0.02, 0.05, 0.85, 0.03], np.float32)
vp, vc = L.vector({"Neutral": 0.05, "Happy": 0.03, "Sad": 0.85, "Angry": 0.04, "Fear": 0.03})
r = m.fuse_probs(face=face, voice=(vp, vc))
check("fuse_probs: agreeing channels -> sadness, strong evidence", r.emotion == "sadness" and r.evidence == "strong" and isinstance(r, FusionResult))
check("result is JSON-serialisable and says accuracy is not measured yet", "accuracy not measured yet" in json.dumps(r.to_dict()))
r = m.fuse_probs(face=np.array([0.02, 0.02, 0.89, 0.03, 0.02, 0.02], np.float32), voice=(vp, vc))
check("conflicting channels -> abstains", r.emotion is None and r.reason == "modalities_disagree")
r = m.fuse_probs(face=face, behavior={"arm_flapping": 0.02, "hand_action": 0.0, "head_banging": 0.95, "spinning": 0.0, "no_behavior": 0.03})
check("head-banging behaviour raises the alert", r.alert > 0.6)
check("nothing in -> no signal", m.fuse_probs().reason == "no_signal")

if (ROOT / "models/face/child_fer_model.onnx").exists():
    img = (np.random.default_rng(0).random((120, 120, 3)) * 255).astype(np.uint8)
    r = m.predict(face_bgr=img)
    check("predict(face_bgr=...) runs the real ONNX face model", r.channels_used in (["face"], []) and len(r.probs) in (0, 6))
    s = m.session(); s.push_face(img, t=100.0); s.push_face(img, t=100.5); res = s.result(now=101.0)
    check("streaming session accumulates readings", isinstance(res, FusionResult))

tmp = Path(tempfile.mkdtemp()); rng = np.random.default_rng(1)
def synth(n, acc, classes, k):
    y = rng.choice(classes, n); P = np.zeros((n, L.N), np.float32)
    for i, c in enumerate(y):
        pr = rng.dirichlet(np.ones(len(classes)) * 0.8); pr = pr * 0.4
        pr[classes.index(c) if rng.random() < acc else rng.integers(len(classes))] += 0.6
        pr /= pr.sum(); P[i, [L.IDX[x] for x in classes]] = pr
    return P, y
vclasses = ["anger", "fear", "happy", "neutral", "sadness"]
Pf, yf = synth(900, 0.70, list(L.CANON), 6); Pv, yv = synth(600, 0.80, vclasses, 5)
cov = np.array([c in vclasses for c in L.CANON])
np.savez(tmp / "face.npz", probs=Pf, labels=yf, covered=np.ones(L.N, bool)); np.savez(tmp / "voice.npz", probs=Pv, labels=yv, covered=cov)
r = sh("tools/evaluate_bundle.py", "--face", tmp / "face.npz", "--voice", tmp / "voice.npz", "--out", tmp / "out", "--boot", 8, "--pairs", 800)
check("evaluate_bundle (virtual pairs) runs", r.returncode == 0 and (tmp / "out" / "EVALUATION.md").exists())
rep = json.load(open(tmp / "out" / "evaluation_report.json")); sc = rep["scenarios"]
check(f"fused accuracy-when-answering {sc['FUSED']['acc']:.2f} >= best single channel {max(sc['face only']['acc'], sc['voice only']['acc']):.2f} - 0.02 (independent errors)",
      sc["FUSED"]["acc"] >= max(sc["face only"]["acc"], sc["voice only"]["acc"]) - 0.02)
check("report carries intervals, ECE, gate curve, conflict behaviour, surprise listed as face-only",
      "ci_acc" in sc["FUSED"] and "ece" in rep and len(rep["gate_curve"]) == 4 and "conflict" in rep and "surprise" in rep["face_only_classes"]["classes"])
check("virtual evaluation writes only a SIMULATED calibration (never the loadable one)", (tmp / "out" / "fusion_calibration_SIMULATED.json").exists()
      and not (tmp / "out" / "fusion_calibration.json").exists() and not (ROOT / "fusion" / "fusion_calibration.json").exists())
# real pairs path + calibration writing
n = 400; ys = rng.choice(vclasses, n); PF = synth(n, 0.7, list(L.CANON), 6)[0]; PV = synth(n, 0.8, vclasses, 5)[0]
for i, c in enumerate(ys):                                         # make the pair share the label
    pass
Pf2, y2 = synth(n, 0.7, vclasses, 5); Pv2 = np.zeros_like(Pf2)
for i, c in enumerate(y2):
    pr = rng.dirichlet(np.ones(5) * 0.8) * 0.4; pr[vclasses.index(c) if rng.random() < 0.8 else rng.integers(5)] += 0.6; pr /= pr.sum(); Pv2[i, [L.IDX[x] for x in vclasses]] = pr
np.savez(tmp / "paired.npz", face_probs=Pf2, voice_probs=Pv2, labels=y2, voice_covered=cov)
calp = tmp / "cal.json"
r = sh("tools/evaluate_bundle.py", "--paired", tmp / "paired.npz", "--out", tmp / "out2", "--boot", 8, "--write-calibration", calp)
check("evaluate_bundle --paired runs and writes a real calibration", r.returncode == 0 and calp.exists() and not json.load(open(calp)).get("simulated"))
m2 = WaneesFusionModel(ROOT, m.cfg, __import__("fusion.calibration", fromlist=["x"]).Calibration(calp))
r = m2.fuse_probs(face=Pf2[0], voice=(Pv2[0], cov))
check("the model loads that calibration and reports a measured accuracy (or None for a thin bin)", r.expected_accuracy is None or 0 <= r.expected_accuracy <= 1)
# temperature
sharp = Pf ** 3.0; sharp /= sharp.sum(1, keepdims=True); np.savez(tmp / "fv.npz", probs=sharp, labels=yf, covered=np.ones(L.N, bool))
r = sh("tools/fit_temperature.py", "--probs", tmp / "fv.npz", "--channel", "face")
Tbest = float(r.stdout.split("best     T=")[1].split(":")[0]) if "best     T=" in r.stdout else 0
check(f"fit_temperature finds T > 1 for an over-confident channel (T={Tbest:.2f})", r.returncode == 0 and Tbest > 1.0)
# extract_probs (face) on generated images
import cv2
rows = ["path,label"]
for i in range(6):
    cv2.imwrite(str(tmp / f"f{i}.png"), (rng.random((90, 90, 3)) * 255).astype(np.uint8)); rows.append(f"f{i}.png,{['angry','happy','sad','neutral','fear','surprise'][i]}")
(tmp / "man.csv").write_text("\n".join(rows))
if (ROOT / "models/face/child_fer_model.onnx").exists():
    r = sh("tools/extract_probs.py", "--channel", "face", "--manifest", tmp / "man.csv", "--out", tmp / "fx.npz")
    d = np.load(tmp / "fx.npz", allow_pickle=True) if r.returncode == 0 else None
    check("extract_probs (face) saves canonical probabilities and canonical labels", d is not None and d["probs"].shape == (6, 6) and set(d["labels"]) == set(L.CANON))
# integrity + weight guard
check("verify_bundle passes on the shipped bundle", sh("verify_bundle.py").returncode == 0)
fake = tmp / "fake_head.pt"; fake.write_bytes(os.urandom(2000))
r = sh("update_weights.py", "--ser-head", fake)
check("update_weights refuses a head that is not the demo model", r.returncode != 0 and "STOP" in (r.stdout + r.stderr))
print("\nALL PASSED" if ok else "\nSOME FAILED"); sys.exit(0 if ok else 1)
