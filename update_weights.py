#!/usr/bin/env python3
"""Swap a model inside the bundle and refresh the manifest.
  python update_weights.py --ser-head /path/to/REAL/best_head.pt     (verified against the demo hash 861f24c6f984...)
  python update_weights.py --face-onnx new.onnx [--face-info new_info.json] | --behavior best.pt | --calibration fusion_calibration.json"""
import argparse, hashlib, shutil, subprocess, sys
from pathlib import Path
B = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
for n in ("ser-head", "face-onnx", "face-info", "behavior", "calibration"): ap.add_argument("--" + n)
ap.add_argument("--allow-non-demo-head", action="store_true"); a = ap.parse_args()
if a.ser_head:
    h = hashlib.sha256(Path(a.ser_head).read_bytes()).hexdigest()
    if not h.startswith("861f24c6f984") and not a.allow_non_demo_head:
        sys.exit(f"STOP: sha256 {h[:12]}... is not the demo model (861f24c6f984...). Use --allow-non-demo-head for testing only.")
    shutil.copy2(a.ser_head, B / "ser_model/demo_inference/checkpoint/best_head.pt")
    mark = B / "ser_model/CHECKPOINT_NOT_DEMO.txt"
    if h.startswith("861f24c6f984") and mark.exists(): mark.unlink()
    elif not h.startswith("861f24c6f984"): mark.write_text(f"sha256 {h} is NOT the demo model. Testing only.\n")
    print("SER head installed", "(DEMO model)" if h.startswith("861f24c6f984") else "(non-demo, flagged)")
if a.face_onnx: shutil.copy2(a.face_onnx, B / "models/face/child_fer_model.onnx")
if a.face_info: shutil.copy2(a.face_info, B / "models/face/child_fer_model_info.json")
if a.behavior: shutil.copy2(a.behavior, B / "models/behavior/best.pt")
if a.calibration: shutil.copy2(a.calibration, B / "fusion/fusion_calibration.json")
subprocess.run([sys.executable, str(B / "verify_bundle.py"), "--write"])
