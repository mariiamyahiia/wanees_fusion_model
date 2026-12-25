#!/usr/bin/env python3
"""Why is the fusion silent?  Run from the app folder:   python tools/check_switches.py
Prints every condition the fusion needs, per child, and the first one that blocks it. Reads only; changes nothing."""
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent if (Path(__file__).resolve().parent.parent / "fusion").exists() else Path.cwd()
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ok = lambda b: "OK     " if b else "MISSING"
print(f"app folder: {ROOT}\n")
cfg = json.load(open(ROOT / "config" / "app_config.json", encoding="utf-8"))
face_in, ambient = bool(cfg.get("face_input_enabled", True)), bool(cfg.get("ambient_emotion_enabled", False))
print(f"{ok(face_in)} config: face_input_enabled = {face_in}        (the fusion hook lives in the camera loop)")
print(f"{ok(ambient)} config: ambient_emotion_enabled = {ambient}   (ships as false; set true in config/app_config.json)")
files = {"face model (ONNX)": "models/face/child_fer_model.onnx", "voice head": "ser_model/demo_inference/checkpoint/best_head.pt",
         "behaviour weights": "models/behavior/best.pt", "fusion package": "fusion/hub.py"}
for n, f in files.items():
    p = ROOT / f
    print(f"{ok(p.exists() and p.stat().st_size > 1000)} file: {n:18s} {f}")
dem = "861f24c6f984"
hp = ROOT / "ser_model/demo_inference/checkpoint/best_head.pt"
if hp.exists():
    import hashlib; h = hashlib.sha256(hp.read_bytes()).hexdigest()
    print(f"        voice head sha256 {h[:12]}...  {'= the DEMO model' if h.startswith(dem) else '!= demo model (' + dem + '...): testing head only, not for final numbers'}")
print()
try:
    from database import db_manager as db
    kids = db.get_all_children()
except Exception as e:
    sys.exit(f"could not read the database: {e}")
if not kids:
    sys.exit("no child profiles in the database yet")
for c in kids:
    p = db.get_robot_prefs(c["child_id"])
    checks = [("guardian_consent given (consent screen)", bool(p.get("guardian_consent"))),
              ("camera_enabled", bool(p.get("camera_enabled"))),
              ("emotion_observation (Robot settings)", bool(p.get("emotion_observation"))),
              ("microphone_enabled (needed for the voice channel)", bool(p.get("microphone_enabled")))]
    print(f"child {c['child_id']}: {c.get('name')}")
    for n, v in checks:
        print(f"   {ok(v)} {n}")
    blockers = [n for n, v in checks[:3] if not v] + ([] if ambient else ["config ambient_emotion_enabled"])
    print("   -> fusion WILL run for this child" if not blockers else f"   -> fusion BLOCKED by: {', '.join(blockers)}")
