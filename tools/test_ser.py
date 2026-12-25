#!/usr/bin/env python3
"""Run the SER model on wav files through the SAME adapter the app uses.
    python tools/test_ser.py clip1.wav clip2.wav        (run from the app folder, after setup_ser.py)
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent if (Path(__file__).resolve().parent.parent / "fusion").exists() else Path.cwd()
sys.path.insert(0, str(ROOT))
from fusion.ser_adapter import SERAdapter, read_wav_16k_mono
from fusion import labels as L

cfg = json.load(open(ROOT / "fusion" / "fusion_config.json"))["voice"]
a = SERAdapter(ROOT, cfg=cfg)
if not a.available():
    sys.exit("SER not ready: " + a.error)
for f in sys.argv[1:]:
    r = a.predict(read_wav_16k_mono(f))
    if r is None:
        print(f, "-> too short"); continue
    p, cov, info = r
    top = max(range(L.N), key=lambda i: p[i] if cov[i] else -1)
    print(f"{f}: {L.CANON[top]} {p[top]:.2f}  ({info['seconds']} s)  " +
          "  ".join(f"{L.CANON[i]}={p[i]:.2f}" for i in range(L.N) if cov[i]))
