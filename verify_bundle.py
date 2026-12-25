#!/usr/bin/env python3
"""Integrity check: every file of the bundle must match bundle_manifest.json (sha256).
   python verify_bundle.py            check          |          python verify_bundle.py --write      regenerate the manifest (after you change weights/config)"""
import hashlib, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
SKIP = {"bundle_manifest.json", "EVALUATION.md", "evaluation_report.json"}
def files():
    for p in sorted(ROOT.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc" and p.name not in SKIP and not p.name.endswith(".bak") and "logs" not in p.relative_to(ROOT).parts:
            yield p
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
mp = ROOT / "bundle_manifest.json"
if "--write" in sys.argv:
    man = {"bundle": "wanees_fusion_model", "version": (ROOT / "VERSION").read_text().strip(), "created": time.strftime("%Y-%m-%d %H:%M"),
           "files": {str(p.relative_to(ROOT)): {"sha256": sha(p), "bytes": p.stat().st_size} for p in files()}}
    json.dump(man, open(mp, "w"), indent=1); print(f"manifest written: {len(man['files'])} files"); sys.exit(0)
man = json.load(open(mp)); bad = 0
for rel, info in man["files"].items():
    p = ROOT / rel
    if not p.exists(): print("MISSING ", rel); bad += 1
    elif sha(p) != info["sha256"]: print("CHANGED ", rel); bad += 1
extra = [str(p.relative_to(ROOT)) for p in files() if str(p.relative_to(ROOT)) not in man["files"]]
for e in extra: print("EXTRA   ", e)
print(f"bundle {man['version']} ({man['created']}): {'OK, all ' + str(len(man['files'])) + ' files match' if not bad else str(bad) + ' problem(s)'}" + (f", {len(extra)} extra file(s)" if extra else ""))
sys.exit(1 if bad else 0)
