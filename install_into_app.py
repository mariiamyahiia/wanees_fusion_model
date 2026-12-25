#!/usr/bin/env python3
"""ONE command for the app teammate:   python install_into_app.py --app "/path/to/Autistic-Kid-Companion-App-wanees-os" [--dry-run] [--download-backbone]
Verifies this bundle, copies models + fusion code into the app, applies the 6 small app patches (backups: *.bak), runs the self-tests.
Nothing runs in the app until the privacy switches are on (see README: 'Switches')."""
import argparse, filecmp, shutil, subprocess, sys
from pathlib import Path
B = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--app", required=True); ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--download-backbone", action="store_true", help="download the speech backbone (~380 MB, needs internet once)")
a = ap.parse_args(); app = Path(a.app)
say = lambda m: print(("[dry-run] " if a.dry_run else "") + m)
if subprocess.run([sys.executable, str(B / "verify_bundle.py")]).returncode:
    sys.exit("bundle failed its integrity check - re-copy it (transfer problem?)")
for need in ("main.py", "core/face_input.py", "speech/stt_engine.py", "database/db_manager.py", "vision/emotion_predictor.py"):
    if not (app / need).exists(): sys.exit(f"{app} does not look like the Wanees app: {need} is missing")
plan = [("fusion", "fusion"), ("third_party", "third_party"), ("models", "models"), ("ser_model", "ser_model"), ("config", "config"), ("deploy", "deploy"), ("tools", "tools")]
for src, dst in plan:
    s, d = B / src, app / dst
    if not s.exists(): continue
    cfg_old = d / "fusion_config.json" if src == "fusion" else None
    if cfg_old is not None and cfg_old.exists() and not filecmp.cmp(cfg_old, s / "fusion_config.json", shallow=False):
        say(f"keeping a copy of your existing fusion_config.json as fusion_config.json.bak"); 
        if not a.dry_run: shutil.copy2(cfg_old, str(cfg_old) + ".bak")
    say(f"copy {src}/ -> {dst}/")
    if not a.dry_run: shutil.copytree(s, d, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "logs"))
py = [sys.executable, str(B / "tools" / "apply_patches.py"), str(app)] + (["--check"] if a.dry_run else [])
say("apply app patches"); r = subprocess.run(py); 
if r.returncode: sys.exit("patching failed - nothing else was changed after that point; send me the message above")
if not a.dry_run:
    if a.download_backbone:
        subprocess.run([sys.executable, "-c", "import yaml;from transformers import AutoFeatureExtractor,HubertModel;c=yaml.safe_load(open('ser_model/code/configs/model_config.yaml'))['backbone'];"
                        "AutoFeatureExtractor.from_pretrained(c['name'],revision=c['revision']);HubertModel.from_pretrained(c['name'],revision=c['revision']);print('backbone cached')"], cwd=app)
    for t in ("tools/test_fusion_synthetic.py", "tools/test_behavior_adapter.py"):
        r = subprocess.run([sys.executable, t], cwd=app, capture_output=True, text=True); last = (r.stdout.strip().splitlines() or ["?"])[-1]
        print(f"self-test {t}: {last}")
    subprocess.run([sys.executable, "tools/check_switches.py"], cwd=app)
print("\nDONE. Next: pip install -r requirements_fusion.txt, then switch ON: config ambient_emotion_enabled, and per child: consent screen, Camera, Emotion observation.")
