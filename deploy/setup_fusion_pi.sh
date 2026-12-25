#!/usr/bin/env bash
# Adds the multimodal fusion (face + voice + behaviour) to an app that already ran deploy/setup_pi.sh.
# Run from the app folder:   bash deploy/setup_fusion_pi.sh
# NOT yet run on a real Pi 5 by the author - treat the first run as a test, then run the benchmark.
set -e
APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"; cd "$APP_DIR"
[ -d .venv ] || { echo "Run deploy/setup_pi.sh first (no .venv found)"; exit 1; }
sudo apt-get install -y libsndfile1
.venv/bin/pip install -r deploy/requirements-fusion-pi.txt
for f in models/face/child_fer_model.onnx models/behavior/best.pt config/behavior_labels.json \
         ser_model/demo_inference/checkpoint/best_head.pt; do
  [ -e "$f" ] && echo "ok       $f" || echo "MISSING  $f   (that channel stays off until you add it)"
done
echo "-- unit tests";  .venv/bin/python tools/test_fusion_synthetic.py | tail -1; .venv/bin/python tools/test_behavior_adapter.py | tail -1
echo "-- benchmark (close the app first):"; .venv/bin/python tools/benchmark_pi.py
echo
echo "Next: in config/app_config.json set \"ambient_emotion_enabled\": true, and in the app's Robot settings switch ON"
echo "'Emotion observation' for the child (parent decision; it is OFF by default)."
