"""Tests the behaviour adapter's frame sampling / cropping / score mapping with a FAKE model (no torch needed).
Run:  python tools/test_behavior_adapter.py"""
import json, os, sys, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = next(r for r in (os.path.join(HERE, "..", "app_drop_in"), os.path.join(HERE, "..")) if os.path.isdir(os.path.join(r, "fusion")))
sys.path.insert(0, ROOT)
from fusion.behavior_adapter import BehaviorAdapter, FRAMES

root = tempfile.mkdtemp(); os.makedirs(root + "/config")
_m = next(p for p in (os.path.join(HERE, "..", "config_examples", "behavior_labels.json"), os.path.join(HERE, "..", "config", "behavior_labels.json")) if os.path.exists(p))
meta = json.load(open(_m))
json.dump(meta, open(root + "/config/behavior_labels.json", "w"))
cfg = json.load(open(os.path.join(ROOT, "fusion", "fusion_config.json")))["behavior"]
seen = {}
def fake(frames):
    seen["n"], seen["shape"] = len(frames), frames[0].shape; seen["diff"] = len({f.tobytes()[:0] for f in frames})
    return {"arm_flapping": 0.1, "hand_action": 0.0, "head_banging": 0.8, "spinning": 0.0, "no_behavior": 0.1}
a = BehaviorAdapter(root, cfg, predictor=fake); assert a.available()
ok = True
def check(n, c):
    global ok; print(("PASS  " if c else "FAIL  ") + n); ok &= bool(c)

for fps in (30, 12):                                   # camera speed must not matter
    a._frames.clear(); a._last_push = a._last_infer = 0
    out = None
    for i in range(int(4 * fps)):
        t = 100 + i / fps
        frame = np.full((480, 640, 3), i % 255, np.uint8)
        a.push_frame(frame, t, face_box=(250, 100, 100, 100))
        out = a.maybe_infer(t) or out
    sel_ts = None
    check(f"{fps} fps camera: model called with {FRAMES} frames of 224x224x3", seen["n"] == FRAMES and seen["shape"] == (256, 256, 3))
    check(f"{fps} fps camera: inference produced a result", out is not None)
boost, alert, label, probs = out
check("head_banging 0.8 -> alert 0.8, label head_banging", abs(alert - 0.8) < 1e-6 and label == "head_banging")
check("boost = sum p*w = 0.8*1.0+0.1*0.3 = 0.83", abs(boost - 0.83) < 1e-6)
# stride: second call within 2 s returns None
check("stride limit respected", a.maybe_infer(a._last_infer + 0.5) is None)
# the crop box is FIXED for the whole window even when the face box jitters (training: one fixed box per clip)
rng = np.random.default_rng(0); a._frames.clear(); a._last_push = a._last_infer = 0
for i in range(50):
    t = 500 + i / 15
    jitter = tuple(int(v) for v in (250 + rng.integers(-15, 15), 100 + rng.integers(-15, 15), 100, 100))
    a.push_frame(np.zeros((480, 640, 3), np.uint8), t, face_box=jitter); a.maybe_infer(t)
b = a.last_box; items = list(a._frames)
check("window box is one square inside the frame", b is not None and b[2] > 0 and b[0] >= 0 and b[1] >= 0 and b[0] + b[2] <= 640 and b[1] + b[2] <= 480)
check("whole-person size: side ~ body_scale(5.5) x face width = 550 -> clamped to frame height 480", b[2] == 480)
check("box source = face", a.box_source == "face")
# no face for a while -> reuses last known face up to box_hold_s, then centre square
a._frames.clear(); a._last_push = a._last_infer = 0; a._last_face = (899.0, (250.0, 100.0, 100.0, 100.0))
for i in range(40):
    t = 900 + i / 15; a.push_frame(np.zeros((480, 640, 3), np.uint8), t, face_box=None)
check("no face in window but seen <10 s ago: still 'face' box", (a.maybe_infer(902.6), a.box_source)[1] == "face")
a._frames.clear(); a._last_face = None; a._last_push = a._last_infer = 0
for i in range(40):
    t = 900 + i / 15; a.push_frame(np.zeros((480, 640, 3), np.uint8), t, face_box=None)
a.maybe_infer(902.6); check("never saw a face: centre square", a.box_source == "center")
# a person detector (YOLO) takes priority and gives side = person max(w,h) x 1.1
a2 = BehaviorAdapter(root, cfg, predictor=fake, person_fn=lambda f: (200, 50, 120, 300)); a2.available()
for i in range(40):
    t = 700 + i / 15; a2.push_frame(np.zeros((480, 640, 3), np.uint8), t, face_box=None)
a2.maybe_infer(702.6)
check("person detector: box side = 300 x 1.1 = 330, centred on the person", a2.box_source == "person" and a2.last_box[2] == 330 and abs((a2.last_box[0] + 165) - 260) <= 1)

# regression: the real _predict path (no injected predictor) must load the model BEFORE using the module
class _FakeSM:
    CLASSES = ["arm_flapping", "hand_action", "head_banging", "spinning", "no_behavior"]
    @staticmethod
    def predict_frames(model, frames):
        return {"class": "no_behavior", "stimming_score": 0.1, "probs": {c: (0.6 if c == "no_behavior" else 0.1) for c in _FakeSM.CLASSES}}
real = BehaviorAdapter(root, cfg); real.available = lambda: True
def _fake_load():
    real._sm = _FakeSM; real._model = object(); return real._model
real._load = _fake_load
out_probs = real._predict([np.zeros((256, 256, 3), np.uint8)] * 13)
check("_predict loads the model first, then calls predict_frames (was a NoneType crash)", abs(out_probs["no_behavior"] - 0.6) < 1e-9)

# YOLO decode / selection (pure numpy)
from fusion.person_yolo import decode, pick_person
N = 50; out = np.zeros((1, 84, N), np.float32)
out[0, :4, 0] = [160, 160, 100, 200]; out[0, 4, 0] = 0.9           # person A (centre of 320 canvas)
out[0, :4, 1] = [40, 160, 60, 150]; out[0, 4, 1] = 0.8             # person B (left)
out[0, :4, 2] = [160, 160, 100, 200]; out[0, 4, 2] = 0.6           # duplicate of A -> NMS removes
out[0, 4 + 17, 3] = 0.99                                           # a 'dog' only -> ignored
d = decode(out, ratio=0.5, pad=(0, 40), conf=0.35, iou=0.5, frame_hw=(480, 640))
check("YOLO decode: 2 persons after NMS, dog ignored", len(d) == 2)
pa = pick_person(d, (480, 640)); check("pick_person: most central fully visible (A)", pa is not None and abs((pa[0] + pa[2] / 2) / 640 - 0.5) < 0.05)
check("pick_person: empty -> None", pick_person([], (480, 640)) is None)
print("\nALL PASSED" if ok else "\nSOME FAILED"); sys.exit(0 if ok else 1)
