"""Unit tests for the fusion engine - no camera, no models, no Qt.   Run:  python tools/test_fusion_synthetic.py"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = next(r for r in (os.path.join(HERE, "..", "app_drop_in"), os.path.join(HERE, "..")) if os.path.isdir(os.path.join(r, "fusion")))
sys.path.insert(0, ROOT)
from fusion.engine import FusionEngine, Observation
from fusion import labels as L

CFG = json.load(open(os.path.join(ROOT, "fusion", "fusion_config.json")))
CFG["modalities"]["behavior"]["enabled"] = True


def face_obs(t, **kw):
    d = {k: 0.02 for k in ["angry", "fear", "happy", "neutral", "sad", "surprise"]}
    d.update(kw); p, c = L.vector(d); return Observation("face", t, p, c)


def voice_obs(t, **kw):
    d = {k: 0.02 for k in ["Neutral", "Happy", "Sad", "Angry", "Fear"]}
    d.update(kw); p, c = L.vector(d); return Observation("voice", t, p, c)


def beh_obs(t, boost, alert=0.0, label="head_banging"):
    z = np.zeros(L.N, np.float32)
    return Observation("behavior", t, z, np.zeros(L.N, bool), distress_boost=boost, alert=alert, meta={"behavior_label": label})


def check(name, cond):
    print(("PASS  " if cond else "FAIL  ") + name); return cond


ok = True
# 1 agreement -> confident, boosted
e = FusionEngine(CFG); e.update(face_obs(0, sad=0.7)); e.update(voice_obs(0, Sad=0.8))
s = e.fuse(0.5); ok &= check("agree: sadness wins", s.emotion == "sadness" and not s.uncertain)

# 2 hard disagreement, similar strength -> uncertain, no action
e = FusionEngine(CFG); e.update(face_obs(0, happy=0.8)); e.update(voice_obs(0, Sad=0.8))
s = e.fuse(0.2); ok &= check("disagree: uncertain, emotion None", s.uncertain and s.emotion is None and s.reason == "modalities_disagree")

# 3 low-confidence modality is gated out, the other one decides
e = FusionEngine(CFG)
e.update(face_obs(0, happy=0.30, neutral=0.28, sad=0.2))      # max<0.55 -> gated
e.update(voice_obs(0, Angry=0.8))
s = e.fuse(0.1); ok &= check("gated face ignored, voice decides", s.emotion == "anger" and "face" not in s.used)

# 4 stale voice fades: 40 s later only face remains
e = FusionEngine(CFG); e.update(voice_obs(0, Sad=0.9)); e.update(face_obs(40, happy=0.8))
s = e.fuse(40.5); ok &= check("old voice decayed out", s.emotion == "happy" and "voice" not in s.used)

# 5 SER has no 'surprise': face surprise must survive when voice is neutral-ish
e = FusionEngine(CFG); e.update(face_obs(0, surprise=0.85)); e.update(voice_obs(0, Neutral=0.6))
s = e.fuse(0.1); ok &= check("surprise not erased by SER (no-opinion class)", s.probs["surprise"] > 0.3)

# 6 no signal
s = FusionEngine(CFG).fuse(1.0); ok &= check("no signal -> uncertain/no_signal", s.reason == "no_signal" and s.emotion is None)

# 7 distress needs to be sustained, then fires once, then cooldown
e = FusionEngine(CFG); fired = []; t = 0.0
while t < 12:
    e.update(face_obs(t, fear=0.8)); e.update(voice_obs(t, Fear=0.8)) if int(t) % 3 == 0 else None
    _, _, ev = e.step(t); fired.append(ev); t += 0.5
ok &= check("distress fires exactly once in 12 s (sustain 4 s, cooldown 60 s)", sum(fired) == 1 and fired.index(True) >= 8)

# 8 a short sad blip does NOT fire
e = FusionEngine(CFG); fired = []
for i in range(6):
    t = i * 0.5; e.update(face_obs(t, sad=0.8 if i < 3 else 0.0, happy=0.0 if i < 3 else 0.9)); fired.append(e.step(t)[2])
ok &= check("1.5 s blip of sadness does not fire", not any(fired))

# 9 behaviour boosts distress but never creates an emotion by itself
e = FusionEngine(CFG); e.update(beh_obs(0, 1.0)); s = e.fuse(0.1)
ok &= check("behaviour alone: no emotion, distress>0", s.emotion is None and s.distress > 0)
e.update(face_obs(0, neutral=0.7)); s2 = e.fuse(0.1)
ok &= check("neutral face + distressed behaviour: distress raised above face-only", s2.distress > 0.3 * 0 + 0.25 and s2.emotion == "neutral")

# 10 emotion emission needs stability
e = FusionEngine(CFG); em = []
for i in range(8):
    t = i * 0.5; e.update(face_obs(t, happy=0.8)); em.append(e.step(t)[1])
ok &= check("happy emitted once after 2 s stability", em.count("happy") == 1 and em.index("happy") >= 4)

# 11 log-linear rule also works and agrees on easy cases
c2 = json.loads(json.dumps(CFG)); c2["rule"] = "log_linear"
e = FusionEngine(c2); e.update(face_obs(0, sad=0.7)); e.update(voice_obs(0, Sad=0.8))
s = e.fuse(0.1); ok &= check("log_linear: sadness wins", s.emotion == "sadness")

# 12 stimming while clearly happy is NOT distress (soft boost suppressed)
e = FusionEngine(CFG); e.update(face_obs(0, happy=0.85)); e.update(beh_obs(0, 0.9, 0.0, "arm_flapping"))
s = e.fuse(0.1); ok &= check("happy + arm_flapping: no distress boost", s.emotion == "happy" and s.distress < 0.2)
# 13 head banging alert is never suppressed, even when the face looks happy, and fires an event on its own
e = FusionEngine(CFG); ev = []
for i in range(14):
    t = i * 0.5; e.update(face_obs(t, happy=0.85)); e.update(beh_obs(t, 0.9, 0.9)); ev.append(e.step(t)[2])
ok &= check("head_banging alert beats happy face and fires once", sum(ev) == 1)
# 14 alert alone (no face/voice)
e = FusionEngine(CFG); ev = []
for i in range(14):
    t = i * 0.5; e.update(beh_obs(t, 0.9, 0.9)); ev.append(e.step(t)[2])
ok &= check("head_banging alone (no face/voice) fires", sum(ev) == 1)

# 15 head-banging alert alone needs the longer sustain (6 s), not 4 s
e = FusionEngine(CFG); first = None
for i in range(40):
    t = i * 0.5; e.update(beh_obs(t, 0.9, 0.9))
    if e.step(t)[2] and first is None: first = t
ok &= check("alert-only fires only after >= 6 s", first is not None and first >= 6.0)
# 16 alert_alone_fires=false -> behaviour-only alert never fires, but alert + sad face/voice does
c3 = json.loads(json.dumps(CFG)); c3["distress"]["alert_alone_fires"] = False
e = FusionEngine(c3); ev = []
for i in range(30):
    t = i * 0.5; e.update(beh_obs(t, 0.9, 0.9)); ev.append(e.step(t)[2])
ok &= check("alert_alone_fires=false: behaviour alone stays silent", not any(ev))
e = FusionEngine(c3); ev = []
for i in range(30):
    t = i * 0.5; e.update(beh_obs(t, 0.9, 0.9)); e.update(face_obs(t, sad=0.8)); ev.append(e.step(t)[2])
ok &= check("alert_alone_fires=false: alert + sad face fires (corroborated)", sum(ev) == 1)

# 17 evidence strength (how well supported, NOT accuracy)
e = FusionEngine(CFG); e.update(face_obs(0, sad=0.7)); e.update(voice_obs(0, Sad=0.8)); st = e.fuse(0.1)
ok &= check("2 channels agree + certainty>=0.75 -> evidence strong", st.evidence == "strong" and st.n_channels == 2 and st.agreement == 1.0)
e = FusionEngine(CFG); e.update(face_obs(0, happy=0.8)); st = e.fuse(0.1)
ok &= check("one channel, certainty 0.89 -> at most moderate (no cross-check)", st.evidence == "moderate" and st.n_channels == 1)
e = FusionEngine(CFG); e.update(face_obs(0, happy=0.17)); st = e.fuse(0.1)
ok &= check("one channel, certainty ~0.63 -> weak", st.evidence == "weak" and not st.uncertain)
e = FusionEngine(CFG); e.update(face_obs(0, happy=0.8)); e.update(voice_obs(0, Sad=0.8)); st = e.fuse(0.2)
ok &= check("disagreement -> uncertain, evidence none", st.uncertain and st.evidence == "none")
ok &= check("no calibration file -> expected accuracy None and the note says so", st.expected_accuracy is None)
e = FusionEngine(CFG); e.update(face_obs(0, sad=0.7)); e.update(voice_obs(0, Sad=0.8))
ok &= check("note carries 'accuracy not measured yet' without calibration", "accuracy not measured yet" in e.fuse(0.1).note)

# 18 measured accuracy from a calibration file
import tempfile
cal = os.path.join(tempfile.mkdtemp(), "cal.json")
json.dump({"min_bin_n": 20, "bins": [{"lo": 0.55, "hi": 0.75, "n": 100, "acc_iso": 0.70}, {"lo": 0.75, "hi": 1.0001, "n": 5, "acc_iso": 0.95}]}, open(cal, "w"))
e = FusionEngine(CFG, calib_path=cal); e.update(face_obs(0, sad=0.2)); e.update(voice_obs(0, Sad=0.2)); st = e.fuse(0.1)
ok &= check(f"certainty {st.confidence:.2f} in a well-populated bin -> expected accuracy 0.70 (n=100)", st.expected_accuracy == 0.70 and st.expected_accuracy_n == 100)
e = FusionEngine(CFG, calib_path=cal); e.update(face_obs(0, sad=0.7)); e.update(voice_obs(0, Sad=0.8)); st = e.fuse(0.1)
ok &= check("bin with only 5 ticks is NOT trusted -> None", st.expected_accuracy is None)

# 19 evaluation helpers
import importlib.util
sp = importlib.util.spec_from_file_location("evalf", os.path.join(HERE, "evaluate_fusion.py")); ev = importlib.util.module_from_spec(sp); sp.loader.exec_module(ev)
ok &= check("pool-adjacent-violators makes accuracy non-decreasing", ev.pav([0.9, 0.6, 0.8, 0.95], [10, 10, 10, 10]) == sorted(ev.pav([0.9, 0.6, 0.8, 0.95], [10, 10, 10, 10])))
rows = [(i // 10, "happy", "happy" if i % 5 else "sadness", 0.6) for i in range(100)]      # 80% accurate at stated certainty 0.6
bins, ece = ev.calibration_table(rows)
ok &= check("reliability table: 100 answers, 80% right at certainty 0.6 -> acc 0.80, ECE 0.20", bins[0]["n"] == 100 and abs(bins[0]["acc"] - 0.8) < 1e-9 and abs(ece - 0.2) < 1e-9)
ci = ev.block_bootstrap(rows, 100)
ok &= check("bootstrap interval contains the measured accuracy", ci["acc"][0] <= 0.8 <= ci["acc"][1])

# 20 a saturated model (p = 1.000) must not mean 'certain'
sat = Observation("voice", 0, *L.vector({"Sad": 1.0, "Neutral": 0.0, "Happy": 0.0, "Angry": 0.0, "Fear": 0.0}))
e = FusionEngine(CFG); e.update(sat); st = e.fuse(0.1)
ok &= check(f"voice p=1.000 is smoothed: certainty {st.confidence:.2f} < 0.95", st.confidence < 0.95)

# 21 ONE voice clip must not look 'sustained' (it decays slowly); two independent readings may
e = FusionEngine(CFG); ev = []
e.update(voice_obs(0, Sad=0.9))
for i in range(40):
    ev.append(e.step(i * 0.5)[2])
ok &= check("one voice reading alone never fires a distress event", not any(ev))
e = FusionEngine(CFG); ev = []
for i in range(40):
    t = i * 0.5
    if t in (0.0, 3.0): e.update(voice_obs(t, Sad=0.9))
    ev.append(e.step(t)[2])
ok &= check("two independent voice readings 3 s apart can fire (once)", sum(ev) == 1)

# 22 speech gate
import numpy as np
from fusion.ser_adapter import looks_like_speech
rng = np.random.default_rng(0)
noise = (rng.standard_normal(16000 * 4) * 0.2).astype(np.float32)
hum = (0.3 * np.sin(2 * np.pi * 120 * np.arange(16000 * 4) / 16000)).astype(np.float32)
env = np.repeat(np.maximum(0, np.sin(np.linspace(0, 12 * np.pi, 40))) ** 2, 4000)[:16000 * 4]
speechlike = (rng.standard_normal(16000 * 4) * 0.2 * env).astype(np.float32) + 0.003 * rng.standard_normal(16000 * 4).astype(np.float32)
ok &= check("steady noise is not speech", not looks_like_speech(noise))
ok &= check("steady hum is not speech", not looks_like_speech(hum))
ok &= check("bursty speech-like signal passes", looks_like_speech(speechlike))
ok &= check("silence is not speech", not looks_like_speech(np.zeros(16000 * 4, np.float32)))

print("\nALL PASSED" if ok else "\nSOME FAILED"); sys.exit(0 if ok else 1)
