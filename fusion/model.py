"""WaneesFusionModel - the three recognisers (face, voice, behaviour) and the fusion rule behind ONE object.

Technically this is a decision-level (late-fusion) multimodal ensemble with calibrated abstention, shipped as a model bundle:
no neural network was trained jointly (there is no paired face+voice+video dataset); each channel keeps its own trained weights
and the fusion rule combines their probabilities. Everything the rule needs lives in this folder: weights, configuration,
calibration, label spaces, checksums.

    m = WaneesFusionModel.load()                      # the bundle folder (default: the folder this file lives in)
    r = m.predict(face_bgr=img, wav16k=audio)         # one-shot: any subset of the inputs
    r.emotion, r.certainty, r.evidence, r.expected_accuracy, r.distress, r.alert, r.explanation
    r = m.fuse_probs(face=(p6, cov6), voice=(p6, cov6))   # from probabilities (used by the evaluation tools)
    s = m.session(); s.push_face(img); s.push_voice(wav); r = s.result()     # streaming, time-aware
"""
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import labels as L
from .calibration import Calibration
from .engine import FusionEngine, FusedState, Observation

VERSION = "1.0.0"


@dataclass
class FusionResult:
    emotion: str | None            # canonical label, or None when the model abstains
    certainty: float               # fused probability of the winning class (a model score, NOT an accuracy)
    evidence: str                  # strong | moderate | weak | none
    expected_accuracy: float | None  # measured accuracy at this certainty (None until a calibration file exists)
    expected_accuracy_n: int
    uncertain: bool
    reason: str                    # ok | no_signal | low_confidence | modalities_disagree
    distress: float
    alert: float
    channels_used: list
    votes: dict
    probs: dict
    explanation: str

    def to_dict(self):
        return asdict(self)


def result_from_state(st: FusedState) -> FusionResult:
    return FusionResult(st.emotion, float(st.confidence), st.evidence, st.expected_accuracy, st.expected_accuracy_n,
                        bool(st.uncertain), st.reason, float(st.distress), float(st.alert), sorted(st.used),
                        st.votes, st.probs, st.note)


def behavior_scores(probs_by_class: dict, meta: dict):
    """5 behaviour-class probabilities -> (distress boost, head-banging-style alert, top class). Same rule the app uses."""
    dw, alerts = meta.get("distress_weight", {}), set(meta.get("always_alert", []))
    boost = float(min(1.0, sum(p * float(dw.get(c, 0.0)) for c, p in probs_by_class.items())))
    alert = float(min(1.0, sum(p * float(dw.get(c, 0.0)) for c, p in probs_by_class.items() if c in alerts)))
    return boost, alert, max(probs_by_class, key=probs_by_class.get)


class WaneesFusionModel:
    def __init__(self, root, cfg, calib):
        self.root, self.cfg, self.calib = Path(root), cfg, calib
        self._face = self._ser = self._beh = None
        bl = self.root / "config" / "behavior_labels.json"
        self.behavior_meta = json.load(open(bl, encoding="utf-8")) if bl.exists() else {}

    @classmethod
    def load(cls, root=None, calibration=True):
        root = Path(root) if root else Path(__file__).resolve().parent.parent
        cfg = json.load(open(root / "fusion" / "fusion_config.json", encoding="utf-8"))
        cp = root / "fusion" / cfg.get("calibration_file", "fusion_calibration.json")
        return cls(root, cfg, Calibration(cp if calibration else None))

    # ------------------------------------------------------------------ what is installed
    def status(self) -> dict:
        r = self.root
        def has(f, n=1000):
            return (r / f).exists() and (r / f).stat().st_size > n
        st = {"face": "ready" if has("models/face/child_fer_model.onnx") else "missing models/face/child_fer_model.onnx",
              "voice": "ready" if has("ser_model/demo_inference/checkpoint/best_head.pt", 1_000_000) else "missing real SER head",
              "behavior": "ready" if has("models/behavior/best.pt", 1_000_000) and self.behavior_meta else "missing best.pt or behavior_labels.json",
              "calibration": (f"measured, {self.calib.meta.get('segments', '?')} segments" if self.calib.available
                              else "none yet (certainty is a model score, accuracy not measured)")}
        if (r / "ser_model" / "CHECKPOINT_NOT_DEMO.txt").exists():
            st["voice"] += " (NOT the demo head: testing only)"
        return st

    # ------------------------------------------------------------------ channels
    def face_probs(self, face_bgr):
        if self._face is None:
            from .face_onnx import FaceEmotionONNX
            self._face = FaceEmotionONNX(self.root / "models" / "face" / "child_fer_model.onnx")
        return self._face.probs(face_bgr), np.ones(L.N, bool)

    def voice_probs(self, wav16k):
        """-> (p6, covered6) or None if the clip is not speech / too short."""
        if self._ser is None:
            from .ser_adapter import SERAdapter
            self._ser = SERAdapter(self.root, cfg=self.cfg.get("voice", {}))
            if not self._ser.available():
                raise RuntimeError(self._ser.error)
        r = self._ser.predict(wav16k)
        return None if r is None else (r[0], r[1])

    def behavior_probs(self, frames_rgb):
        """13 RGB frames (256x256, one fixed person crop) -> {class: prob}"""
        if self._beh is None:
            from .behavior_adapter import BehaviorAdapter
            self._beh = BehaviorAdapter(self.root, self.cfg.get("behavior", {}))
            if not self._beh.available():
                raise RuntimeError(self._beh.error)
        return self._beh._predict(frames_rgb)

    # ------------------------------------------------------------------ fusion
    def _engine(self):
        return FusionEngine(self.cfg, calib=self.calib)

    def fuse_probs(self, face=None, voice=None, behavior=None, now: float = 0.0) -> FusionResult:
        """face/voice: (p6, covered6) or a 6-vector; behavior: {class: prob}. Any subset. Stateless."""
        eng = self._engine()
        for mod, v in (("face", face), ("voice", voice)):
            if v is None:
                continue
            p, cov = (v if isinstance(v, tuple) else (np.asarray(v, np.float32), np.ones(L.N, bool)))
            eng.update(Observation(mod, now, np.asarray(p, np.float32), np.asarray(cov, bool)))
        if behavior is not None:
            boost, alert, lab = behavior_scores(behavior, self.behavior_meta)
            eng.update(Observation("behavior", now, np.zeros(L.N, np.float32), np.zeros(L.N, bool),
                                   distress_boost=boost, alert=alert, meta={"behavior_label": lab}))
        return result_from_state(eng.fuse(now))

    def predict(self, face_bgr=None, wav16k=None, clip_rgb=None) -> FusionResult:
        face = self.face_probs(face_bgr) if face_bgr is not None else None
        voice = self.voice_probs(wav16k) if wav16k is not None else None
        beh = self.behavior_probs(clip_rgb) if clip_rgb is not None else None
        return self.fuse_probs(face, voice, beh)

    def session(self):
        return FusionSession(self)


class FusionSession:
    """Time-aware streaming use: readings accumulate, age and fade exactly as in the app."""
    def __init__(self, model: WaneesFusionModel):
        self.m, self.engine = model, model._engine()

    def push_face(self, face_bgr, t=None):
        p, c = self.m.face_probs(face_bgr)
        self.engine.update(Observation("face", time.time() if t is None else t, p, c))

    def push_voice(self, wav16k, t=None):
        r = self.m.voice_probs(wav16k)
        if r is not None:
            self.engine.update(Observation("voice", time.time() if t is None else t, r[0], r[1]))

    def push_behavior(self, probs_by_class, t=None):
        boost, alert, lab = behavior_scores(probs_by_class, self.m.behavior_meta)
        self.engine.update(Observation("behavior", time.time() if t is None else t, np.zeros(L.N, np.float32),
                                       np.zeros(L.N, bool), distress_boost=boost, alert=alert, meta={"behavior_label": lab}))

    def result(self, now=None) -> FusionResult:
        return result_from_state(self.engine.fuse(time.time() if now is None else now))
