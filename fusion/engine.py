"""Decision-level (late) fusion of face + voice + behaviour.  Pure numpy, no Qt, no camera.

WHY LATE FUSION
  The three models were trained on different data with different label sets and there is no
  dataset that has face + voice + video of the SAME child with the SAME labels, so a joint
  (early/feature-level) model cannot be trained.  Late fusion needs no paired data, degrades
  gracefully when a sensor is silent, and every decision can be explained to a therapist.

PIPELINE (per modality, then across modalities)
  1. calibrate : temperature-scale the probabilities (T from config, fit in Step 7)
  2. gate      : if max prob < gate  -> observation is 'uncertain' and is NOT used
  3. decay     : each observation loses weight 2^(-age/half_life)  (voice is sparse -> long half-life)
  4. combine   : weighted linear opinion pool (default) or weighted geometric pool, per class,
                 only over modalities that can express that class (SER has no 'surprise')
  5. decide    : below min_fused_confidence, or modalities disagree with a thin margin
                 -> 'uncertain' (the project rule: fail to silence, never act on a guess)
  6. distress  : P(anger)+P(fear)+P(sadness) (+ capped behaviour boost) must stay high for
                 sustain_s, then one event is raised and a cooldown starts.
"""
import json
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from . import labels as L
from .calibration import Calibration

EPS = 1e-6


@dataclass
class Observation:
    modality: str                 # 'face' | 'voice' | 'behavior'
    t: float                      # time.time() when the evidence was captured
    probs: np.ndarray             # (6,) canonical order
    covered: np.ndarray           # (6,) bool - classes this modality can express
    distress_boost: float = 0.0   # behaviour only: 0..1 evidence of distress/dysregulation, not an emotion class
    alert: float = 0.0            # behaviour only: part of the boost from 'always alert' classes (e.g. head banging)
    meta: dict = field(default_factory=dict)
    gated: bool = False           # True -> too unsure, kept only for the log


@dataclass
class FusedState:
    t: float
    emotion: str | None           # canonical label, or None when uncertain / no signal
    confidence: float
    probs: dict
    distress: float
    alert: float                  # behaviour-only safety evidence (head banging etc.), 0..1
    uncertain: bool
    reason: str                   # ok | no_signal | low_confidence | modalities_disagree
    used: dict                    # modality -> effective weight actually used
    votes: dict                   # modality -> {"label","conf","age_s","gated"}
    note: str                     # plain-language explanation for the therapist / parent
    emo_distress: float = 0.0     # distress from face/voice (+soft behaviour boost), WITHOUT the head-banging alert
    n_channels: int = 0           # emotion channels that contributed (face, voice)
    agreement: float = 0.0        # share of those channels whose own top class equals the fused one
    evidence: str = "none"        # strong | moderate | weak | none  (how well-supported the answer is; NOT an accuracy)
    expected_accuracy: float | None = None   # measured accuracy at this certainty (needs fusion_calibration.json), else None
    expected_accuracy_n: int = 0

    def to_json(self):
        return {"t": round(self.t, 3), "emotion": self.emotion, "confidence": round(self.confidence, 3),
                "probs": {k: round(v, 3) for k, v in self.probs.items()}, "distress": round(self.distress, 3), "alert": round(self.alert, 3),
                "n_channels": self.n_channels, "agreement": round(self.agreement, 2), "evidence": self.evidence,
                "expected_accuracy": None if self.expected_accuracy is None else round(self.expected_accuracy, 3),
                "expected_accuracy_n": self.expected_accuracy_n,
                "uncertain": self.uncertain, "reason": self.reason, "used": self.used,
                "votes": self.votes, "note": self.note}


def temper(p: np.ndarray, cov: np.ndarray, T: float) -> np.ndarray:
    """Temperature-scale probabilities over the covered classes only."""
    if abs(T - 1.0) < 1e-6:
        return p
    q = np.where(cov, np.log(np.clip(p, EPS, 1.0)) / T, -np.inf)
    q = np.exp(q - q[cov].max())
    q[~cov] = 0.0
    return (q / q.sum()).astype(np.float32)


def prepare_reading(p: np.ndarray, cov: np.ndarray, mcfg: dict) -> np.ndarray:
    """What every reading goes through before it is used: probability smoothing, then temperature scaling."""
    eps = float(mcfg.get("smoothing", 0.0))
    if eps > 0 and cov.any():
        k = int(cov.sum())
        p = np.where(cov, (1 - eps) * p + eps / k, 0.0).astype(np.float32)
    return temper(p, cov, float(mcfg.get("temperature", 1.0)))


class FusionEngine:
    def __init__(self, cfg: dict | str | None = None, calib_path=None, calib=None):
        if isinstance(cfg, str):
            cfg = json.load(open(cfg, encoding="utf-8"))
        self.cfg = cfg or {}
        self.calib = calib if calib is not None else Calibration(calib_path)
        self.mods = self.cfg.get("modalities", {})
        self._hist = {m: deque(maxlen=40) for m in self.mods}
        self._lock = threading.Lock()
        # step() state
        self._cand, self._cand_since, self._last_emitted = None, 0.0, None
        self._dist_since, self._last_distress = None, -1e18

    # ------------------------------------------------------------------ input
    def update(self, obs: Observation):
        m = self.mods.get(obs.modality)
        if not m or not m.get("enabled", True):
            return
        p = prepare_reading(obs.probs, obs.covered, m)
        obs.probs = p
        top = float(p[obs.covered].max()) if obs.covered.any() else 0.0
        obs.gated = top < float(m.get("gate", 0.55)) and obs.distress_boost <= 0
        with self._lock:
            self._hist[obs.modality].append(obs)

    def reset(self):
        with self._lock:
            for d in self._hist.values():
                d.clear()
            self._cand = self._last_emitted = None
            self._dist_since = None

    # ----------------------------------------------------------------- fusion
    def _decay(self, mod, age):
        hl = float(self.mods[mod].get("half_life_s", 5.0))
        return 0.5 ** (max(0.0, age) / hl)

    def _modality_evidence(self, mod, now):
        """Time-decayed average of the non-gated observations of one modality."""
        obs = [o for o in self._hist[mod] if not o.gated]
        if not obs:
            return None
        ws = np.array([self._decay(mod, now - o.t) for o in obs], dtype=np.float64)
        if ws.max() < 1e-3:
            return None
        p = sum(w * o.probs for w, o in zip(ws, obs)) / ws.sum()
        cov = obs[-1].covered
        boost = sum(w * o.distress_boost for w, o in zip(ws, obs)) / ws.sum()
        alert = sum(w * o.alert for w, o in zip(ws, obs)) / ws.sum()
        eff_w = float(self.mods[mod].get("weight", 1.0)) * float(ws.max())     # freshness-scaled
        fresh = float(ws.max())
        return p.astype(np.float32), cov, eff_w, float(boost), now - obs[-1].t, float(alert) * fresh

    def fuse(self, now: float | None = None) -> FusedState:
        now = time.time() if now is None else now
        with self._lock:
            ev = {m: self._modality_evidence(m, now) for m in self.mods}
            latest = {m: (self._hist[m][-1] if self._hist[m] else None) for m in self.mods}
        min_w = float(self.cfg.get("min_effective_weight", 0.15))
        active = {m: e for m, e in ev.items()
                  if e is not None and e[2] >= min_w and (e[1].any() or m == "behavior")}

        votes = {}
        for m, o in latest.items():
            if o is None:
                continue
            if o.covered.any():
                k = int(np.argmax(o.probs))
                votes[m] = {"label": L.CANON[k], "conf": round(float(o.probs[k]), 3),
                            "age_s": round(now - o.t, 1), "gated": bool(o.gated)}
            else:   # behaviour: evidence of distress, not an emotion class
                votes[m] = {"label": o.meta.get("behavior_label", "behaviour"),
                            "conf": round(float(o.distress_boost), 3),
                            "age_s": round(now - o.t, 1), "gated": False}

        # behaviour has no emotion classes -> it only contributes distress_boost
        emo = {m: e for m, e in active.items() if m != "behavior" or e[1].any()}
        boost, alert, beh_label = 0.0, 0.0, None
        if "behavior" in active:
            cap = float(self.cfg.get("distress", {}).get("behavior_boost_cap", 0.25))
            boost = min(cap, active["behavior"][3] * active["behavior"][2])
            alert = float(active["behavior"][5])
            lo = latest.get("behavior")
            beh_label = lo.meta.get("behavior_label") if lo else None

        if not emo or all(e[1].sum() == 0 for e in emo.values()):
            d = max(min(1.0, boost), alert)
            note = "No usable signal right now."
            if boost > 0 or alert > 0:
                note = (f"Only behaviour evidence ({beh_label}: distress {max(boost, alert):.2f}); "
                        "no face/voice reading.")
            return FusedState(now, None, 0.0, {}, d, alert, True, "no_signal", {}, votes, note,
                              emo_distress=min(1.0, boost))

        rule = self.cfg.get("rule", "linear")
        num, den = np.zeros(L.N), np.zeros(L.N)
        for m, (p, cov, w, _b, _age, _al) in emo.items():
            if not cov.any():
                continue
            if rule == "log_linear":
                num += np.where(cov, w * np.log(np.clip(p, EPS, 1.0)), 0.0)
            else:
                num += np.where(cov, w * p, 0.0)
            den += np.where(cov, w, 0.0)
        q = np.where(den > 0, num / np.maximum(den, EPS), 0.0 if rule != "log_linear" else -np.inf)
        if rule == "log_linear":
            q = np.exp(q - q[den > 0].max())
            q[den == 0] = 0.0
        q = (q / q.sum()).astype(np.float32)

        order = np.argsort(q)[::-1]
        top, second = int(order[0]), int(order[1])
        conf = float(q[top])
        used = {m: round(e[2], 3) for m, e in emo.items()}
        # stimming while clearly happy is usually excitement, not distress -> suppress the soft boost
        # (head banging etc. = 'alert' part is never suppressed)
        if L.CANON[top] == "happy" and conf >= 0.6:
            boost *= float(self.cfg.get("distress", {}).get("behavior_boost_if_happy", 0.0))
        emo_distress = min(1.0, float(q[L.DISTRESS_IDX].sum()) + boost)
        distress = max(emo_distress, alert)

        argmaxes = {m: int(np.argmax(e[0])) for m, e in emo.items()}
        disagree = len(set(argmaxes.values())) > 1
        margin = conf - float(q[second])

        reason, uncertain = "ok", False
        if disagree and (margin < float(self.cfg.get("disagreement_margin", 0.10))
                         or conf < float(self.cfg.get("min_fused_confidence", 0.55))):
            reason, uncertain = "modalities_disagree", True      # most informative cause first
        elif conf < float(self.cfg.get("min_fused_confidence", 0.55)):
            reason, uncertain = "low_confidence", True

        n_ch = len(emo)
        agree_n = sum(1 for m in emo if argmaxes[m] == top)
        agreement = agree_n / n_ch if n_ch else 0.0
        evidence = "none"
        if not uncertain:
            if n_ch >= 2 and agree_n == n_ch:
                evidence = "strong" if conf >= float(self.cfg.get("strong_conf", 0.75)) else "moderate"
            elif n_ch == 1:
                evidence = "moderate" if conf >= float(self.cfg.get("single_channel_moderate_conf", 0.70)) else "weak"
            else:
                evidence = "weak"          # answered although the channels disagreed: the stronger one won
        exp_acc, exp_n = (None, 0) if uncertain else self.calib.expected(conf)

        parts = [f"{m}: {L.CANON[argmaxes[m]]} {emo[m][0][argmaxes[m]]:.2f} ({emo[m][4]:.0f}s ago, weight {used[m]:.2f})"
                 for m in emo]
        if boost > 0:
            parts.append(f"behaviour ({beh_label}): +{boost:.2f} distress")
        if alert > 0:
            parts.append(f"behaviour ALERT {beh_label} {alert:.2f}")
        verdict = (f"-> {L.CANON[top]} {conf:.2f}" if not uncertain
                   else f"-> uncertain ({reason.replace('_', ' ')}), no action taken")
        if disagree and not uncertain:
            verdict += " (face and voice disagreed; stronger evidence won)"
        if not uncertain:
            verdict += f" | evidence {evidence} ({agree_n}/{n_ch} channels agree)"
            verdict += (f" | measured accuracy at this certainty ~{exp_acc:.0%} (n={exp_n})" if exp_acc is not None
                        else " | accuracy not measured yet")
        note = "; ".join(parts) + " " + verdict
        return FusedState(now, None if uncertain else L.CANON[top], conf,
                          {L.CANON[i]: float(q[i]) for i in range(L.N)}, distress, alert, uncertain,
                          reason, used, votes, note, emo_distress=emo_distress,
                          n_channels=n_ch, agreement=agreement, evidence=evidence,
                          expected_accuracy=exp_acc, expected_accuracy_n=exp_n)

    # ------------------------------------------------- events (called ~2x / second)
    def step(self, now: float | None = None):
        """-> (FusedState, new_emotion_or_None, distress_event_bool)."""
        now = time.time() if now is None else now
        st = self.fuse(now)

        new_emotion = None
        if st.emotion is not None:
            if st.emotion == self._cand:
                if (now - self._cand_since) >= float(self.cfg.get("stable_s", 2.0)) \
                        and st.emotion != self._last_emitted:
                    new_emotion, self._last_emitted = st.emotion, st.emotion
            else:
                self._cand, self._cand_since = st.emotion, now
        else:
            self._cand = None

        dcfg = self.cfg.get("distress", {})
        ev = False
        # one voice clip decays slowly and would look 'sustained' for many seconds: count INDEPENDENT readings instead
        win, need = float(dcfg.get("reading_window_s", 12.0)), int(dcfg.get("min_readings", 2))
        with self._lock:
            n_read = sum(1 for h in self._hist.values() for o in h
                         if not o.gated and now - o.t <= win and (o.covered.any() or o.distress_boost > 0))
        thr = float(dcfg.get("threshold", 0.50))
        alert_hit = st.alert >= float(dcfg.get("alert_threshold", 0.6))
        emo_ok = st.reason not in ("no_signal", "low_confidence") and st.emo_distress >= thr
        # distress seen by face/voice -> normal rule.  Head-banging alert on its own -> only if alert_alone_fires, slower.
        ok = (emo_ok or (alert_hit and bool(dcfg.get("alert_alone_fires", True)))) and n_read >= need
        sustain = float(dcfg.get("sustain_s", 4.0)) if emo_ok else float(dcfg.get("alert_sustain_s", 6.0))
        if ok:
            if self._dist_since is None:
                self._dist_since = now
            if (now - self._dist_since) >= sustain and (now - self._last_distress) >= float(dcfg.get("cooldown_s", 60.0)):
                ev, self._last_distress = True, now
        else:
            self._dist_since = None
        return st, new_emotion, ev
