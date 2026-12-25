"""FusionHub - the one object the app talks to.  Qt-free; thread-safe.

    hub = FusionHub.instance(app_root)
    hub.push_face_frame(frame_bgr, (x, y, w, h))   # from the camera thread (throttled inside)
    hub.push_voice_wav(path, lang="en-US")         # from STTWorker, after it saves the utterance
    state, new_emotion, distress = hub.tick()       # ~2x / s from the camera thread
Everything degrades gracefully: a missing model just means that modality stays silent.
"""
import json
import queue
import threading
import time
from pathlib import Path

import numpy as np

from . import labels as L
from .engine import FusionEngine, Observation


class FusionHub:
    _inst = None
    _lock = threading.Lock()

    @classmethod
    def peek(cls):
        """The hub if it already exists, else None.  Never creates it (creating it loads the models)."""
        return cls._inst

    @staticmethod
    def _say(msg):
        print(f"[WANEES-OS] fusion: {msg}", flush=True)       # same prefix as the app's own log lines

    @classmethod
    def instance(cls, app_root=None):
        with cls._lock:
            if cls._inst is None:
                cls._inst = cls(app_root or Path(__file__).resolve().parent.parent)
            return cls._inst

    def __init__(self, app_root):
        self.root = Path(app_root)
        self.cfg = json.load(open(Path(__file__).with_name("fusion_config.json"), encoding="utf-8"))
        self.engine = FusionEngine(self.cfg, calib_path=Path(__file__).with_name(self.cfg.get("calibration_file", "fusion_calibration.json")))
        try:                                                   # same opt-in the app already uses for camera emotion
            self.enabled = bool(json.load(open(self.root / "config" / "app_config.json", encoding="utf-8"))
                                .get("ambient_emotion_enabled", False))
            self.parent_ok = False        # set True by the camera loop only while the parent's 'Emotion observation' is ON
        except Exception:
            self.enabled = True                                # no app config (stand-alone tools)
            self.parent_ok = True
        self.status = {"face": "off", "voice": "off", "behavior": "off"}
        self._last_face = 0.0
        self.stats = {"face_used": 0, "face_skipped_small": 0, "face_skipped_blur": 0, "voice_used": 0, "voice_rejected_not_speech": 0, "voice_rejected_too_short": 0}   # why frames were not used
        self._last_log = 0.0
        self._wlock = threading.Lock()
        log_rel = self.cfg.get("log_jsonl")
        self._log_path = (self.root / log_rel) if log_rel else None
        if self._log_path:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)

        # ---- face
        self.face = None
        fp = self.root / "models" / "face" / "child_fer_model.onnx"
        hef = self.root / "models" / "face" / "child_fer_model.hef"
        if self.cfg["modalities"]["face"].get("enabled", True) and fp.exists():
            try:
                if self.cfg["face"].get("backend", "onnx") == "hailo" and hef.exists():
                    try:
                        from .face_hailo import FaceEmotionHailo
                        self.face = FaceEmotionHailo(hef)
                        self.status["face"] = "ready (Hailo AI HAT)"
                    except Exception as e:          # any Hailo problem -> silently use the CPU model
                        self.status["face"] = f"hailo failed ({e}); using CPU"
                if self.face is None:
                    from .face_onnx import FaceEmotionONNX
                    self.face = FaceEmotionONNX(fp)
                    self.status["face"] = "ready (CPU)" if "hailo" not in self.status["face"] else self.status["face"]
            except Exception as e:
                self.status["face"] = f"error: {e}"
        elif not fp.exists():
            self.status["face"] = f"missing {fp.relative_to(self.root)}"

        # ---- voice (heavy: load in background, run in background)
        self.ser = None
        self._voice_q = queue.Queue(maxsize=2)
        if self.cfg["modalities"]["voice"].get("enabled", True):
            from .ser_adapter import SERAdapter
            a = SERAdapter(self.root, cfg=self.cfg.get("voice", {}))
            if a.available():
                self.ser = a
                self.status["voice"] = "loading"
                threading.Thread(target=self._voice_worker, daemon=True, name="ser-worker").start()
            else:
                self.status["voice"] = f"unavailable: {a.error}"

        # ---- behaviour (optional)
        self.beh = None
        if self.cfg["modalities"]["behavior"].get("enabled", False):
            from .behavior_adapter import BehaviorAdapter
            person = None
            yp = self.root / "models" / "behavior" / "yolo11n.onnx"
            if self.cfg.get("behavior", {}).get("use_person_detector", True) and yp.exists():
                try:
                    from .person_yolo import PersonDetectorONNX
                    person = PersonDetectorONNX(yp)
                except Exception as e:
                    self.status["behavior"] = f"person detector failed ({e}); using face box"
            b = BehaviorAdapter(self.root, self.cfg.get("behavior", {}), person_fn=person)
            if b.available():
                self.beh = b
                self.status["behavior"] = "ready"
            else:
                self.status["behavior"] = f"unavailable: {b.error}"
        self._say(f"started | face: {self.status['face']} | voice: {self.status['voice']} | behaviour: {self.status['behavior']}")
        self._beat = time.time()
        self._n = {"face": 0, "voice": 0, "behavior": 0}
        self._last_state = None

    # ---------------------------------------------------------------- face
    def push_face_frame(self, frame_bgr, box, now=None):
        if not (self.enabled and self.parent_ok) or self.face is None:
            return
        now = now or time.time()
        fc = self.cfg.get("face", {})
        if now - self._last_face < float(fc.get("infer_every_s", 0.5)):
            return
        x, y, w, h = [int(v) for v in box]
        if min(w, h) < int(fc.get("min_face_px", 64)):
            self.stats["face_skipped_small"] += 1
            return                                          # too small -> unreliable, stay silent
        crop = frame_bgr[max(0, y):y + h, max(0, x):x + w]
        if crop.size == 0:
            return
        import cv2
        # sharpness measured on a fixed 64x64 version so it does not depend on how big the face is in the frame
        g64 = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (64, 64), interpolation=cv2.INTER_AREA)
        if cv2.Laplacian(g64, cv2.CV_64F).var() < float(fc.get("blur_var_min", 40.0)):
            self.stats["face_skipped_blur"] += 1
            return                                          # motion-blurred / out of focus
        self.stats["face_used"] += 1
        self._last_face = now
        try:
            p = self.face.probs(crop)
        except Exception as e:
            self.status["face"] = f"error: {e}"
            return
        self._observe(Observation("face", now, p, np.ones(L.N, bool)))

    # --------------------------------------------------------------- voice
    def push_voice_wav(self, path, lang=None, t=None):
        if not (self.enabled and self.parent_ok) or self.ser is None:
            return
        allowed = [s.lower() for s in self.cfg.get("voice", {}).get("languages", ["en"])]
        if lang and lang.split("-")[0].lower() not in allowed:
            return                                          # SER was trained on English child speech only
        try:
            from .ser_adapter import read_wav_16k_mono
            x = read_wav_16k_mono(path)                     # read NOW: the app deletes the temp file right after
        except Exception as e:
            self.status["voice"] = f"error reading wav: {e}"
            return
        item = (time.time() if t is None else t, x)
        try:
            self._voice_q.put_nowait(item)
        except queue.Full:
            try:
                self._voice_q.get_nowait()
            except queue.Empty:
                pass
            self._voice_q.put_nowait(item)

    def _voice_worker(self):
        try:
            self.ser.load()
            self.status["voice"] = "ready"
            self._say("voice model (SER) loaded and ready")
        except Exception as e:
            self.status["voice"] = f"error loading SER: {e}"
            self._say(f"voice model FAILED to load: {e}")
            return
        while True:
            t, x = self._voice_q.get()
            try:
                with self._wlock:                       # never run SER and MoViNet at the same time on 4 cores
                    r = self.ser.predict(x)
                if r is None:
                    key = f"voice_rejected_{self.ser.last_reject or 'too_short'}"
                    self.stats[key] = self.stats.get(key, 0) + 1
                    self._say(f"voice clip ignored ({self.ser.last_reject}); not analysed")
                    continue
                self.stats["voice_used"] += 1
                p, cov, info = r
                self._observe(Observation("voice", t, p, cov, meta=info))
            except Exception as e:
                self.status["voice"] = f"error: {e}"

    # ------------------------------------------------------------ behaviour
    def push_behavior_frame(self, frame_bgr, now=None, box=None):
        if not (self.enabled and self.parent_ok) or self.beh is None:
            return
        now = now or time.time()
        self.beh.push_frame(frame_bgr, now, box)                 # cheap: crop + resize, ~15 fps cap
        if self._wlock.acquire(blocking=False):                  # one inference at a time, never block the camera loop
            def run():
                try:
                    r = self.beh.maybe_infer(now)
                    if r:
                        boost, alert, lab, probs = r
                        self._observe(Observation("behavior", now, np.zeros(L.N, np.float32), np.zeros(L.N, bool),
                                                  distress_boost=boost, alert=alert,
                                                  meta={"behavior_label": lab, "probs": probs}))
                        self.status["behavior"] = "ready"
                except Exception as e:
                    self.status["behavior"] = f"error: {e}"
                finally:
                    self._wlock.release()
            threading.Thread(target=run, daemon=True).start()

    # --------------------------------------------------------------- engine
    def _observe(self, obs: Observation):
        self.engine.update(obs)
        self._n[obs.modality] = self._n.get(obs.modality, 0) + 1
        if self._n[obs.modality] == 1:
            self._say(f"first {obs.modality} reading received")
        self._log({"type": "obs", "mod": obs.modality, "t": round(obs.t, 3), "gated": obs.gated,
                   "probs": {L.CANON[i]: round(float(obs.probs[i]), 3) for i in range(L.N) if obs.covered[i]},
                   "boost": round(obs.distress_boost, 3), "alert": round(obs.alert, 3), **{k: v for k, v in obs.meta.items() if k != "probs"}})

    def tick(self, now=None):
        now = now or time.time()
        st, new_emotion, distress = self.engine.step(now)
        if now - self._beat >= 30.0:                            # proof of life, every 30 s
            self._beat = now
            self._say(f"heartbeat | readings face={self._n['face']} voice={self._n['voice']} behaviour={self._n['behavior']}"
                      f" | face frames skipped small={self.stats['face_skipped_small']} blur={self.stats['face_skipped_blur']}"
                      f" | voice clips used={self.stats['voice_used']} ignored(not speech)={self.stats['voice_rejected_not_speech']}"
                      f" | fused now: {st.emotion or st.reason} {st.confidence:.2f}")
        if new_emotion:
            self._say(f"emotion -> {new_emotion} (certainty {st.confidence:.2f}, evidence {st.evidence}) | {st.note}")
        if now - self._last_log >= 1.0 and (st.votes or st.reason != "no_signal"):
            self._last_log = now
            self._log({"type": "fused", **st.to_json()})
        return st, new_emotion, distress

    def reset(self):
        self.engine.reset()

    def _log(self, d):
        if not self._log_path:
            return
        try:
            with open(self._log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        except Exception:
            pass
