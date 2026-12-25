#!/usr/bin/env python3
"""Applies the 5 small edits to your ARIA app.  Safe: makes .bak copies, checks every anchor, idempotent.

    python tools/apply_patches.py "/path/to/Autistic-Kid-Companion-App-main"           # apply
    python tools/apply_patches.py "/path/to/Autistic-Kid-Companion-App-main" --check   # dry run
"""
import shutil
import sys
from pathlib import Path

MARK = "# [WANEES-FUSION]"

FACE_SIGNALS = ('''    monitor_error    = Signal(str)

    def __init__(self, child_id, parent=None):
        super().__init__(parent)
        self.child_id = child_id
        self._running = False
        self._thread = None
        self._cap = None

        sensitivity''',
'''    monitor_error    = Signal(str)
    emotion_detected  = Signal(str, float)   ''' + MARK + ''' fused emotion (face + voice + behaviour)
    distress_detected = Signal(str)          ''' + MARK + ''' sustained fused distress

    def __init__(self, child_id, parent=None):
        super().__init__(parent)
        self.child_id = child_id
        self._running = False
        self._thread = None
        self._cap = None
        self._last_tick = 0.0                 ''' + MARK + '''
        # respect the existing opt-in: fusion only runs when ambient emotion is switched on in app_config.json
        self._fusion_on = bool(self._load_cfg().get("ambient_emotion_enabled", False))   ''' + MARK + '''
        self._pref_ts, self._pref_ok = 0.0, False        ''' + MARK + ''' parent's per-child 'emotion_observation' switch (cached)

        sensitivity''')

FACE_LOOP = ('''                self._process(face, frame_w, now)
''',
'''                self._process(face, frame_w, now)
                self._fuse(frame, face, now)          ''' + MARK + '''
''')

FACE_METHOD = ('''    # ── per-frame processing ─────────────────────────────────────────
''',
'''    # ── multimodal fusion hook ''' + MARK + ''' ──────────────────────────
    def _parent_allows(self, now):
        \"\"\"The parent's per-child 'Emotion observation' switch (Robot settings; default OFF). Re-read every 10 s.\"\"\"
        if now - self._pref_ts > 10.0:
            self._pref_ts = now
            try:
                _p = db.get_robot_prefs(self.child_id)
                # all three must hold: the parent consented (consent screen), the camera is on, 'Emotion observation' is on
                self._pref_ok = bool(_p.get("guardian_consent") and _p.get("camera_enabled", False)
                                     and _p.get("emotion_observation", False))
            except Exception:
                self._pref_ok = False
            if not self._pref_ok:                  # switched off -> tell an EXISTING hub so voice/behaviour stop too
                try:
                    from fusion.hub import FusionHub
                    _h = FusionHub.peek()          # never create the hub (it would load the models) while observation is off
                    if _h is not None:
                        _h.parent_ok = False
                        _h.reset()
                except Exception:
                    pass
        return self._pref_ok

    def _fuse(self, frame, face, now):
        if not self._fusion_on or not self._parent_allows(now):
            return
        try:
            from fusion.hub import FusionHub
            hub = FusionHub.instance()
            hub.parent_ok = True
            if face is not None:
                hub.push_face_frame(frame, face, now)
            hub.push_behavior_frame(frame, now, face)
            if now - self._last_tick < 0.5:
                return
            self._last_tick = now
            st, new_emotion, distress = hub.tick(now)
            if new_emotion:
                self.emotion_detected.emit(new_emotion, float(st.confidence))
                try:
                    db.log_emotion(self.child_id, new_emotion, float(st.confidence),
                                   source="fusion", action=st.note[:300])
                except Exception:
                    pass
            if distress:
                dist = {k: v for k, v in st.probs.items() if k in ("anger", "fear", "sadness")}
                label = max(dist, key=dist.get) if dist else "sadness"
                _log(f"fusion: sustained distress ({label}) :: {st.note}")
                self.distress_detected.emit(label)
        except Exception as e:                         # never let fusion break the camera loop
            if not getattr(self, "_fuse_err", False):
                self._fuse_err = True
                _log(f"fusion hook error (suppressed after first): {e}")

    # ── per-frame processing ─────────────────────────────────────────
''')

MAIN_CONNECT = ('''                self._face_input.gesture_detected.connect(self._on_gesture)
''',
'''                self._face_input.gesture_detected.connect(self._on_gesture)
                self._face_input.emotion_detected.connect(self._on_ambient_emotion)    ''' + MARK + '''
                self._face_input.distress_detected.connect(self._on_camera_distress)   ''' + MARK + '''
''')

STT_HOOK = ("""                wf.writeframes(normalized)
""",
"""                wf.writeframes(normalized)

            try:                                                      """ + MARK + """ voice -> fusion (async, non-blocking)
                from fusion.hub import FusionHub
                _hub = FusionHub.peek()          # never creates the hub: it only exists while the parent allows observation
                if _hub is not None:
                    _hub.push_voice_wav(tmp.name, lang=self._lang)
            except Exception:
                pass
""")

LEGACY_FACE = [('''                self._pref_ok = bool(db.get_robot_prefs(self.child_id).get("emotion_observation", False))
''', '''                _p = db.get_robot_prefs(self.child_id)
                # all three must hold: the parent consented (consent screen), the camera is on, 'Emotion observation' is on
                self._pref_ok = bool(_p.get("guardian_consent") and _p.get("camera_enabled", False)
                                     and _p.get("emotion_observation", False))
'''),
('''            if not self._pref_ok:                  # switched off -> tell the hub so voice/behaviour stop too
                try:
                    from fusion.hub import FusionHub
                    FusionHub.instance().parent_ok = False
                    FusionHub.instance().reset()
                except Exception:
                    pass''', '''            if not self._pref_ok:                  # switched off -> tell an EXISTING hub so voice/behaviour stop too
                try:
                    from fusion.hub import FusionHub
                    _h = FusionHub.peek()          # never create the hub (it would load the models) while observation is off
                    if _h is not None:
                        _h.parent_ok = False
                        _h.reset()
                except Exception:
                    pass''')]

LEGACY_STT = ("""
            try:                                                      """ + MARK + """ voice -> fusion (async, non-blocking)
                from fusion.hub import FusionHub
                FusionHub.instance().push_voice_wav(tmp.name, lang=self._lang)
            except Exception:
                pass
""", None)

DB_FIX = ('''def log_emotion(child_id, emotion, confidence, source="camera", action="none"):
''',
'''def log_emotion(child_id, emotion, confidence, source="camera", action="none", action_taken=None):
    if action_taken is not None:          ''' + MARK + ''' mood_journal / biometric_screen call it with action_taken=
        action = action_taken
''')

PRED_LOAD = ('''    def _load_model(self):
        self._tflite = None
        try:
            if LABELS_PATH.exists():''',
'''    def _load_model(self):
        self._tflite = None
        self._onnx = None
        try:                                                    ''' + MARK + ''' new face model (results_soup, ONNX) comes first
            onnx_path = Path(__file__).parent.parent / "models" / "face" / "child_fer_model.onnx"
            if onnx_path.exists():
                from fusion.face_onnx import FaceEmotionONNX
                self._onnx = FaceEmotionONNX(onnx_path)
                print(f"[Wanees] Emotion model loaded (ONNX, results_soup): {onnx_path.name}")
                return
        except Exception as e:
            print(f"[Wanees] ONNX face model failed ({e}); falling back to the old model")
            self._onnx = None
        try:
            if LABELS_PATH.exists():''')

PRED_LOADED = ('''        return self._model is not None or getattr(self, "_tflite", None) is not None
''',
'''        return (self._model is not None or getattr(self, "_tflite", None) is not None
                or getattr(self, "_onnx", None) is not None)            ''' + MARK + '''
''')

PRED_BACKEND = ('''        if getattr(self, "_tflite", None) is not None:
            return "tflite"
''',
'''        if getattr(self, "_onnx", None) is not None:              ''' + MARK + '''
            return "onnx"
        if getattr(self, "_tflite", None) is not None:
            return "tflite"
''')

PRED_PREDICT = ('''        if getattr(self, "_tflite", None) is not None:
            try:
                preds = self._predict_tflite(face_crop)''',
'''        if getattr(self, "_onnx", None) is not None:              ''' + MARK + '''
            try:
                from fusion import labels as _L
                p = self._onnx.probs(face_crop)
                k = int(np.argmax(p))
                return _L.CANON[k], float(p[k]), {_L.CANON[i]: float(p[i]) for i in range(_L.N)}
            except Exception as e:
                print(f"[Predictor error] {e}")
                return UNAVAILABLE, 0.0, {}

        if getattr(self, "_tflite", None) is not None:
            try:
                preds = self._predict_tflite(face_crop)''')


SETTINGS_TEXT = ('''     "Lets Wanees guess a mood from the face to offer optional comfort. "
     "A face is not a reliable sign of feelings — the child's own cards always come first."),''',
'''     "Lets Wanees guess a mood from the face and voice (and body movements, if that model is installed) to offer "
     "optional comfort. This is done on the robot; nothing is recorded or sent. "
     "A face or a voice is not a reliable sign of feelings — the child's own cards always come first."),''')

PATCHES = {
    "core/face_input.py": [FACE_SIGNALS, FACE_LOOP, FACE_METHOD],
    "main.py": [MAIN_CONNECT],
    "speech/stt_engine.py": [STT_HOOK],
    "database/db_manager.py": [DB_FIX],
    "ui/robot_settings.py": [SETTINGS_TEXT],
    "vision/emotion_predictor.py": [PRED_LOAD, PRED_LOADED, PRED_BACKEND, PRED_PREDICT],
}


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    root, check = Path(sys.argv[1]), "--check" in sys.argv
    bad = 0
    for rel, edits in PATCHES.items():
        p = root / rel
        if not p.exists():
            print(f"MISSING  {rel}"); bad += 1; continue
        s = p.read_text(encoding="utf-8")
        new = s
        if rel == "speech/stt_engine.py" and LEGACY_STT[0] in new:      # earlier version of this patch created the hub from the STT thread
            new = new.replace(LEGACY_STT[0], STT_HOOK[1].split(STT_HOOK[0])[1] if False else
                              STT_HOOK[1][len(STT_HOOK[0]):])
        if rel == "core/face_input.py":
            for lo, ln in LEGACY_FACE:
                if lo in new:
                    new = new.replace(lo, ln)
        for old, rep in edits:
            if MARK in rep and rep.split(MARK)[0].strip().splitlines()[-1] in new and MARK in new and rep in new:
                continue
            if rep in new:
                continue                                           # already applied
            if new.count(old) != 1:
                print(f"ANCHOR NOT FOUND (or not unique) in {rel}:\n---\n{old[:120]}...\n---"); bad += 1; break
            new = new.replace(old, rep)
        else:
            if new == s:
                print(f"already patched  {rel}")
            elif check:
                print(f"would patch      {rel}")
            else:
                shutil.copy2(p, str(p) + ".bak")
                p.write_text(new, encoding="utf-8")
                print(f"patched          {rel}   (backup: {rel}.bak)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
