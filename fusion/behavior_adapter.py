"""Behaviour model = Jana's MoViNet-A2 stimming classifier (PyTorch).  5 classes:
        arm_flapping, hand_action, head_banging, spinning, no_behavior (= calm)

Input it was trained on (stimming_model.py, unchanged): ~2.4 s of video, 13 frames (every 3rd of 15 fps), square crop
around the child, RGB, 224x224, values 0-1.  We therefore sample frames by TIME (not by count) so the clip always spans
~2.4 s whatever the camera's real frame rate is.

This is NOT an emotion model.  It gives the fusion engine
    distress_boost = sum_c p(c) * distress_weight[c]            (soft: stimming is often excitement)
    alert          = sum over `always_alert` classes (head_banging) of p(c) * weight   (never suppressed)
Files:  models/behavior/best.pt   config/behavior_labels.json   fusion/stimming_model.py   third_party/movinets/
"""
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

FRAMES, SPAN_S = 13, 2.4          # 12 gaps * 3 frames / 15 fps


class BehaviorAdapter:
    def __init__(self, app_root, cfg=None, predictor=None, person_fn=None):
        self.root = Path(app_root)
        self.cfg = cfg or {}
        self.weights = self.root / "models" / "behavior" / "best.pt"
        self.meta_path = self.root / "config" / "behavior_labels.json"
        self.meta, self.error = {}, None
        self._model = None
        self._sm = None
        self._predictor = predictor                      # injectable for tests: frames_rgb -> probs dict
        self._person_fn = person_fn                      # optional: frame_bgr -> (x, y, w, h) | None   (YOLO11n)
        self._last_face, self.last_box, self.box_source = None, None, None
        self._frames = deque()
        self._last_push = 0.0
        self._last_infer = 0.0

    # ------------------------------------------------------------------ setup
    def available(self) -> bool:
        if not self.meta_path.exists():
            self.error = "config/behavior_labels.json missing (copy config_examples/behavior_labels.json)"
            return False
        self.meta = json.load(open(self.meta_path, encoding="utf-8"))
        if self._predictor is not None:
            return True
        if not self.weights.exists() or self.weights.stat().st_size < 1_000_000:
            self.error = "models/behavior/best.pt missing"
            return False
        if not (self.root / "fusion" / "stimming_model.py").exists():
            self.error = "fusion/stimming_model.py missing"
            return False
        try:
            import torch  # noqa: F401
        except Exception:
            self.error = "torch not installed"
            return False
        return True

    def _load(self):
        if self._model is None:
            sys.path.insert(0, str(self.root / "third_party"))        # vendored MoViNet-pytorch (MIT)
            import torch
            torch.set_num_threads(int(self.cfg.get("torch_threads", 2)))   # leave cores for UI + SER + camera
            from fusion import stimming_model as sm
            self._sm = sm
            assert list(sm.CLASSES) == list(self.meta["labels"]), "behavior_labels.json order != CLASSES in stimming_model.py"
            self._model = sm.load_model(str(self.weights), "cpu")
        return self._model

    # ------------------------------------------------------------------ frames
    # Training crops (Jana): YOLO11n person box, ONE fixed square for the whole clip, saved 256x256, model resizes to 224.
    # We therefore store frames (downscaled to <=640 px) with the face box seen on each, and when a window is analysed we
    # compute ONE box for the whole window and crop all 13 frames with it - the box never jitters inside a window.
    def push_frame(self, frame_bgr, t=None, face_box=None):
        import cv2
        t = time.time() if t is None else t
        if t - self._last_push < float(self.cfg.get("min_frame_gap_s", 0.066)):      # cap at ~15 fps
            return
        self._last_push = t
        H, W = frame_bgr.shape[:2]
        k = min(1.0, 640.0 / max(H, W))
        small = cv2.resize(frame_bgr, (int(W * k), int(H * k)), interpolation=cv2.INTER_AREA) if k < 1 else frame_bgr.copy()
        fb = tuple(float(v) * k for v in face_box) if face_box is not None else None
        if fb is not None:
            self._last_face = (t, fb)
        self._frames.append((t, small, fb))
        while self._frames and t - self._frames[0][0] > SPAN_S + 1.5:
            self._frames.popleft()

    def _window_box(self, items):
        """-> (x0, y0, side) in the stored (downscaled) frame, fixed for the whole window."""
        c = self.cfg
        H, W = items[-1][1].shape[:2]
        side = cx = cy = None
        if self._person_fn is not None:                                   # same detector family as training
            picks = [items[i][1] for i in sorted({0, len(items) // 2, len(items) - 1})]
            boxes = [b for b in (self._person_fn(f) for f in picks) if b is not None]
            if boxes:
                x, y, w, h = np.median(np.array(boxes, float), axis=0)
                side = max(w, h) * float(c.get("person_margin", 1.1))
                cx, cy = x + w / 2, y + h / 2
                self.box_source = "person"
        if side is None:                                                  # fall back to the face box (proxy)
            fbs = [fb for _, _, fb in items if fb is not None]
            fb = np.median(np.array(fbs, float), axis=0) if fbs else None
            if fb is None and self._last_face and items[-1][0] - self._last_face[0] <= float(c.get("box_hold_s", 10.0)):
                fb = np.array(self._last_face[1])
            if fb is not None:
                x, y, w, h = fb
                side = float(c.get("body_scale", 5.5)) * w                # whole person, arms out (spinning / flapping)
                cx, cy = x + w / 2, y - float(c.get("top_margin", 0.8)) * w + side / 2
                self.box_source = "face"
        if side is None:
            side, cx, cy = float(min(H, W)), W / 2, H / 2
            self.box_source = "center"
        side = min(side, H, W)
        x0 = min(max(cx - side / 2, 0), W - side)
        y0 = min(max(cy - side / 2, 0), H - side)
        return int(round(x0)), int(round(y0)), int(side)

    def _select(self, now):
        """13 frames evenly spaced over the last 2.4 s, all cropped with the SAME box, 256x256 RGB."""
        import cv2
        fr = list(self._frames)
        if len(fr) < FRAMES or fr[-1][0] - fr[0][0] < float(self.cfg.get("min_span_s", 2.0)):
            return None
        ts = np.array([t for t, _, _ in fr])
        targets = ts[-1] - SPAN_S + np.arange(FRAMES) * (SPAN_S / (FRAMES - 1))
        items = [fr[int(np.argmin(np.abs(ts - tt)))] for tt in targets]
        x0, y0, s = self._window_box(items)
        self.last_box = (x0, y0, s)
        return [cv2.cvtColor(cv2.resize(f[y0:y0 + s, x0:x0 + s], (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                for _, f, _ in items]

    # --------------------------------------------------------------- inference
    def _predict(self, frames):
        if self._predictor is not None:
            return self._predictor(frames)
        model = self._load()                         # must run first: it also sets self._sm
        return self._sm.predict_frames(model, frames)["probs"]

    def maybe_infer(self, now=None):
        """-> (distress_boost, alert, label, probs) or None.  Call from a worker thread (it blocks ~1 s on a Pi)."""
        now = now or time.time()
        if now - self._last_infer < float(self.cfg.get("stride_s", 2.0)):
            return None
        frames = self._select(now)
        if frames is None:
            return None
        self._last_infer = now
        probs = self._predict(frames)
        dw = self.meta.get("distress_weight", {})
        alerts = set(self.meta.get("always_alert", []))
        boost = float(min(1.0, sum(p * float(dw.get(c, 0.0)) for c, p in probs.items())))
        alert = float(min(1.0, sum(p * float(dw.get(c, 0.0)) for c, p in probs.items() if c in alerts)))
        label = max(probs, key=probs.get)
        return boost, alert, label, probs
