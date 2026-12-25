"""Face emotion model = the 'results_soup' EfficientNet-B0 (ONNX, 160 px, 6 classes).

Preprocessing is copied from child_fer_model_info.json:
  grayscale -> 3 channels, ImageNet mean/std, 160x160.
The training images were 48x48 FER2013 faces upscaled, so (as the info file advises) a camera crop is
first reduced to 48x48 and brought back to 160 with bicubic interpolation.  I checked on the bundled
Hailo calibration set that bicubic/Lanczos reproduces those images ~10x better than nearest/linear.
"""
import json
from pathlib import Path

import numpy as np

from . import labels as L


class FaceEmotionONNX:
    def __init__(self, model_path, info_path=None, providers=None, match_training_look=True):
        import onnxruntime as ort
        model_path = Path(model_path)
        info_path = Path(info_path) if info_path else model_path.with_name("child_fer_model_info.json")
        self.info = json.load(open(info_path, encoding="utf-8")) if info_path.exists() else {}
        self.size = int(self.info.get("img_size", 160))
        self.mean = np.array(self.info.get("mean", [0.485, 0.456, 0.406]), np.float32).reshape(1, 1, 3)
        self.std = np.array(self.info.get("std", [0.229, 0.224, 0.225]), np.float32).reshape(1, 1, 3)
        self.src_order = [x.lower() for x in self.info.get("labels", L.FACE_ORDER)]
        self.match_training_look = match_training_look
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2          # leave cores for the UI / STT / SER
        self.sess = ort.InferenceSession(str(model_path), so, providers=providers or ["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        # permutation: model output order -> canonical order
        self._perm = [self.src_order.index(self._to_src(c)) for c in L.CANON]

    @staticmethod
    def _to_src(canon_label):
        return {"anger": "angry", "sadness": "sad"}.get(canon_label, canon_label)

    def preprocess(self, face_bgr: np.ndarray) -> np.ndarray:
        import cv2
        g = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY) if face_bgr.ndim == 3 else face_bgr
        if self.match_training_look:
            g = cv2.resize(g, (48, 48), interpolation=cv2.INTER_AREA)
        g = cv2.resize(g, (self.size, self.size), interpolation=cv2.INTER_CUBIC)
        x = np.repeat(g[..., None], 3, axis=2).astype(np.float32) / 255.0
        x = (x - self.mean) / self.std
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])

    def probs(self, face_bgr: np.ndarray) -> np.ndarray:
        """-> softmax probabilities in CANONICAL order (anger, fear, happy, neutral, sadness, surprise)."""
        logits = self.sess.run(None, {self.inp: self.preprocess(face_bgr)})[0][0].astype(np.float64)
        e = np.exp(logits - logits.max())
        p = (e / e.sum()).astype(np.float32)
        return p[self._perm]
