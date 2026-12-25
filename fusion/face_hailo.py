"""OPTIONAL: run the face model on the Raspberry Pi AI HAT+ (Hailo) instead of the CPU.

    ***  UNTESTED here (no Hailo device in my sandbox).  Keep face.backend = "onnx" until
         tools/test_face_backends.py shows the HEF agrees with the ONNX model on your Pi.  ***

Assumptions (verify with the parity test):
  * model is  models/face/child_fer_model.hef  compiled from the SAME ONNX (your hailo_step2_compile.py),
    with mean/std normalisation baked in at compile time -> it takes RAW 0-255 pixels, NHWC 160x160x3
    (that is what hailo_calib_set_uint8.npy implies);  output = 6 logits in the same order as the ONNX.
  * HailoRT python package present (apt: hailo-all  /  `hailo_platform`).
For this size of model at 2 inferences/second the CPU is perfectly adequate; the HAT is a bonus that frees CPU
for the SER + behaviour models, which cannot run on the Hailo (see README).
"""
import contextlib
import json
from pathlib import Path

import numpy as np

from . import labels as L
from .face_onnx import FaceEmotionONNX


class FaceEmotionHailo:
    def __init__(self, hef_path, info_path=None):
        from hailo_platform import (HEF, ConfigureParams, FormatType, HailoStreamInterface, InferVStreams,
                                    InputVStreamParams, OutputVStreamParams, VDevice)
        hef_path = Path(hef_path)
        info_path = Path(info_path) if info_path else hef_path.with_name("child_fer_model_info.json")
        info = json.load(open(info_path, encoding="utf-8")) if info_path.exists() else {}
        self.size = int(info.get("img_size", 160))
        src = [x.lower() for x in info.get("labels", L.FACE_ORDER)]
        self._perm = [src.index(FaceEmotionONNX._to_src(c)) for c in L.CANON]
        self._stack = contextlib.ExitStack()
        hef = HEF(str(hef_path))
        dev = self._stack.enter_context(VDevice())
        cp = ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe)
        self.ng = dev.configure(hef, cp)[0]
        ip = InputVStreamParams.make_from_network_group(self.ng, quantized=False, format_type=FormatType.FLOAT32)
        op = OutputVStreamParams.make_from_network_group(self.ng, quantized=False, format_type=FormatType.FLOAT32)
        self.in_name = hef.get_input_vstream_infos()[0].name
        self._pipe = self._stack.enter_context(InferVStreams(self.ng, ip, op))
        self._stack.enter_context(self.ng.activate(self.ng.create_params()))

    def preprocess(self, face_bgr):
        import cv2
        g = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY) if face_bgr.ndim == 3 else face_bgr
        g = cv2.resize(g, (48, 48), interpolation=cv2.INTER_AREA)
        g = cv2.resize(g, (self.size, self.size), interpolation=cv2.INTER_CUBIC)
        return np.repeat(g[..., None], 3, axis=2).astype(np.float32)[None]          # NHWC, raw 0-255

    def probs(self, face_bgr):
        out = self._pipe.infer({self.in_name: self.preprocess(face_bgr)})
        z = np.asarray(list(out.values())[0], np.float64).reshape(-1)
        e = np.exp(z - z.max())
        return (e / e.sum()).astype(np.float32)[self._perm]

    def close(self):
        self._stack.close()
