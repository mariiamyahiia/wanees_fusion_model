"""Person detector for the behaviour crop = YOLO11n (the same family Jana used to crop the training clips).

Export once on any machine that has ultralytics:
    pip install ultralytics && yolo export model=yolo11n.pt format=onnx imgsz=320 opset=12
and copy the resulting yolo11n.onnx to  <app>/models/behavior/yolo11n.onnx
Output format handled: ultralytics ONNX  (1, 4+80, N)  [cx, cy, w, h, 80 class scores]; class 0 = person.
(The pure-numpy decode is unit-tested; the ONNX model itself is NOT tested here - run tools/test_behavior.py --raw-dir.)
"""
import numpy as np


def decode(out: np.ndarray, ratio: float, pad: tuple, conf: float, iou: float, frame_hw: tuple):
    """YOLO raw output -> list of (x, y, w, h, score) in ORIGINAL frame pixels, persons only, after NMS."""
    import cv2
    o = np.asarray(out)
    if o.ndim == 3:
        o = o[0]
    if o.shape[0] == 84 or (o.shape[1] != 84 and o.shape[0] < o.shape[1]):   # (84, N) -> (N, 84)
        o = o.T
    scores = o[:, 4]                     # class 0 = person
    keep = scores >= conf
    if not keep.any():
        return []
    b, s = o[keep, :4], scores[keep]
    H, W = frame_hw
    x = (b[:, 0] - b[:, 2] / 2 - pad[0]) / ratio
    y = (b[:, 1] - b[:, 3] / 2 - pad[1]) / ratio
    w, h = b[:, 2] / ratio, b[:, 3] / ratio
    x0, y0 = np.clip(x, 0, W), np.clip(y, 0, H)
    x1, y1 = np.clip(x + w, 0, W), np.clip(y + h, 0, H)
    boxes = [[float(a), float(c), float(e - a), float(f - c)] for a, c, e, f in zip(x0, y0, x1, y1)]
    idx = cv2.dnn.NMSBoxes(boxes, s.astype(float).tolist(), conf, iou)
    idx = np.array(idx).reshape(-1)
    return [(*boxes[i], float(s[i])) for i in idx]


def pick_person(dets, frame_hw, edge_tol=0.01):
    """Jana's rule: the most central, fully visible person."""
    if not dets:
        return None
    H, W = frame_hw
    def clipped(d):
        x, y, w, h, _ = d
        return x <= edge_tol * W or y <= edge_tol * H or x + w >= (1 - edge_tol) * W or y + h >= (1 - edge_tol) * H
    def dist(d):
        x, y, w, h, _ = d
        return np.hypot((x + w / 2) / W - 0.5, (y + h / 2) / H - 0.5)
    full = [d for d in dets if not clipped(d)] or dets
    d = min(full, key=dist)
    return tuple(d[:4])


class PersonDetectorONNX:
    def __init__(self, path, imgsz=320, conf=0.35, iou=0.5):
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = 2
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.imgsz, self.conf, self.iou = int(imgsz), conf, iou

    def __call__(self, frame_bgr):
        """-> (x, y, w, h) of the most central fully visible person, or None."""
        import cv2
        H, W = frame_bgr.shape[:2]
        r = min(self.imgsz / H, self.imgsz / W)
        nh, nw = int(round(H * r)), int(round(W * r))
        img = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top, left = (self.imgsz - nh) // 2, (self.imgsz - nw) // 2
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, np.uint8)
        canvas[top:top + nh, left:left + nw] = img
        blob = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
        out = self.sess.run(None, {self.inp: blob})[0]
        return pick_person(decode(out, r, (left, top), self.conf, self.iou, (H, W)), (H, W))
