#!/usr/bin/env python3
"""Sanity-check the face model on a photo (or webcam frame).   Run from the app folder:
    python tools/test_face.py photo.jpg          python tools/test_face.py --cam
"""
import sys
from pathlib import Path
import cv2
ROOT = Path(__file__).resolve().parent.parent if (Path(__file__).resolve().parent.parent / "fusion").exists() else Path.cwd()
sys.path.insert(0, str(ROOT))
from fusion.face_onnx import FaceEmotionONNX
from fusion import labels as L
from vision.face_detector import FaceDetector

m = FaceEmotionONNX(ROOT / "models" / "face" / "child_fer_model.onnx")
det = FaceDetector()
img = None
if "--cam" in sys.argv:
    cap = cv2.VideoCapture(0); ok, img = cap.read(); cap.release()
else:
    img = cv2.imread(sys.argv[1])
assert img is not None, "could not read image"
face = det.get_largest_face(img)
if face is None:
    sys.exit("no face found")
x, y, w, h = [int(v) for v in face]
p = m.probs(img[y:y + h, x:x + w])
for i in sorted(range(L.N), key=lambda i: -p[i]):
    print(f"{L.CANON[i]:9s} {p[i]:.3f} {'#' * int(30 * p[i])}")
