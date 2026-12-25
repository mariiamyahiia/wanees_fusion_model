"""
Load Jana's trained stimming model (MoViNet-A2, 5 classes) and run it on a short video clip.

Needs:  pip install torch opencv-python git+https://github.com/Atze00/MoViNet-pytorch.git
        best.pt  (the trained weights, from results/light/movinet_a2__standard/fold<k>/best.pt)

Example:
  from stimming_model import load_model, predict_clip
  model = load_model("best.pt")
  print(predict_clip(model, "clip.mp4"))
  # {'class': 'arm_flapping', 'stimming_score': 0.91, 'probs': {...}}

Input the model expects (same as in training):
  - about 2.5 s of video at 15 fps, cropped around the child (square), RGB
  - 13 frames, every 3rd frame, resized to 224 x 224, values 0-1 (no other normalisation)
Output: probabilities for the 5 classes below; stimming_score = 1 - P(calm), for the 2-class (calm vs stimming) use.
"""
import cv2
import numpy as np
import torch
import torch.nn as nn

CLASSES = ["arm_flapping", "hand_action", "head_banging", "spinning", "no_behavior"]   # no_behavior = calm
FRAMES, STRIDE, SIZE = 13, 3, 224


def load_model(weights="best.pt", device="cpu"):
    from movinets import MoViNet
    from movinets.config import _C
    m = MoViNet(_C.MODEL.MoViNetA2, causal=False, pretrained=False)
    m.classifier[3] = nn.Conv3d(2048, len(CLASSES), (1, 1, 1))      # same new last layer as in training
    m.load_state_dict(torch.load(weights, map_location=device))
    return m.to(device).eval()


def frames_to_tensor(frames_rgb):
    """frames_rgb: list/array of RGB frames (H, W, 3, uint8) at ~15 fps, already cropped around the child."""
    v = np.asarray(frames_rgb)
    T = len(v)
    stride = min(STRIDE, (T - 1) / max(1, FRAMES - 1))
    start = max(0.0, (T - 1 - stride * (FRAMES - 1)) / 2)
    idx = np.clip(np.round(start + stride * np.arange(FRAMES)).astype(int), 0, T - 1)
    v = np.stack([cv2.resize(f, (SIZE, SIZE), interpolation=cv2.INTER_AREA) for f in v[idx]])
    x = v.astype(np.float32) / 255.0
    return torch.from_numpy(x.transpose(3, 0, 1, 2)).unsqueeze(0)        # 1, C, T, H, W


@torch.no_grad()
def predict_frames(model, frames_rgb, tta=False):
    x = frames_to_tensor(frames_rgb).to(next(model.parameters()).device)
    views = [x, x.flip(-1)] if tta else [x]                               # tta: original + mirrored
    p = torch.stack([torch.softmax(model(v), 1)[0] for v in views]).mean(0).cpu().numpy()
    return {"class": CLASSES[int(p.argmax())], "stimming_score": float(1 - p[CLASSES.index("no_behavior")]),
            "probs": {c: round(float(q), 4) for c, q in zip(CLASSES, p)}}


def predict_clip(model, path, tta=False):
    cap, frames = cv2.VideoCapture(path), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return predict_frames(model, frames, tta)
