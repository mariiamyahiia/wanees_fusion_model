"""Shared, read-only inference for the WANEES SER model (used by predict.py and app.py).

wav (any rate, any channels) -> 16 kHz mono (mean of channels, soxr VHQ resampling, same rule as training)
-> frozen utter-project/mHuBERT-147 (pinned revision, its own feature extractor with do_normalize)
-> hidden_states[2..10] (rounded to float16, exactly like the training feature cache)
-> ProposedHead from best_head.pt -> softmax over [Neutral, Happy, Sad, Angry, Fear].

Nothing here writes to disk. The model code and model_config.yaml are imported from ../code (read-only).
A checkpoint from experiments/anchor/... is also accepted (AnchorHead, layer 12).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "code"
DEFAULT_CHECKPOINT = HERE / "checkpoint" / "best_head.pt"
LABELS = ["Neutral", "Happy", "Sad", "Angry", "Fear"]
SR = 16000
MIN_SAMPLES = 400            # one mHuBERT frame needs 400 samples (25 ms)

sys.path.insert(0, str(CODE))
os.environ.setdefault("HF_HUB_OFFLINE", "1")   # use the cached, pinned backbone; never download silently


def load_audio(path: str | Path) -> np.ndarray:
    """Read a wav/flac/ogg file -> float32 mono at 16 kHz (no trimming, no cropping, no level change)."""
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)                                   # equal-weight channel mix, as in training
    if sr != SR:
        import soxr
        x = soxr.resample(x, sr, SR, quality="VHQ").astype(np.float32)
    if len(x) < MIN_SAMPLES:
        raise ValueError(f"{path}: clip too short ({len(x)} samples at 16 kHz, need >= {MIN_SAMPLES})")
    return x


class Predictor:
    def __init__(self, checkpoint: str | Path = DEFAULT_CHECKPOINT, device: str = "cpu"):
        import torch
        import yaml
        from src.models.backbone import load_backbone
        from src.models.heads import build_model

        self.torch, self.device = torch, device
        self.mcfg = yaml.safe_load(open(CODE / "configs" / "model_config.yaml", encoding="utf-8"))
        self.checkpoint = Path(checkpoint)
        sd = torch.load(self.checkpoint, map_location="cpu", weights_only=True)   # tensors only, no code
        self.kind = "proposed" if "wlp.logits" in sd else "anchor"
        self.layers = (list(self.mcfg["models"]["proposed"]["layers"]) if self.kind == "proposed"
                       else [self.mcfg["models"]["anchor"]["layer"]])
        self.head = build_model(self.kind, self.mcfg, dropout=0.1)
        self.head.load_state_dict(sd)                       # strict: a wrong checkpoint fails loudly
        self.head.to(device).eval()
        self.n_params = sum(p.numel() for p in self.head.parameters())
        self.fe, self.backbone = load_backbone(self.mcfg["backbone"], device)   # frozen, eval()

    def layer_weights(self) -> dict[int, float] | None:
        if self.kind != "proposed":
            return None
        return dict(zip(self.layers, self.head.wlp.weights().detach().cpu().numpy().round(4).tolist()))

    def predict_array(self, wav: np.ndarray) -> dict:
        from src.models.backbone import extract_hidden_states
        torch = self.torch
        with torch.no_grad():
            hs, _ = extract_hidden_states(self.fe, self.backbone, wav, self.device)   # (13, T, 768)
            x = hs[self.layers].half().unsqueeze(0)            # (1, L, T, 768), float16 like the cache
            mask = torch.ones(1, x.shape[2], dtype=torch.bool, device=self.device)
            probs = torch.softmax(self.head(x, mask).float(), -1)[0].cpu().numpy()
        k = int(probs.argmax())
        return {"label": LABELS[k], "probs": dict(zip(LABELS, probs.tolist())),
                "duration_sec": len(wav) / SR, "frames": int(x.shape[2])}

    def predict_file(self, path: str | Path) -> dict:
        return self.predict_array(load_audio(path))
