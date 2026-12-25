"""Frozen mHuBERT-147 loading (offline, pinned revision)."""
from __future__ import annotations

import os

import numpy as np


def load_backbone(cfg_backbone: dict, device: str = "cpu"):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from transformers import AutoFeatureExtractor, HubertModel
    name, rev = cfg_backbone["name"], cfg_backbone.get("revision")
    fe = AutoFeatureExtractor.from_pretrained(name, revision=rev)
    model = HubertModel.from_pretrained(name, revision=rev).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return fe, model


def n_frames(num_samples: int) -> int:
    """HuBERT conv stack output length (kernels 10,3,3,3,3,2,2 / strides 5,2,2,2,2,2,2)."""
    L = num_samples
    for k, s in zip([10, 3, 3, 3, 3, 2, 2], [5, 2, 2, 2, 2, 2, 2]):
        L = (L - k) // s + 1
    return L


def extract_hidden_states(fe, model, wav: np.ndarray, device: str = "cpu"):
    """One unpadded utterance -> (13, T, 768) float32 tensor of all hidden states."""
    import torch
    inp = fe(wav, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        out = model(inp["input_values"].to(device), output_hidden_states=True)
    return torch.stack(out.hidden_states, dim=0)[:, 0], out
