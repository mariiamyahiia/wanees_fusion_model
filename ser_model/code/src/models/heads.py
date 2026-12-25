"""Utterance-level heads over frozen mHuBERT-147 frame features.

All modules take x and a boolean frame mask (True = valid frame) and never let
padded frames influence the output.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

N_CLASSES = 5


def masked_mean(x, mask):            # x (B,T,D), mask (B,T)
    m = mask.unsqueeze(-1).to(x.dtype)
    return (x * m).sum(1) / m.sum(1).clamp_min(1.0)


def masked_max(x, mask):
    return x.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(1).values


class AnchorHead(nn.Module):
    """A0: single layer -> concat(masked mean, masked max) -> LayerNorm -> Dropout -> Linear."""

    def __init__(self, dim=768, pooling="mean_max", dropout=0.1, n_classes=N_CLASSES):
        super().__init__()
        self.pooling = pooling
        d = dim * (2 if pooling == "mean_max" else 1)
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Dropout(dropout), nn.Linear(d, n_classes))

    def forward(self, x, mask):       # x (B,1,T,D) or (B,T,D)
        if x.dim() == 4:
            x = x[:, 0]
        x = x.float()
        if self.pooling == "mean":
            z = masked_mean(x, mask)
        elif self.pooling == "max":
            z = masked_max(x, mask)
        else:
            z = torch.cat([masked_mean(x, mask), masked_max(x, mask)], -1)
        return self.net(z)


class WeightedLayerPool(nn.Module):
    """Learnable softmax-normalized weights over L layers (optionally LayerNorm per layer)."""

    def __init__(self, n_layers, dim=768, per_layer_norm=True):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(n_layers))   # uniform at init
        self.norm = nn.LayerNorm(dim, elementwise_affine=False) if per_layer_norm else nn.Identity()

    def weights(self):
        return F.softmax(self.logits, 0)

    def forward(self, x):             # (B,L,T,D) -> (B,T,D)
        return (self.weights().view(1, -1, 1, 1) * self.norm(x.float())).sum(1)


class ExactBiLSTM(nn.Module):
    """Bidirectional LSTM that respects valid lengths exactly, without PackedSequence.

    Forward direction runs on the right-padded batch (padding only follows valid frames).
    Backward direction runs on each sequence reversed *within its own valid length*, so
    it also starts at the true last frame. Outputs on valid frames equal those of
    nn.LSTM(bidirectional=True) on pack_padded_sequence (verified to ~1e-6), but use the
    fused CPU kernel (~6x faster than packed on CPU). Padded positions are garbage and
    must be masked downstream (attention pooling does).
    """

    def __init__(self, input_size, hidden_size, num_layers=1):
        super().__init__()
        self.fwd = nn.ModuleList()
        self.bwd = nn.ModuleList()
        for i in range(num_layers):
            d = input_size if i == 0 else 2 * hidden_size
            self.fwd.append(nn.LSTM(d, hidden_size, batch_first=True))
            self.bwd.append(nn.LSTM(d, hidden_size, batch_first=True))

    @staticmethod
    def _rev_index(mask):
        B, T = mask.shape
        ar = torch.arange(T, device=mask.device).unsqueeze(0).expand(B, T)
        L = mask.sum(1, keepdim=True)
        return torch.where(mask, (L - 1 - ar).clamp_min(0), ar)

    def forward(self, x, mask):
        idx = self._rev_index(mask).unsqueeze(-1)
        rev = lambda t: t.gather(1, idx.expand_as(t))
        h = x
        for f, b in zip(self.fwd, self.bwd):
            of, _ = f(h)
            ob, _ = b(rev(h))
            h = torch.cat([of, rev(ob)], -1) * mask.unsqueeze(-1).to(of.dtype)
        return h


class MultiHeadAttnPool(nn.Module):
    """H additive-attention heads; each head: masked softmax over valid frames."""

    def __init__(self, dim, heads=4, hidden=128):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, heads))
        self.heads = heads

    def forward(self, h, mask):       # (B,T,D) -> (B,H*D), attn (B,T,H)
        e = self.score(h).masked_fill(~mask.unsqueeze(-1), float("-inf"))
        a = torch.softmax(e, dim=1)
        pooled = torch.einsum("bth,btd->bhd", a, h)
        return pooled.reshape(h.size(0), -1), a


class ProposedHead(nn.Module):
    """P1: weighted layer pool (layers 2..10) -> 1D-CNN -> BiLSTM -> multi-head attention pool -> MLP."""

    def __init__(self, n_layers, dim=768, per_layer_norm=True, cnn_channels=256, kernel_sizes=(3, 5),
                 lstm_hidden=128, lstm_layers=1, attn_heads=4, attn_hidden=128, head_hidden=256,
                 dropout=0.1, n_classes=N_CLASSES):
        super().__init__()
        self.wlp = WeightedLayerPool(n_layers, dim, per_layer_norm)
        self.in_drop = nn.Dropout(dropout)
        self.convs = nn.ModuleList([nn.Conv1d(dim, cnn_channels, k, padding=k // 2) for k in kernel_sizes])
        c = cnn_channels * len(kernel_sizes)
        self.cnn_norm = nn.LayerNorm(c)
        self.drop = nn.Dropout(dropout)
        self.lstm = ExactBiLSTM(c, lstm_hidden, num_layers=lstm_layers)
        self.pool = MultiHeadAttnPool(2 * lstm_hidden, attn_heads, attn_hidden)
        d = 2 * lstm_hidden * attn_heads
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(dropout), nn.Linear(d, head_hidden), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(head_hidden, n_classes))

    def forward(self, x, mask, return_attn=False):   # x (B,L,T,D)
        m = mask.unsqueeze(-1).float()
        h = self.in_drop(self.wlp(x)) * m             # zero padded frames before the conv
        h = h.transpose(1, 2)
        h = torch.cat([F.gelu(conv(h)) for conv in self.convs], 1).transpose(1, 2)
        h = self.drop(self.cnn_norm(h)) * m
        h = self.lstm(h, mask)
        z, attn = self.pool(h, mask)
        logits = self.head(z)
        return (logits, attn) if return_attn else logits


def build_model(kind: str, mcfg: dict, dropout: float) -> nn.Module:
    if kind == "anchor":
        a = mcfg["models"]["anchor"]
        return AnchorHead(pooling=a["pooling"], dropout=dropout)
    p = mcfg["models"]["proposed"]
    return ProposedHead(n_layers=len(p["layers"]), per_layer_norm=p["per_layer_norm"],
                        cnn_channels=p["cnn"]["channels"], kernel_sizes=tuple(p["cnn"]["kernel_sizes"]),
                        lstm_hidden=p["bilstm"]["hidden_size"], lstm_layers=p["bilstm"]["num_layers"],
                        attn_heads=p["attention_pooling"]["num_heads"],
                        attn_hidden=p["attention_pooling"]["attn_hidden"], head_hidden=p["head_hidden"],
                        dropout=dropout)


def model_layers(kind: str, mcfg: dict) -> list[int]:
    return [mcfg["models"]["anchor"]["layer"]] if kind == "anchor" else list(mcfg["models"]["proposed"]["layers"])
