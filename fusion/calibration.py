"""Maps a fused certainty (0.55-1.0) to the accuracy we actually MEASURED at that certainty on our own recorded sessions.

The file fusion_calibration.json is produced by  tools/evaluate_fusion.py --write-calibration  from labelled sessions.
Until it exists, expected accuracy is None: the fused 'certainty' is a model score, NOT a measured accuracy.
"""
import json
from pathlib import Path


class Calibration:
    def __init__(self, path=None):
        self.bins, self.meta = [], {}
        if path and Path(path).exists():
            try:
                d = json.load(open(path, encoding="utf-8"))
                self.bins = d.get("bins", [])
                self.meta = {k: v for k, v in d.items() if k != "bins"}
            except Exception:
                self.bins = []

    @property
    def available(self) -> bool:
        return bool(self.bins)

    def expected(self, conf: float):
        """-> (accuracy 0..1, n ticks behind it) or (None, 0) when there is not enough evidence."""
        min_n = int(self.meta.get("min_bin_n", 20))
        for b in self.bins:
            if b["lo"] <= conf < b["hi"]:
                if b.get("n", 0) >= min_n and b.get("acc_iso") is not None:
                    return float(b["acc_iso"]), int(b["n"])
                return None, 0
        return None, 0
