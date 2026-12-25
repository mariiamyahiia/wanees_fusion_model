"""One shared label space for every modality.

Canonical labels are exactly the strings the ARIA app already uses
(vision/emotion_predictor.py, core/emotion_monitor.py), so no UI code changes.

    face model  (results_soup ONNX)  : angry fear happy neutral sad surprise   (6)
    voice model (SER, C-BESD heads)  : Neutral Happy Sad Angry Fear            (5, NO surprise)
    behaviour model (MoViNet)        : defined in config/behavior_labels.json (not an emotion model)
"""
import numpy as np

CANON = ["anger", "fear", "happy", "neutral", "sadness", "surprise"]
IDX = {c: i for i, c in enumerate(CANON)}
N = len(CANON)

# output order of child_fer_model.onnx  (child_fer_model_info.json -> "labels")
FACE_ORDER = ["angry", "fear", "happy", "neutral", "sad", "surprise"]
# output order of the SER head (code/configs/model_config.yaml -> labels)
SER_ORDER = ["Neutral", "Happy", "Sad", "Angry", "Fear"]

ALIAS = {
    "angry": "anger", "anger": "anger", "upset": "anger",
    "fear": "fear", "scared": "fear", "fearful": "fear",
    "happy": "happy", "joy": "happy",
    "neutral": "neutral", "natural": "neutral", "calm": "neutral",
    "sad": "sadness", "sadness": "sadness",
    "surprise": "surprise", "surprised": "surprise",
}
DISTRESS = ("anger", "fear", "sadness")
DISTRESS_IDX = [IDX[c] for c in DISTRESS]


def canon(label: str) -> str:
    return ALIAS.get(str(label).strip().lower(), str(label).strip().lower())


def vector(probs_by_label: dict):
    """{any-name: prob} -> (p[6] float32, covered[6] bool).

    `covered[c]` is False for classes the modality cannot express at all
    (the SER model has no 'surprise'). The fusion engine treats those as
    'no opinion' instead of 'probability zero'.
    """
    p = np.zeros(N, dtype=np.float32)
    cov = np.zeros(N, dtype=bool)
    for k, v in probs_by_label.items():
        c = canon(k)
        if c in IDX:
            p[IDX[c]] += float(v)
            cov[IDX[c]] = True
    s = p.sum()
    if s > 0:
        p /= s
    return p, cov
