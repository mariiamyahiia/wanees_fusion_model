# wanees_fusion_model - the fused model, in one folder

**What it is:** the face, voice and behaviour models plus the fusion rule behind one object, `WaneesFusionModel`. Technically a *late-fusion multimodal ensemble with
calibrated abstention* (see MODEL_CARD.md). It can be tested on its own, and installed into the app with one command.

## 1. Look at it
```python
from fusion.model import WaneesFusionModel
m = WaneesFusionModel.load()                  # run from this folder
print(m.status())                             # which models are installed, whether a calibration exists
r = m.predict(face_bgr=img, wav16k=audio)     # any subset of: face_bgr, wav16k, clip_rgb
print(r.emotion, r.certainty, r.evidence, r.expected_accuracy, r.distress, r.alert); print(r.explanation)
```

## 2. Measure it on its own (no app, no camera)
```bash
pip install -r requirements_fusion.txt
# a) run each model once over its labelled TEST split and keep the probabilities
python tools/extract_probs.py --channel face     --manifest face_test.csv     --out face_test.npz
python tools/extract_probs.py --channel voice    --manifest voice_test.csv    --out voice_test.npz
python tools/extract_probs.py --channel behavior --manifest behavior_test.csv --out behavior_test.npz   # optional
# b) honest certainty per channel, fitted on each model's VALIDATION split (not the test split)
python tools/fit_temperature.py --probs face_val.npz  --channel face  --apply
python tools/fit_temperature.py --probs voice_val.npz --channel voice --apply
# c) accuracy, coverage, macro-F1, 95% intervals, reliability table, ECE, what happens when face and voice disagree
python tools/evaluate_bundle.py --face face_test.npz --voice voice_test.npz --behavior behavior_test.npz --update-model-card
```
manifest CSVs: `path,label` (labels: anger fear happy neutral sadness surprise; behaviour: the 5 class names). Output: `EVALUATION.md`, `evaluation_report.json`, and the MODEL_CARD metrics block.
**Read the label on the result:** with unimodal test sets the evaluation uses *virtual pairs* (a face sample and a voice sample of the same emotion) and assumes independent channel errors, so it
is an **upper estimate**. For a number you can quote, record real paired moments (`tools/record_session.py`, or `tools/extract_paired.py`) and run
`python tools/evaluate_bundle.py --paired paired.npz --write-calibration fusion/fusion_calibration.json` - after that every decision carries "measured accuracy at this certainty".

## 3. Hand it to the app teammate (one command)
```bash
python verify_bundle.py                                   # after copying: all files must match
python install_into_app.py --app "/path/to/Autistic-Kid-Companion-App-wanees-os" --dry-run     # shows the plan
python install_into_app.py --app "/path/to/Autistic-Kid-Companion-App-wanees-os" --download-backbone
```
**Switches (nothing is analysed until all are on):** config `ambient_emotion_enabled: true`; per child: consent screen done, Camera on, Emotion observation on. `python tools/check_switches.py` tells you what blocks.
Live evidence: `[WANEES-OS] fusion:` lines in the terminal, `logs/fusion_log.jsonl`, `python tools/summarize_log.py`.

## 4. Before you trust any number
- The installed SER head is the **demo** model (sha256 `861f24c6f984...`, verified). If `ser_model/CHECKPOINT_NOT_DEMO.txt` ever exists, a test head has been swapped in.
- Real behaviour inference (MoViNet) has been exercised only through its adapter logic with a stand-in model; run `python tools/test_behavior.py --folder clips/` on your own clips first.
- Windows/Linux/Pi: Python 3.11 is what the app uses; the code avoids 3.12-only syntax.
See `docs/KIT_NOTES.md` for the app-side details (Pi setup, benchmark, recording sessions, privacy gates).
