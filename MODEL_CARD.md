# Model card: WANEES fused emotion-and-distress model (v1.0.0)

## What it is
A **decision-level (late-fusion) multimodal ensemble with calibrated abstention**, delivered as one bundle. It is *not* one jointly trained
neural network: there is no dataset with face, voice and video of the same child with the same labels, so each channel keeps its own trained weights and a
transparent rule combines their probabilities. It answers "which expression cue is most supported right now, how well supported is it, and is there
a sign of distress?" - or it abstains.

## Intended use
Support signal for a therapist/parent-supervised companion robot (comfort offers, session logs). **Not** a diagnosis, not a measurement of how a child feels,
never the only input to a decision about a child. A face or a voice is not a reliable sign of feelings in autistic children; the child's own cards come first.

## Components
| channel | model | input | output | trained on (owner's report) | reported performance (owner) |
|---|---|---|---|---|---|
| face | EfficientNet-B0 model soup, ONNX, 160 px, 3,994,226 parameters | one face crop | 6 probabilities: anger fear happy neutral sadness surprise | FER2013 then children's FER2013 subset | 71.6% accuracy, macro-F1 0.698 on 926 cleaned children test images (with test-time augmentation) |
| voice | frozen mHuBERT-147 + trained head | one utterance (0.6-8 s, speech-like) | 5 probabilities: neutral happy sad angry fear (no surprise) | English child speech (C-BESD etc.) | 84% (owner's report) |
| behaviour | MoViNet-A2, PyTorch | 13 frames over 2.4 s, one fixed person crop, 256 px | 5 classes: arm_flapping hand_action head_banging spinning no_behavior | ESBD-based clips | precision on unseen children 86% / 67% / 65% / 87%; 27% of head banging missed |

## Fusion rule (all numbers in `fusion/fusion_config.json`)
Per reading: probability smoothing -> temperature -> gate (0.55) -> exponential age decay (half-lives 3 s face, 10 s voice, 8 s behaviour).
Combine: weighted linear opinion pool over the classes each channel can express. Abstain ("uncertain", no action) if certainty < 0.55 or the channels disagree with a margin < 0.10.
Distress: anger+fear+sadness of the fused vote (+ capped behaviour boost); head banging is a separate alert. Distress events need >= 2 independent readings.

## Outputs of `WaneesFusionModel.predict / fuse_probs`
`emotion` (or None), `certainty` (a model score, **not** an accuracy), `evidence` (strong / moderate / weak / none), `expected_accuracy` (measured accuracy at this certainty; None until a
calibration file from real paired recordings exists), `distress`, `alert`, `channels_used`, `votes`, `explanation` (plain language).

## Measured performance of the fused model
<!-- METRICS:START -->
*Not measured yet.* Run `python tools/evaluate_bundle.py --face face_test.npz --voice voice_test.npz --update-model-card` (virtual pairs, an upper estimate) and, for a number you can quote,
`--paired paired.npz` on real recordings. This block is then filled in automatically.
<!-- METRICS:END -->

## Calibration status
See `python -c "from fusion.model import WaneesFusionModel as M; print(M.load().status())"`. Until `fusion/fusion_calibration.json` exists, `expected_accuracy` is None.

## Known limitations
1. No validation on autistic children; all training/test data are typically-developing children or adults, mostly acted or web-collected. Doctors have asked for autistic-child data; ethics approval is required first.
2. The face ceiling is ~72% across architectures (label noise in FER2013). Fear and sadness are the weakest classes.
3. The voice head was trained on English; Arabic is untested (the app ignores non-English clips by default). The robot hearing its own voice would corrupt the channel.
4. Behaviour: hand_action is the least reliable class; head-banging alerts are wrong about 1 time in 3 at clip level.
5. Virtual-pair evaluation assumes independent channel errors and is optimistic.
6. Pi 5 timings are targets, not measurements.

## Privacy
Only probabilities, labels and a plain-language reason are logged; no images or audio are stored. The app patches require guardian consent, camera on, and the parent's "Emotion observation" switch before anything is analysed.

## Integrity and versions
`bundle_manifest.json` holds the sha256 of every file; `python verify_bundle.py` checks it. Change weights only with `python update_weights.py`.
