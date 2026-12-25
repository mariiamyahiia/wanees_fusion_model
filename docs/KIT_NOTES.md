# WANEES fusion kit — exact steps

Notation: `KIT` = this folder, `APP` = your `Autistic-Kid-Companion-App-main` folder.

## What is in the kit
```
app_drop_in/fusion/        engine, hub, face_onnx, face_hailo (optional), ser_adapter, behavior_adapter, stimming_model (Jana's file), config
app_drop_in/third_party/movinets/   MoViNet-pytorch (MIT) vendored, so the Pi never needs GitHub
app_drop_in/vision/emotion_predictor.py   drop-in replacement (ONNX face model, Keras fallback kept)
tools/                     apply_patches, setup_ser, setup_behavior, tests, benchmark_pi, evaluate_fusion, live_demo
config_examples/behavior_labels.json
requirements_fusion.txt
```

## Step 0 — what is still missing
1. **The real SER `best_head.pt` — all 20 `best_head*.pt` files you sent are 130-byte Git-LFS *pointers*, not weights.** Only ONE of them matters: the file named `best_head.pt` (= `demo_inference/checkpoint/best_head.pt`, real size **10,132,211 bytes**, sha256 starts `861f24c6f984…`, it is `experiments/cbesd/stage3_adapt_v1_vtlp_v1/fold_0/seed_0`). The other 19 are anchor / baseline heads the app does not use; ignore them.
   A "Download ZIP" of a GitHub repo and some browser/upload paths give pointers instead of the binary. Get the real one with either:
   `git clone <SER repo> && cd SER && git lfs install && git lfs pull`  (then use `demo_inference/checkpoint/best_head.pt`), or the SER teammate sends the file from their own disk.
   Check it: `ls -l best_head.pt` must be ≈10 MB and `sha256sum best_head.pt` must start with `861f24c6f984`. `setup_ser.py` also verifies this and refuses anything else.
2. **A person-detector for the behaviour crop (recommended, optional).** Jana's answers: training clips were cropped to ONE fixed square around the whole person (YOLO11n person box, ~5 Hz, most central fully visible person), saved 256×256. The kit now (a) crops one fixed box per 2.4 s window, never per frame, (b) saves 256 px like training, (c) uses the face box × 5.5 face-widths (top margin 0.8) as a proxy when no detector is present, and (d) uses a real YOLO11n person box when `models/behavior/yolo11n.onnx` exists. Export it once on any PC: `pip install ultralytics && yolo export model=yolo11n.pt format=onnx imgsz=320 opset=12`, copy the .onnx to `APP/models/behavior/yolo11n.onnx`. (Its decode logic is unit-tested; the model itself is not tested here. On the Pi it runs only 3× per 2 s window in the worker thread.)
3. **Doctors/therapists must confirm** the behaviour weights and the head-banging alert rule (clinical decision). Facts to show them (from Jana, unseen children): when the model says arm_flapping it is right 86 %, spinning 87 %, hand_action 67 %, head_banging 65 %; it misses 27 % of real head banging and confuses it with spinning and calm. Kit defaults: head-banging = alert that needs ≥ 6 s of sustained evidence; hand_action weight 0.15 (weakest class); flapping/spinning 0.3 and ignored when the child looks clearly happy. If they do not want a child-facing action from a behaviour-only alert, set `distress.alert_alone_fires` to `false` (then it is only logged, and only fires together with a sad/fearful/angry face or voice).
4. Which AI HAT+ you have (13 or 26 TOPS) and whether you have a `.hef` — optional.

## Step 1 — install on the laptop (Ubuntu)   (APP = the `Autistic-Kid-Companion-App-wanees-os` folder)
```bash
cp -r "$APP" "${APP}_backup"
conda create -n wanees python=3.11 -y && conda activate wanees      # newest Python often has no torch wheels yet
pip install -r "$APP/requirements.txt" -r "$KIT/requirements_fusion.txt"

python "$KIT/tools/apply_patches.py" "$APP"       # 5 small edits (face_input, main, stt_engine, db_manager, emotion_predictor); .bak copies; safe to re-run
cp -r "$KIT/app_drop_in/fusion" "$KIT/app_drop_in/third_party" "$KIT/app_drop_in/deploy" "$APP/"      # NOTE: do NOT copy any vision/emotion_predictor.py - the patch edits the app's own file
mkdir -p "$APP/models/face" "$APP/tools"
cp results_soup/child_fer_model.onnx results_soup/child_fer_model_info.json "$APP/models/face/"
cp "$KIT"/tools/*.py "$APP/tools/"

python "$KIT/tools/setup_behavior.py" --app "$APP" --weights /path/to/best.pt
cp /path/to/yolo11n.onnx "$APP/models/behavior/"          # optional, see Step 0.2
# SER: real demo file (Step 0.1).  For a pipeline test only, a different real head can be installed with --force
python "$KIT/tools/setup_ser.py" --ser-repo /path/to/SER-main --app "$APP" \
       --checkpoint /path/to/REAL/best_head.pt --download-backbone   # needs internet once (~380 MB)
```
**Nothing is analysed unless ALL of these are true** (the newest app is privacy-first and the fusion respects every one of them):
1. `APP/config/app_config.json` → `"ambient_emotion_enabled": true` (it ships as `false`); keep `"face_input_enabled": true` — the hook lives in the camera loop `core/face_input.py`.
2. For that child, in the app: the parent has completed the **consent screen** (`guardian_consent`), **Camera** is ON, and **Emotion observation** is ON in Robot Settings (default OFF). The settings text of that switch is updated by the patch so a parent is told that face *and voice* are analysed on the robot and nothing is recorded or sent. The app re-reads these every 10 s; turning one off stops face, voice and behaviour analysis and clears the fused state.
3. The microphone switch controls whether the voice channel can ever hear anything (the app's own rule).
Models are only loaded once all of the above hold: with the switches off the hub is never created.
Fused emotions flow through the app's existing `_on_ambient_emotion` / `_on_camera_distress` handlers, and are written to `emotion_logs` with `source="fusion"` and the reason in `action_taken`. Look for lines starting `[WANEES-OS] fusion:` in the terminal: a start line with each channel's status, "first … reading received", every announced emotion, and a heartbeat every 30 s.
**Before running the app, make sure its own packages are installed** (`pip install -r requirements.txt`): a missing `faster_whisper`, `pygame`, `edge_tts` etc. means no speech, therefore no voice channel.

## Fastest way to a real accuracy number (about 30 minutes)
Nothing is measured until labelled recordings exist, so do this first, then everything else follows from it:
```bash
python tools/check_switches.py                       # 1. is anything blocking the fusion? (consent, camera, emotion observation, models)
python tools/record_session.py --participant mariam --reps 4      # 2. guided: it tells you which emotion to act and what to say (6 emotions x 4, ~6 min)
python tools/record_session.py --participant <teammate> --reps 4  #    repeat with at least 2-3 people (needs >= 20 segments in total)
python tools/evaluate_fusion.py --log logs/fusion_log.jsonl --gt ground_truth_mariam.csv ground_truth_<teammate>.csv --write-calibration fusion_calibration.json
cp fusion_calibration.json fusion/                  # 3. from now on every decision shows 'measured accuracy at this certainty ~X%'
```
`record_session.py` needs `pip install sounddevice`, a webcam and a microphone, uses the real models, and asks for the participant's consent. `--simulate` runs the whole chain with fake readings (no camera or microphone) to check the tooling. Use the real demo SER head for numbers you will quote (`check_switches.py` tells you which head is installed).

## Reading your own log (one command)
`python tools/summarize_log.py logs/fusion_log.jsonl` prints, per channel, how many readings arrived, how many were too unsure (gated), the label mix and certainty, what the fusion answered, and **warnings** for the usual faults: a saturated voice model (certainty 1.00), a face channel that never clears the gate, answers that came from one channel only.
Built-in safeguards you should know about (all in `fusion_config.json`):
- **Speech gate:** a clip is ignored unless it has speech-like dynamics (`voice.min_dynamic_ratio` 2.5, `min_voiced_s` 0.5). The app normalises gain, so steady noise, hum or silence would otherwise be boosted and still get a confident label.
- **Probability smoothing:** voice 0.10, face 0.02, so a model that outputs exactly 1.000 cannot mean "certain".
- **Independent readings:** a distress event needs at least 2 separate readings within 12 s (`distress.min_readings`); one voice clip decays slowly and must not look "sustained".
- Make sure Wanees is not hearing **its own voice**: the app log shows "TTS watchdog - voice took too long, resuming listening", which reopens the microphone while speech may still be playing. Test with headphones, or ask the app teammate to keep the microphone closed until playback has truly ended.

## The confidence score (what it means, and how to get a real accuracy number)
Every fused decision carries four things (log line, `emotion_logs.action_taken`, `logs/fusion_log.jsonl`):
| field | meaning | is it an accuracy? |
|---|---|---|
| **certainty** (0.55-1.0) | the fused probability of the winning class | **No.** A model score; it can be over- or under-confident |
| **evidence** `strong / moderate / weak / none` | *strong*: at least 2 channels agree and certainty >= 0.75; *moderate*: 2 agree below 0.75, or one channel >= 0.70; *weak*: one channel < 0.70, or the channels disagreed and the stronger won; *none*: uncertain, no action | **No.** How well supported the answer is |
| **channels agreeing** (`2/2`) | whether face and voice back each other | No |
| **measured accuracy at this certainty** | the accuracy actually observed at this certainty on YOUR labelled sessions | **Yes, but only after calibration**; until then the line says "accuracy not measured yet" |
To get the real number:
1. Record scripted sessions (Step 5) and write `ground_truth.csv`.
2. `python tools/evaluate_fusion.py --log logs/fusion_log.jsonl --gt ground_truth.csv --write-calibration fusion_calibration.json`
   It prints, for face-only / voice-only / fused: accuracy when answering, coverage, macro-F1, each with a 95% interval (bootstrap over whole segments, because moments inside one acted segment are not independent); a reliability table (certainty bin -> measured accuracy); ECE (how honest the certainty is; 0 = perfectly honest); and accuracy-vs-coverage if the gate were raised.
3. It refuses to write the calibration with fewer than 20 segments (a calibration from tiny data would claim precision you do not have). Copy the file next to `fusion_config.json`; the app then adds "measured accuracy at this certainty ~X% (n=...)" to every decision. A bin with fewer than 20 measurements is not trusted and shows nothing.
4. Quote the **interval**, not the point value, and say what the data was (acted sessions, not autistic children).

## Step 2 — test each model alone (from `APP`)
```bash
python tools/test_fusion_synthetic.py            # engine logic incl. evidence strength and calibration, 30 checks, no models needed
python tools/test_behavior_adapter.py            # frame sampling / crop / scores with a fake model
python tools/test_face.py some_face.jpg          # face model (ONNX)
python tools/test_ser.py some_clip.wav           # voice model (English child speech)
python tools/test_behavior.py clip1.mp4 clip2.mp4      # REAL best.pt: Jana's reference code vs the app's pipeline, side by side
python tools/test_behavior.py --folder clips/          # clips/<arm_flapping|hand_action|head_banging|spinning|no_behavior>/*.mp4 -> accuracy + confusion matrix
python tools/test_behavior.py --folder clips/ --raw-dir raw/   # raw/ = the ORIGINAL uncropped videos (same file names): Jana's crop vs the APP's own crop
python tools/test_behavior.py --cam                    # live webcam with the app's crop
```
Pass: each prints sensible output on clips where you know the answer. For behaviour: use Jana's *validation* clips (never training clips). REFERENCE must reproduce her notebook's numbers; Jana's own suggested test is `--raw-dir`: run the app's cropping on a few of her original videos and check the predictions stay similar to her cropped clips (the printed `[box: person|face|center]` shows which crop was used). If they drift (especially flapping missed because the arms are cut off), raise `behavior.body_scale` or install the YOLO detector. `--cam` tells you whether the face-relative crop works on a live person (do a few seconds of flapping and head-nodding in front of it). `--dry-run` checks the tooling without torch or best.pt.

## Step 3 — fused live view, then the real app
```bash
python tools/live_demo.py        # V = record 4 s of voice. Shows face / voice / behaviour votes, fused result and the reason
./run_wanees.sh   (or python main.py)   # then watch logs/fusion_log.jsonl and the emotion_logs table (source = "fusion")
```

## Step 4 — Raspberry Pi 5 (the new app already ships `deploy/setup_pi.sh`)
```bash
rsync -av "$APP/" pi@<pi>:~/wanees/            # includes models/, ser_model/, third_party/, fusion/, deploy/
ssh pi@<pi> 'cd ~/wanees && bash deploy/setup_pi.sh'            # the app's own setup (once)
ssh pi@<pi> 'cd ~/wanees && bash deploy/setup_fusion_pi.sh'     # adds onnxruntime/torch/transformers, runs tests + benchmark
```
The app's Pi design is deliberately light (no TensorFlow, TFLite face model ~6 ms, Whisper `small`). **Torch + the SER + MoViNet are the heavy additions**, so measure with the *whole app running* (Whisper, UI, camera, TTS), not only with the benchmark:
| model | runs on | budget | if over budget |
|---|---|---|---|
| face ONNX (EfficientNet-B0, 2 Hz) | Pi CPU (HAT optional) | < 100 ms | `face.infer_every_s` 1.0 |
| SER mHuBERT-147 head (per utterance, background thread) | Pi CPU only | < 4 s / clip | `voice.max_s` 5; `voice.torch_threads` 3 |
| MoViNet-A2 (every 2 s, background thread) | Pi CPU only | < 2 s / clip | `behavior.stride_s` 4, or `modalities.behavior.enabled=false` |
| YOLO11n person box (3 frames / window, worker thread) | Pi CPU (optional) | < 150 ms / frame | `behavior.use_person_detector=false` |
SER and MoViNet never run at the same time (shared lock). **None of this is measured on a Pi — you must measure it.** If the combined load makes Whisper or the UI laggy, drop behaviour first, then raise the strides. `hub.stats` (face_used / skipped_small / skipped_blur) tells you why the face channel might be silent.
Optional HAT for the face model: `python tools/test_face_backends.py hailo_calib_set_uint8.npy` (needs `models/face/child_fer_model.hef`); set `face.backend` to `"hailo"` only if it prints "OK to enable". SER (transformer) and MoViNet (3-D conv) are treated as CPU models; I did not verify Hailo support for them.

## Step 5 — measure the fusion (testing methodology)
1. Record scripted sessions (app running, `logs/fusion_log.jsonl` is written automatically): a person acts each emotion for ~8 s with face + voice (English phrases) and, separately, the behaviours. Write `ground_truth.csv` (`start,end,label`, seconds from the first log line).
2. `python tools/evaluate_fusion.py --log logs/fusion_log.jsonl --gt ground_truth.csv --grid` → compares face-only / voice-only / fused (accuracy when it answers, coverage, macro-F1) and searches weights/gates.
3. Tune on some sessions, report on **other** sessions (a grid search on a small set overfits).
4. Test Arabic separately before adding `"ar"` to `voice.languages` (default `["en"]`: the SER was trained on English child speech).
This shows whether fusion beats the single modalities on the same recordings; it is not clinical validity on autistic children.

## Step 6 — freeze
Pin versions (`pip freeze > requirements.lock`), keep `fusion_config.json` under version control, back up `APP` + `models/`, and re-run Step 2 tests on the Pi after any change.
