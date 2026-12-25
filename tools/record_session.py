#!/usr/bin/env python3
"""Guided recording of LABELLED acted sessions - the data needed to measure the fusion's real accuracy.

    python tools/record_session.py --participant mariam --reps 4          # 6 emotions x 4 = 24 segments, about 6 minutes
    python tools/record_session.py --simulate --reps 4 --root /tmp/sim    # no camera/mic: checks the whole chain with fake readings

For each prompt the participant acts the emotion with face AND voice (a sentence is suggested). The tool pushes the camera
frames and the last 4 s of audio through the real fusion hub, logs every reading, and writes ground_truth_<participant>.csv.
Scored window of each 8 s segment = seconds 5-8 (face and voice both fresh); the engine for a segment only sees that segment.
Then:   python tools/evaluate_fusion.py --log logs/fusion_log.jsonl --gt ground_truth_<participant>.csv --write-calibration fusion_calibration.json

ONLY record people who agreed (team members). Do NOT record children or autistic participants with this tool: that needs
ethics approval and the doctors' protocol.   Needs: opencv, sounddevice (pip install sounddevice), the models installed.
"""
import argparse, csv, random, sys, tempfile, time, wave
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
APP = HERE.parent if (HERE.parent / "fusion").exists() else Path.cwd()
for p in (HERE.parent / "app_drop_in", APP):
    sys.path.insert(0, str(p))
from fusion.hub import FusionHub
from fusion.engine import Observation
from fusion import labels as L

PHRASES = {"happy": "I am so happy today!", "sadness": "I feel very sad.", "anger": "I am really angry!",
           "fear": "I am scared.", "neutral": "The table is by the window.", "surprise": "Wow, I did not expect that!"}
PREP_S, ACT_S, PUSH_AT, SCORE_FROM, SR = 3.0, 8.0, 4.5, 5.0, 16000


def plan(reps, seed):
    rng = random.Random(seed); seq = []
    for _ in range(reps):
        block = list(L.CANON); rng.shuffle(block)
        if seq and block[0] == seq[-1]:
            block.append(block.pop(0))
        seq += block
    return seq


def write_gt(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["start", "end", "label", "context_start"]); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participant", default="p1"); ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--root", default=str(APP)); ap.add_argument("--simulate", action="store_true")
    a = ap.parse_args()
    root = Path(a.root); root.mkdir(parents=True, exist_ok=True)
    hub = FusionHub.instance(root)
    hub.enabled = hub.parent_ok = True                       # stand-alone research tool: the recorder's consent is asked below
    gt_path = Path(f"ground_truth_{a.participant}.csv")
    seq = plan(a.reps, a.seed)
    if not a.simulate:
        print(__doc__.split("ONLY record")[1].split("Needs")[0].strip().join(["ONLY record ", ""]))
        if input("Has every person who will be recorded agreed? Type yes: ").strip().lower() != "yes":
            sys.exit("Aborted.")
        import cv2, sounddevice as sd
        try:
            from vision.face_detector import FaceDetector
            det = FaceDetector(); face_of = det.get_largest_face
        except Exception:
            casc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            def face_of(fr):
                f = casc.detectMultiScale(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), 1.2, 5, minSize=(64, 64))
                return max(f, key=lambda b: b[2] * b[3]) if len(f) else None
        if hub.face is None:
            sys.exit(f"face model not ready: {hub.status['face']}")
        t0 = time.time()
        while hub.status["voice"] == "loading" and time.time() - t0 < 180:
            print("waiting for the voice model to load ...", end="\r"); time.sleep(1)
        print(f"channels: face={hub.status['face']} | voice={hub.status['voice']}")
        cap = cv2.VideoCapture(a.camera); audio = []
        def cb(indata, frames, tm, status): audio.append(indata.copy())
        stream = sd.InputStream(samplerate=SR, channels=1, dtype="int16", callback=cb); stream.start()
        clock = time.time
    else:
        sim_t = [1.8e9]; clock = lambda: sim_t[0]; rng = np.random.default_rng(a.seed)
    rows, abort = [], False
    for k, lab in enumerate(seq):
        seg0 = clock() + PREP_S; pushed = False; last_face = 0.0
        print(f"[{k + 1}/{len(seq)}] {lab.upper()}  -  say: \"{PHRASES[lab]}\"")
        while clock() < seg0 + ACT_S:
            now = clock()
            if a.simulate:
                sim_t[0] += 0.1
                if now >= seg0 and now - last_face >= 0.5:                       # fake face reading, ~65% right
                    last_face = now; pr = rng.dirichlet(np.ones(6) * 0.6)
                    if rng.random() < 0.65: pr = pr * 0.3; pr[L.IDX[lab]] += 0.7
                    hub._observe(Observation("face", now, (pr / pr.sum()).astype(np.float32), np.ones(6, bool)))
                if now >= seg0 + PUSH_AT and not pushed and lab != "surprise":    # fake voice reading, ~80% right
                    pushed = True; names = ["neutral", "happy", "sadness", "anger", "fear"]
                    pr = rng.dirichlet(np.ones(5) * 0.6)
                    if rng.random() < 0.80: pr = pr * 0.2; pr[names.index(lab)] += 0.8
                    p, c = L.vector(dict(zip(names, pr / pr.sum())))
                    hub._observe(Observation("voice", now, p, c, meta={"seconds": 4.0}))
            else:
                ok, frame = cap.read()
                if not ok:
                    abort = True; break
                face = face_of(frame)
                if face is not None and now >= seg0:
                    hub.push_face_frame(frame, face, now)
                if now >= seg0 + PUSH_AT and not pushed:
                    pushed = True
                    x = np.concatenate(audio)[-SR * 4:] if audio else np.zeros(1, np.int16)
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                        with wave.open(tmp.name, "wb") as wf:
                            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes(x.tobytes())
                    hub.push_voice_wav(tmp.name, lang="en", t=now)
                    audio.clear()
                st = hub.tick(now)[0]
                txt = (f"GET READY: {lab.upper()} in {seg0 - now:.0f}s" if now < seg0 else f"ACT {lab.upper()}  ({seg0 + ACT_S - now:.0f}s)   say: {PHRASES[lab]}")
                cv2.putText(frame, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.putText(frame, f"live fused: {st.emotion or st.reason} {st.confidence:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.imshow("record session (q = stop)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    abort = True; break
            hub.tick(now) if a.simulate else None
        if abort:
            break
        rows.append([f"{seg0 + SCORE_FROM:.3f}", f"{seg0 + ACT_S:.3f}", lab, f"{seg0:.3f}"])
        write_gt(gt_path, rows)                                                     # saved after every segment
    if not a.simulate:
        cap.release(); stream.stop(); cv2.destroyAllWindows()
    print(f"\n{len(rows)} segments written to {gt_path}; readings are in {root / 'logs' / 'fusion_log.jsonl'}")
    print(f"next:  python tools/evaluate_fusion.py --log {root / 'logs' / 'fusion_log.jsonl'} --gt {gt_path} --write-calibration fusion_calibration.json")


if __name__ == "__main__":
    main()
