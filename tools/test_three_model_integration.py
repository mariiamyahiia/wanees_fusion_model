#!/usr/bin/env python3
"""Standalone live integration test for Wanees face + voice + behavior fusion.

Controls:
    V = record and submit a 4-second voice clip
    Q = quit and print test report

Uses the real models through FusionHub.
Does not modify model weights or configuration.
"""

import argparse
import sys
import time
import wave
import tempfile
import threading
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fusion.hub import FusionHub


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--no-audio", action="store_true")
    args = parser.parse_args()

    print("\n========== WAN EES THREE-MODEL INTEGRATION TEST ==========\n")

    # Initialize the real fusion hub.
    hub = FusionHub.instance(ROOT)

    # Standalone test: explicitly enable the hub independently
    # of the parent application's observation setting.
    hub.enabled = True
    hub.parent_ok = True

    print("Model initialization:")
    for name, status in hub.status.items():
        print(f"  {name:10s}: {status}")

    # Initialize the same OpenCV Haar fallback used by record_session.py.
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_path)

    if cascade.empty():
        sys.exit(f"Could not load Haar cascade: {cascade_path}")

    def get_largest_face(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(
            gray, 1.2, 5, minSize=(64, 64)
        )
        return max(faces, key=lambda b: b[2] * b[3]) if len(faces) else None

    print("\nFace detector: OpenCV Haar Cascade ready")

    # Open camera.
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit(f"Cannot open camera {args.camera}")

    print("Camera: ready")

    # Optional microphone.
    sd = None
    if not args.no_audio:
        try:
            import sounddevice as sd
            print("Microphone: sounddevice available")
        except Exception as e:
            print(f"Microphone unavailable: {e}")
            print("Continue with face and behavior only.")

    # Capture behavior probabilities without changing the model.
    behavior_latest = {
        "label": "warming up",
        "confidence": 0.0
    }
    behavior_lock = threading.Lock()

    if hub.beh is not None:
        original_predict = hub.beh._predict

        def monitored_predict(frames):
            probs = original_predict(frames)
            label = max(probs, key=probs.get)

            with behavior_lock:
                behavior_latest["label"] = label
                behavior_latest["confidence"] = float(probs[label])

            return probs

        hub.beh._predict = monitored_predict

    # Voice recording state.
    recording = None
    recording_until = 0.0

    print("\nControls:")
    print("  V = record 4 seconds of voice")
    print("  Q = quit")
    print("\nKeep your upper body visible to the camera.")
    print("Behavior inference needs approximately 2.4 seconds of video.\n")

    started = time.time()
    frames_seen = 0
    face_detected = 0
    voice_submitted = 0
    voice_errors = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera frame unavailable.")
                break

            now = time.time()
            frames_seen += 1

            # Face detection and face emotion inference.
            face = get_largest_face(frame)

            if face is not None:
                face_detected += 1
                x, y, w, h = [int(v) for v in face]

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 200, 0),
                    2
                )

                hub.push_face_frame(frame, face, now)

            # Behavior pipeline receives every camera frame.
            # YOLO person detection is handled inside BehaviorAdapter.
            hub.push_behavior_frame(frame, now, face)

            # Advance fusion.
            state, new_emotion, distress_event = hub.tick(now)

            with behavior_lock:
                behavior_label = behavior_latest["label"]
                behavior_conf = behavior_latest["confidence"]

            lines = [
                f"FUSED: {state.emotion or state.reason} "
                f"confidence={state.confidence:.2f}",
                f"Distress={state.distress:.2f} Alert={state.alert:.2f}",
                f"Behavior: {behavior_label} {behavior_conf:.2f}",
                f"Readings: face={hub._n['face']} "
                f"voice={hub._n['voice']} "
                f"behavior={hub._n['behavior']}",
                f"Face: {hub.status['face']}",
                f"Voice: {hub.status['voice']}",
                f"Behavior: {hub.status['behavior']}"
            ]

            for i, line in enumerate(lines):
                cv2.putText(
                    frame,
                    line[:100],
                    (10, 25 + i * 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2
                )

            # Finish asynchronous voice recording.
            if recording is not None and now >= recording_until:
                sd.wait()

                try:
                    with tempfile.NamedTemporaryFile(
                        suffix=".wav",
                        delete=False
                    ) as tmp:
                        wav_path = Path(tmp.name)

                    with wave.open(str(wav_path), "wb") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(16000)
                        wf.writeframes(recording.tobytes())

                    # Hub reads the WAV immediately.
                    hub.push_voice_wav(
                        str(wav_path),
                        lang="en-US",
                        t=now
                    )

                    wav_path.unlink(missing_ok=True)

                    voice_submitted += 1
                    print("Voice clip submitted to SER.")

                except Exception as e:
                    voice_errors += 1
                    print(f"Voice submission failed: {e}")

                recording = None

            cv2.imshow("Wanees - Three Model Integration", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("v") and recording is None:
                if sd is None:
                    print("Microphone unavailable.")
                elif hub.ser is None:
                    print("SER model unavailable:", hub.status["voice"])
                else:
                    recording = sd.rec(
                        int(4 * 16000),
                        samplerate=16000,
                        channels=1,
                        dtype="int16"
                    )
                    recording_until = now + 4.0
                    print("Recording voice for 4 seconds...")

    except KeyboardInterrupt:
        print("\nInterrupted by user.")

    finally:
        cap.release()
        cv2.destroyAllWindows()

    elapsed = time.time() - started

    print("\n========== INTEGRATION TEST REPORT ==========")
    print(f"Duration:             {elapsed:.2f} seconds")
    print(f"Camera frames:        {frames_seen}")
    print(f"Frames with face:     {face_detected}")

    print("\nModel status:")
    for name, status in hub.status.items():
        print(f"  {name:10s}: {status}")

    print("\nObservations received by fusion:")
    for name, count in hub._n.items():
        print(f"  {name:10s}: {count}")

    print("\nVoice:")
    print(f"  Clips submitted: {voice_submitted}")
    print(f"  Submission errors: {voice_errors}")
    print(f"  Clips accepted: {hub.stats['voice_used']}")
    print(f"  Rejected as non-speech: {hub.stats['voice_rejected_not_speech']}")

    print("\nFace:")
    print(f"  Used: {hub.stats['face_used']}")
    print(f"  Skipped (small): {hub.stats['face_skipped_small']}")
    print(f"  Skipped (blur): {hub.stats['face_skipped_blur']}")

    print("\nBehavior:")
    print(f"  Latest prediction: {behavior_latest['label']}")
    print(f"  Latest confidence: {behavior_latest['confidence']:.3f}")

    print("\nFusion log:")
    print(f"  {hub._log_path}")

    print("\n========== TEST FINISHED ==========")


if __name__ == "__main__":
    main()
