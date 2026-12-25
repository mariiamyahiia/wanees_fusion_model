#!/usr/bin/env python3
"""Stand-alone fusion viewer (no Qt app needed).  Camera -> face model; press V to record 4 s of voice -> SER.
    python tools/live_demo.py            Q = quit        V = record 4 s and send to the voice model
Shows each modality's vote, the fused result, and WHY (the same plain-language note the therapist will see).
NOTE: written for webcam + microphone; needs `sounddevice`. Not runnable on a machine without them.
"""
import sys, time, tempfile, wave
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parent.parent if (Path(__file__).resolve().parent.parent / "fusion").exists() else Path.cwd()
sys.path.insert(0, str(ROOT))
from fusion.hub import FusionHub
from vision.face_detector import FaceDetector

hub, det = FusionHub.instance(ROOT), FaceDetector()
print("status:", hub.status)
cap = cv2.VideoCapture(0)
rec_until, rec_buf = 0, None
while True:
    ok, frame = cap.read()
    if not ok:
        break
    now = time.time()
    face = det.get_largest_face(frame)
    if face is not None:
        x, y, w, h = [int(v) for v in face]
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)
        hub.push_face_frame(frame, face, now)
    st, new, dist = hub.tick(now)
    lines = [f"FUSED: {st.emotion or 'uncertain'} {st.confidence:.2f}  distress {st.distress:.2f}  [{st.reason}]"]
    lines += [f"{m}: {v['label']} {v['conf']:.2f}  {v['age_s']}s ago{' (gated)' if v['gated'] else ''}" for m, v in st.votes.items()]
    lines += [f"status: {hub.status['voice'][:60]}"]
    for i, t in enumerate(lines):
        cv2.putText(frame, t, (10, 24 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    if rec_buf is not None and now > rec_until:
        import sounddevice as sd
        sd.wait()
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False); tmp.close()
        with wave.open(tmp.name, "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000); wf.writeframes(rec_buf.tobytes())
        hub.push_voice_wav(tmp.name, lang="en-US"); rec_buf = None
        print("voice clip sent")
    cv2.imshow("WANEES fusion", frame)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        break
    if k == ord("v") and rec_buf is None:
        import sounddevice as sd
        rec_buf = sd.rec(int(4 * 16000), samplerate=16000, channels=1, dtype="int16"); rec_until = now + 4.0
        print("recording 4 s ...")
cap.release(); cv2.destroyAllWindows()
