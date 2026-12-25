#!/usr/bin/env python3
"""Test the REAL behaviour model (best.pt) on video clips - and check the app's pipeline against Jana's reference code.

  python tools/test_behavior.py clip1.mp4 clip2.mp4          # per-clip table
  python tools/test_behavior.py --folder clips/              # clips/<class>/*.mp4  -> accuracy + confusion matrix
  python tools/test_behavior.py --folder clips/ --raw-dir raw/   # raw/ has the ORIGINAL uncropped videos (same file names):
                                                             #   REFERENCE uses Jana's cropped clip, APP crops the raw video itself
                                                             #   (YOLO person box if models/behavior/yolo11n.onnx exists, else face box)
  python tools/test_behavior.py --cam                        # live webcam, crop exactly as in the app
  python tools/test_behavior.py --dry-run clip.mp4           # tooling check with a FAKE model (no torch / best.pt needed)

Two paths are run on every clip and compared:
  REFERENCE = stimming_model.predict_clip()  : Jana's code, uses the whole clip as given (clips must be pre-cropped like training)
  APP       = BehaviorAdapter                : what the app does - time-based 13-frame sampling over 2.4 s windows sliding
              over the clip (every 1 s), square crop, mean of the window probabilities
If APP accuracy is clearly lower than REFERENCE, the app's sampling/crop is the problem, not the model.
Run from the app folder (needs models/behavior/best.pt, config/behavior_labels.json, torch).
"""
import argparse, json, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / "fusion").exists() else Path.cwd()
for _p in (HERE.parent / "app_drop_in", ROOT):                      # works from the kit folder (dry-run) and from the app
    sys.path.insert(0, str(_p)); sys.path.insert(0, str(_p / "third_party"))
from fusion.behavior_adapter import BehaviorAdapter

CLASSES = ["arm_flapping", "hand_action", "head_banging", "spinning", "no_behavior"]
VIDEO = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def make_adapter(dry):
    import cv2  # noqa: F401
    cfgp = next((p for p in (ROOT / "fusion" / "fusion_config.json", HERE.parent / "app_drop_in" / "fusion" / "fusion_config.json") if p.exists()), ROOT / "x")
    cfg = dict(json.load(open(cfgp))["behavior"], stride_s=1.0) if cfgp.exists() else {"stride_s": 1.0}
    pred = None
    if dry:
        rng = np.random.default_rng(0)
        def pred(frames):
            p = rng.dirichlet(np.ones(5)); return dict(zip(CLASSES, map(float, p)))
    a = BehaviorAdapter(ROOT, cfg, predictor=pred)
    if not a.meta_path.exists():                                   # run from the kit before installing: use the example
        a.meta_path = HERE.parent / "config_examples" / "behavior_labels.json"
    if not a.available():
        sys.exit("behaviour model not ready: " + str(a.error))
    return a


def app_pipeline(a, path, detector=None):
    """Slide the app's adapter over a clip, like the camera loop would. -> mean probs dict, number of windows"""
    import cv2
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    a._frames.clear(); a._last_infer = 0.0; a._last_push = 0.0
    outs, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        t = 1000.0 + i / fps; i += 1
        a.push_frame(f, t, detector(f) if detector else None)
        r = a.maybe_infer(t)
        if r:
            outs.append(r[3])
    cap.release()
    if not outs:
        return None, 0
    return {c: float(np.mean([o[c] for o in outs])) for c in outs[0]}, len(outs)


def face_detector():
    try:
        from vision.face_detector import FaceDetector
        d = FaceDetector(); return lambda f: d.get_largest_face(f)
    except Exception:
        return None


def summarise(p):
    k = max(p, key=p.get)
    return k, 1 - p.get("no_behavior", 0.0)


def load_reference(dry):
    if dry:
        return None, None
    from fusion import stimming_model as sm
    return sm, sm.load_model(str(ROOT / "models" / "behavior" / "best.pt"), "cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="*"); ap.add_argument("--folder"); ap.add_argument("--cam", action="store_true")
    ap.add_argument("--raw-dir"); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--tta", action="store_true")
    args = ap.parse_args()
    a = make_adapter(args.dry_run)
    sm, model = load_reference(args.dry_run)

    if args.cam:
        import cv2
        try:
            from vision.face_detector import FaceDetector
            det = FaceDetector()
        except Exception:
            det = None
        cap = cv2.VideoCapture(0); last = "warming up (needs ~2.4 s of video)"
        print("Q to quit")
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            now = time.time(); box = det.get_largest_face(fr) if det else None
            a.push_frame(fr, now, box)
            r = a.maybe_infer(now)
            if r:
                last = f"{r[2]}  stimming {1 - r[3].get('no_behavior', 0):.2f}  alert {r[1]:.2f}"
                print(last)
            if box is not None:
                x, y, w, h = [int(v) for v in box]; cv2.rectangle(fr, (x, y), (x + w, y + h), (0, 200, 0), 2)
            cv2.putText(fr, last, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("behaviour test", fr)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release(); cv2.destroyAllWindows(); return

    items = []                                         # (path, truth or None)
    if args.folder:
        for d in sorted(Path(args.folder).iterdir()):
            if d.is_dir():
                if d.name not in CLASSES:
                    print(f"skipping folder '{d.name}' (not one of {CLASSES})"); continue
                items += [(f, d.name) for f in sorted(d.rglob("*")) if f.suffix.lower() in VIDEO]
    items += [(Path(c), None) for c in args.clips]
    if not items:
        sys.exit("give clips, --folder, or --cam")

    raw_dir = Path(args.raw_dir) if args.raw_dir else None
    fdet = face_detector() if raw_dir else None
    rows = []
    print(f"{'clip':38s} {'truth':13s} {'REFERENCE':22s} {'APP pipeline':22s} agree")
    for path, truth in items:
        ref = None
        if sm is not None:
            r = sm.predict_clip(model, str(path), tta=args.tta); ref = (r["class"], r["stimming_score"])
        src = path
        if raw_dir is not None:
            hits = [q for q in raw_dir.rglob("*") if q.stem == path.stem and q.suffix.lower() in VIDEO]
            if not hits:
                print(f"{path.name[:38]:38s} (no raw video with this name in --raw-dir, skipped)"); continue
            src = hits[0]
        p, n = app_pipeline(a, src, fdet if raw_dir is not None else None)
        app = summarise(p) if p else None
        agree = "" if ref is None or app is None else ("yes" if ref[0] == app[0] else "NO")
        f = lambda v: f"{v[0]} {v[1]:.2f}" if v else "(clip < 2 s)" if p is None else "-"
        print(f"{path.name[:38]:38s} {truth or '-':13s} {f(ref) if ref else '-':22s} {f(app):22s} {agree}"
              + (f"   [box: {a.box_source}]" if raw_dir is not None else ""))
        rows.append((truth, ref[0] if ref else None, app[0] if app else None))

    labelled = [r for r in rows if r[0]]
    if labelled:
        for name, idx in (("REFERENCE (Jana's code)", 1), ("APP pipeline", 2)):
            got = [(r[0], r[idx]) for r in labelled if r[idx]]
            if not got:
                continue
            acc = np.mean([t == p for t, p in got])
            calm = lambda x: x == "no_behavior"
            two = np.mean([calm(t) == calm(p) for t, p in got])
            print(f"\n{name}: 5-class accuracy {acc:.3f} | calm-vs-stimming accuracy {two:.3f} | clips {len(got)}")
            cm = defaultdict(Counter)
            for t, p in got:
                cm[t][p] += 1
            print("  confusion (rows = truth):  " + "  ".join(f"{c[:6]:>6s}" for c in CLASSES))
            for t in CLASSES:
                if t in cm:
                    print(f"  {t:14s}" + "  ".join(f"{cm[t][c]:6d}" for c in CLASSES))


if __name__ == "__main__":
    main()
