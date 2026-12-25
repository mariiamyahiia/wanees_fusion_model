#!/usr/bin/env python3
"""Measure the FUSED model on its own - accuracy, coverage, macro-F1, certainty honesty - without the app.

Two ways to feed it (probabilities come from tools/extract_probs.py, run once per channel on its labelled TEST split):

 A) VIRTUAL PAIRS (works today, from the unimodal test sets you already have)
      python tools/evaluate_bundle.py --face face_test.npz --voice voice_test.npz [--behavior behavior_test.npz]
    Builds 'virtual moments' by pairing a face sample and a voice sample of the SAME emotion, fuses them with the real rule and compares
    face-only / voice-only / fused on identical moments. Source samples are resampled in the bootstrap, so the intervals include the
    finite size of BOTH test sets.  ASSUMPTION: the two channels err independently given the emotion. Real errors are correlated
    (one atypical expresser fools both), so treat this as an UPPER estimate of the real fused accuracy.

 B) REAL PAIRS (the number you can quote)
      python tools/evaluate_bundle.py --paired paired.npz [--write-calibration fusion/fusion_calibration.json]
    paired.npz: face_probs (N,6), voice_probs (N,6, NaN row = no voice), labels (N,), optional voice_covered (6,). Made by
    tools/extract_paired.py or from tools/record_session.py recordings.

Outputs: EVALUATION.md + evaluation_report.json (and, with --update-model-card, the metrics block of MODEL_CARD.md).
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / "fusion").exists() else Path.cwd()
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
from fusion.model import WaneesFusionModel, behavior_scores
from fusion import labels as L
from evaluate_fusion import calibration_table, wilson, pav

EDGES = (0.55, 0.65, 0.75, 0.85, 1.0001)


def load(path):
    d = np.load(path, allow_pickle=True)
    return d["probs"].astype(np.float32), np.array([L.canon(x) for x in d["labels"]]), (d["covered"].astype(bool) if "covered" in d else np.ones(L.N, bool))


def run(model, truth, face=None, voice=None, vcov=None):
    """-> rows (truth, pred or None, certainty, evidence)"""
    rows = []
    for i, t in enumerate(truth):
        f = None if face is None or np.isnan(face[i]).any() else (face[i], np.ones(L.N, bool))
        v = None if voice is None or np.isnan(voice[i]).any() else (voice[i], vcov)
        r = model.fuse_probs(face=f, voice=v)
        rows.append((t, r.emotion, r.certainty, r.evidence))
    return rows


def metrics(rows):
    n = len(rows)
    ans = [(t, p) for t, p, _, _ in rows if p is not None]
    acc = float(np.mean([t == p for t, p in ans])) if ans else float("nan")
    f1 = []
    for c in L.CANON:
        tp = sum(1 for t, p in ans if t == c and p == c); fp = sum(1 for t, p in ans if t != c and p == c)
        fn = sum(1 for t, p in ans if t == c and p != c)
        if tp + fn: f1.append(2 * tp / max(1, 2 * tp + fp + fn))
    return {"n": n, "coverage": len(ans) / n if n else float("nan"), "acc": acc, "f1": float(np.mean(f1)) if f1 else float("nan")}


def make_pairs(rng, f_idx, v_idx, classes, n):
    per = max(1, n // len(classes))
    fi, vi, ys = [], [], []
    for c in classes:
        fi += list(rng.choice(f_idx[c], per)); vi += list(rng.choice(v_idx[c], per)); ys += [c] * per
    return np.array(fi), np.array(vi), np.array(ys)


def ci(vals):
    v = [x for x in vals if not np.isnan(x)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v else (float("nan"),) * 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--face"); ap.add_argument("--voice"); ap.add_argument("--behavior"); ap.add_argument("--paired")
    ap.add_argument("--pairs", type=int, default=3000); ap.add_argument("--boot", type=int, default=100)
    ap.add_argument("--out", default="."); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--write-calibration", default=None); ap.add_argument("--update-model-card", action="store_true")
    a = ap.parse_args()
    model = WaneesFusionModel.load(ROOT, calibration=False)           # evaluation never sees a calibration file: no leakage
    rng = np.random.default_rng(a.seed); report = {"created": time.strftime("%Y-%m-%d %H:%M"), "bundle_version": "1.0.0"}
    md = [f"# Evaluation of the fused model ({report['created']})\n"]

    if a.paired:
        d = np.load(a.paired, allow_pickle=True)
        fp, vp, y = d["face_probs"], d["voice_probs"], np.array([L.canon(x) for x in d["labels"]])
        vcov = d["voice_covered"].astype(bool) if "voice_covered" in d else np.array([c != "surprise" for c in L.CANON])
        mode = "REAL PAIRS"; N = len(y)
        res = {"face only": run(model, y, face=fp), "voice only": run(model, y, voice=vp, vcov=vcov), "FUSED": run(model, y, face=fp, voice=vp, vcov=vcov)}
        # bootstrap over real samples
        boots = {k: {"cov": [], "acc": [], "f1": []} for k in res}
        for _ in range(a.boot):
            idx = rng.integers(0, N, N)
            for k, rows in res.items():
                m = metrics([rows[i] for i in idx]); boots[k]["cov"].append(m["coverage"]); boots[k]["acc"].append(m["acc"]); boots[k]["f1"].append(m["f1"])
        fused_rows = res["FUSED"]
        note = f"{N} real paired moments, bootstrap over moments ({a.boot} resamples)."
    else:
        if not (a.face and a.voice):
            sys.exit("give --face and --voice (virtual pairs) or --paired")
        Pf, yf, _ = load(a.face); Pv, yv, vcov = load(a.voice)
        both = [c for c in L.CANON if (yf == c).any() and (yv == c).any() and vcov[L.IDX[c]]]
        only_face = [c for c in L.CANON if (yf == c).any() and c not in both]
        mode = "VIRTUAL PAIRS (channels assumed to err independently)"
        fidx = lambda y, cs: {c: np.where(y == c)[0] for c in cs}
        def evaluate(rng, Pf, yf, Pv, yv, n):
            fi, vi, ys = make_pairs(rng, fidx(yf, both), fidx(yv, both), both, n)
            return {"face only": run(model, ys, face=Pf[fi]), "voice only": run(model, ys, voice=Pv[vi], vcov=vcov),
                    "FUSED": run(model, ys, face=Pf[fi], voice=Pv[vi], vcov=vcov)}
        res = evaluate(rng, Pf, yf, Pv, yv, a.pairs); fused_rows = res["FUSED"]
        boots = {k: {"cov": [], "acc": [], "f1": []} for k in res}
        for _ in range(a.boot):                                           # resample the SOURCE test sets, stratified by class
            rf = np.concatenate([rng.choice(np.where(yf == c)[0], (yf == c).sum()) for c in L.CANON if (yf == c).any()])
            rv = np.concatenate([rng.choice(np.where(yv == c)[0], (yv == c).sum()) for c in L.CANON if (yv == c).any()])
            r2 = evaluate(rng, Pf[rf], yf[rf], Pv[rv], yv[rv], 600)
            for k, rows in r2.items():
                m = metrics(rows); boots[k]["cov"].append(m["coverage"]); boots[k]["acc"].append(m["acc"]); boots[k]["f1"].append(m["f1"])
        note = (f"classes with both channels: {both}; face-only classes (no voice samples): {only_face}; "
                f"{len(yf)} face and {len(yv)} voice test items; {a.pairs} virtual pairs; source samples resampled {a.boot}x.")
        if only_face:
            fo = run(model, yf[np.isin(yf, only_face)], face=Pf[np.isin(yf, only_face)])
            report["face_only_classes"] = {"classes": only_face, **metrics(fo)}
        # conflict behaviour: face says one class, voice another
        conf_rows = []
        for _ in range(1500):
            c1, c2 = rng.choice(both, 2, replace=False)
            r = model.fuse_probs(face=(Pf[rng.choice(np.where(yf == c1)[0])], np.ones(L.N, bool)), voice=(Pv[rng.choice(np.where(yv == c2)[0])], vcov))
            conf_rows.append((c1, c2, r.emotion))
        n_c = len(conf_rows); report["conflict"] = {"n": n_c, "abstain": sum(1 for *_, e in conf_rows if e is None) / n_c,
                                                    "face_wins": sum(1 for f, v, e in conf_rows if e == f) / n_c,
                                                    "voice_wins": sum(1 for f, v, e in conf_rows if e == v) / n_c}

    md.append(f"**Mode: {mode}.** {note}\n")
    if mode.startswith("VIRTUAL"):
        md.append("> These moments are built by pairing two separate test sets. That assumes the face and voice channels make independent "
                  "errors. In real use their errors are correlated, so the real fused accuracy is likely LOWER than shown here. "
                  "Use `--paired` with real recordings for a number you can quote.\n")
    md.append("## Accuracy on identical moments (95% intervals)\n")
    md.append("| channel | coverage (share answered) | accuracy when answering | macro-F1 |\n|---|---|---|---|")
    report["scenarios"] = {}
    for k, rows in res.items():
        m = metrics(rows); c_c, c_a, c_f = ci(boots[k]["cov"]), ci(boots[k]["acc"]), ci(boots[k]["f1"])
        report["scenarios"][k] = {**m, "ci_coverage": c_c, "ci_acc": c_a, "ci_f1": c_f}
        md.append(f"| {k} | {m['coverage']:.3f} [{c_c[0]:.3f}-{c_c[1]:.3f}] | **{m['acc']:.3f}** [{c_a[0]:.3f}-{c_a[1]:.3f}] | {m['f1']:.3f} [{c_f[0]:.3f}-{c_f[1]:.3f}] |")
    bins, ece = calibration_table([(0, t, p, c) for t, p, c, _ in fused_rows], EDGES)
    md.append("\n## Is the fused certainty honest? (reliability table)\n")
    md.append("| certainty | n | measured accuracy | mean certainty | smoothed accuracy |\n|---|---|---|---|---|")
    for b in bins:
        if b["n"]: md.append(f"| {b['lo']:.2f}-{min(b['hi'], 1):.2f} | {b['n']} | {b['acc']:.3f} | {b['mean_certainty']:.3f} | {b['acc_iso']:.3f} |")
    md.append(f"\nECE (average gap between stated certainty and measured accuracy): **{ece:.3f}** (0 = perfectly honest; positive gaps in both directions count).\n")
    ev = {}
    for _, _, _, e in fused_rows: ev[e] = ev.get(e, 0) + 1
    md.append("Evidence levels among all fused moments: " + ", ".join(f"{k} {v}" for k, v in sorted(ev.items())) + "\n")
    md.append("## What happens if the certainty gate is raised\n\n| gate | coverage | accuracy when answering |\n|---|---|---|")
    report["gate_curve"] = []
    for g in (0.55, 0.65, 0.75, 0.85):
        r2 = [(t, p if (p is not None and c >= g) else None, c, e) for t, p, c, e in fused_rows]; m = metrics(r2)
        report["gate_curve"].append({"gate": g, **m}); md.append(f"| {g:.2f} | {m['coverage']:.3f} | {m['acc']:.3f} |")
    report["ece"] = ece; report["reliability_bins"] = [{k: v for k, v in b.items() if k != "wilson95"} for b in bins]
    if "conflict" in report:
        c = report["conflict"]
        md.append(f"\n## When face and voice disagree ({c['n']} conflicting pairs)\n\nThe model abstained in **{c['abstain']:.1%}**, followed the face in {c['face_wins']:.1%} and the voice in {c['voice_wins']:.1%}.\n")

    if a.behavior:
        P, y, _ = load_beh = (lambda d: (d["probs"], np.array(d["labels"]).astype(str), d["classes"]))(np.load(a.behavior, allow_pickle=True))
        classes = list(np.load(a.behavior, allow_pickle=True)["classes"]); pred = np.array(classes)[P.argmax(1)]
        md.append("\n## Behaviour channel (own test set)\n\n| class | precision | recall | n |\n|---|---|---|---|")
        for c in classes:
            tp = int(((pred == c) & (y == c)).sum()); fp = int(((pred == c) & (y != c)).sum()); fn = int(((pred != c) & (y == c)).sum())
            md.append(f"| {c} | {tp / max(1, tp + fp):.3f} | {tp / max(1, tp + fn):.3f} | {int((y == c).sum())} |")
        hb = [i for i, c in enumerate(classes) if "head" in c]
        if hb:
            ph = P[:, hb[0]]; truth = (y == classes[hb[0]])
            md.append("\n**Head-banging alert** (alert score = P(head_banging)): threshold - precision - recall\n")
            report["alert_curve"] = []
            for th in (0.4, 0.5, 0.6, 0.7, 0.8):
                sel = ph >= th; tp = int((sel & truth).sum()); pr = tp / max(1, int(sel.sum())); rc = tp / max(1, int(truth.sum()))
                report["alert_curve"].append({"threshold": th, "precision": pr, "recall": rc}); md.append(f"- {th:.1f}: precision {pr:.2f}, recall {rc:.2f}")

    outdir = Path(a.out); outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "EVALUATION.md").write_text("\n".join(md), encoding="utf-8"); json.dump(report, open(outdir / "evaluation_report.json", "w"), indent=2, default=float)
    print("\n".join(md)); print(f"\nwritten: {outdir / 'EVALUATION.md'} and evaluation_report.json")
    cal = {"created": report["created"], "mode": mode, "ece": ece, "min_bin_n": 20, "segments": int(len(fused_rows)),
           "bins": [{k: v for k, v in b.items() if k != "wilson95"} for b in bins]}
    if a.paired and a.write_calibration:
        cal["note"] = "measured on real paired recordings"; json.dump(cal, open(a.write_calibration, "w"), indent=2, default=float)
        print(f"calibration written to {a.write_calibration}")
    elif not a.paired:
        cal["simulated"] = True; cal["note"] = "SIMULATED from virtual pairs - never load this as a real calibration"
        json.dump(cal, open(outdir / "fusion_calibration_SIMULATED.json", "w"), indent=2, default=float)
    if a.update_model_card:
        mc = ROOT / "MODEL_CARD.md"
        if mc.exists():
            s = mc.read_text(encoding="utf-8"); i, j = s.find("<!-- METRICS:START -->"), s.find("<!-- METRICS:END -->")
            if i >= 0 and j > i:
                block = "<!-- METRICS:START -->\n" + "\n".join(md[1:]) + "\n"
                mc.write_text(s[:i] + block + s[j:], encoding="utf-8"); print("MODEL_CARD.md metrics block updated")

if __name__ == "__main__":
    main()
