#!/usr/bin/env python3
"""Measure how accurate the fusion really is, from recorded sessions, and (optionally) calibrate its certainty score.

    python tools/evaluate_fusion.py --log logs/fusion_log.jsonl --gt ground_truth.csv [--grid] [--write-calibration PATH]

ground_truth.csv  (header required):   start,end,label[,context_start]
    start/end = epoch seconds, or seconds since the first log line (numbers < 1e8); label = anger|fear|happy|neutral|sadness|surprise
    context_start (optional) = when the acting began; readings from context_start..end are what the engine may use for that segment

What it reports, for face-only / voice-only / FUSED / FUSED+behaviour (same recordings, same replay):
  * accuracy WHEN IT ANSWERS, coverage (share of moments with an answer), macro-F1, wrong-answer rate
  * 95% confidence intervals by BLOCK BOOTSTRAP OVER SEGMENTS (ticks inside one acted segment are not independent,
    so resampling ticks would give falsely narrow intervals)
  * for the fused output: a reliability table (certainty bin -> measured accuracy), ECE, and accuracy-vs-coverage
  * --write-calibration: saves the reliability table as fusion_calibration.json; the app then shows
    'measured accuracy at this certainty ~X%' next to every fused decision.  Refuses with fewer than --min-segments segments.
  * --grid: replays the same readings with other weights/gates/half-lives.  Tune on some sessions, report on OTHER sessions.
"""
import argparse, csv, itertools, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
for cand in (os.path.join(HERE, "..", "app_drop_in"), os.path.join(HERE, "..")):
    if os.path.isdir(os.path.join(cand, "fusion")):
        sys.path.insert(0, cand); break
from fusion.engine import FusionEngine, Observation
from fusion import labels as L

EDGES = (0.55, 0.65, 0.75, 0.85, 1.0001)


def load_obs(path):
    obs = []
    for line in open(path, encoding="utf-8"):
        d = json.loads(line)
        if d.get("type") != "obs":
            continue
        p = np.zeros(L.N, np.float32); cov = np.zeros(L.N, bool)
        for k, v in d["probs"].items():
            p[L.IDX[k]] = v; cov[L.IDX[k]] = True
        obs.append(Observation(d["mod"], d["t"], p, cov, distress_boost=d.get("boost", 0.0), alert=d.get("alert", 0.0)))
    return sorted(obs, key=lambda o: o.t)


def load_gt(path, t0):
    segs = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        a, b = float(r["start"]), float(r["end"])
        if a < 1e8:
            a, b = a + t0, b + t0
        ctx = float(r["context_start"]) if r.get("context_start") else a
        if r.get("context_start") and ctx < 1e8:
            ctx += t0
        segs.append((a, b, L.canon(r["label"]), ctx))
    return segs


def gt_at(segs, t):
    for i, (a, b, lab, _ctx) in enumerate(segs):
        if a <= t <= b:
            return i, lab
    return None, None


def replay(obs, segs, cfg, step=0.5, continuous=False):
    """-> rows (segment index, truth, prediction or None, certainty).

    Default: every ground-truth segment is replayed by a FRESH engine that sees only readings from its own context window
    (context_start .. end), and only ticks inside [start, end] are scored. Acted segments follow each other closely, so a
    continuous engine would carry one segment's voice reading into the next and punish/flatter the fusion unfairly.
    --continuous keeps one engine over the whole log (use it for natural, unscripted sessions)."""
    fresh = lambda o: Observation(o.modality, o.t, o.probs.copy(), o.covered.copy(), o.distress_boost, o.alert)
    rows = []
    if continuous:
        eng = FusionEngine(cfg); pending = sorted((fresh(o) for o in obs), key=lambda o: o.t); i = 0
        t, t_end = min(a for a, _, _, _ in segs), max(b for _, b, _, _ in segs)
        while t <= t_end:
            while i < len(pending) and pending[i].t <= t:
                eng.update(pending[i]); i += 1
            si, g = gt_at(segs, t)
            if g:
                st = eng.fuse(t); rows.append((si, g, st.emotion, st.confidence))
            t += step
        return rows
    for si, (a, b, lab, ctx) in enumerate(segs):
        eng = FusionEngine(cfg)                       # no calibration file: no leakage into the evaluation
        pending = sorted((fresh(o) for o in obs if ctx <= o.t <= b), key=lambda o: o.t); i = 0
        t = a
        while t <= b:
            while i < len(pending) and pending[i].t <= t:
                eng.update(pending[i]); i += 1
            st = eng.fuse(t); rows.append((si, lab, st.emotion, st.confidence))
            t += step
    return rows


def metrics(rows):
    n = len(rows)
    if not n:
        return None
    ans = [(g, p) for _, g, p, _ in rows if p is not None]
    acc = float(np.mean([g == p for g, p in ans])) if ans else float("nan")
    f1s = []
    for c in L.CANON:
        tp = sum(1 for g, p in ans if g == c and p == c); fp = sum(1 for g, p in ans if g != c and p == c)
        fn = sum(1 for g, p in ans if g == c and p != c)
        if tp + fn:
            f1s.append(2 * tp / max(1, 2 * tp + fp + fn))
    return {"coverage": len(ans) / n, "acc": acc, "wrong": 1 - acc if ans else float("nan"),
            "f1": float(np.mean(f1s)) if f1s else float("nan"), "ticks": n}


def block_bootstrap(rows, n_boot=500, seed=0):
    """95% CI for coverage / accuracy-when-answering / macro-F1, resampling whole segments."""
    by = {}
    for r in rows:
        by.setdefault(r[0], []).append(r)
    keys = list(by)
    rng = np.random.default_rng(seed)
    out = {"coverage": [], "acc": [], "f1": []}
    for _ in range(n_boot):
        pick = rng.choice(len(keys), len(keys), replace=True)
        m = metrics([r for k in pick for r in by[keys[k]]])
        for k in out:
            if m and not np.isnan(m[k]):
                out[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v else (float("nan"),) * 2 for k, v in out.items()}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - h), float(c + h))


def pav(acc, w):
    """Pool-adjacent-violators: the smallest change that makes accuracy non-decreasing with certainty."""
    blocks = [[a, ww, 1] for a, ww in zip(acc, w)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            a1, w1, c1 = blocks[i]; a2, w2, c2 = blocks[i + 1]
            blocks[i:i + 2] = [[(a1 * w1 + a2 * w2) / (w1 + w2), w1 + w2, c1 + c2]]
            i = max(i - 1, 0)
        else:
            i += 1
    out = []
    for a, _, c in blocks:
        out += [a] * c
    return out


def calibration_table(rows, edges=EDGES):
    ans = [(c, g == p) for _, g, p, c in rows if p is not None]
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = [(c, ok) for c, ok in ans if lo <= c < hi]
        n = len(sel); k = sum(ok for _, ok in sel)
        bins.append({"lo": lo, "hi": hi, "n": n, "correct": k, "acc": (k / n) if n else None,
                     "mean_certainty": float(np.mean([c for c, _ in sel])) if n else None,
                     "wilson95": wilson(k, n)})
    ok_b = [b for b in bins if b["n"] > 0]
    iso = pav([b["acc"] for b in ok_b], [b["n"] for b in ok_b]) if ok_b else []
    for b, v in zip(ok_b, iso):
        b["acc_iso"] = float(v)
    for b in bins:
        b.setdefault("acc_iso", None)
    N = sum(b["n"] for b in ok_b)
    ece = sum(b["n"] / N * abs(b["acc"] - b["mean_certainty"]) for b in ok_b) / 1.0 if N else float("nan")
    return bins, ece


def fmt(name, m, ci):
    print(f"{name:20s} coverage {m['coverage']:.2f} [{ci['coverage'][0]:.2f}-{ci['coverage'][1]:.2f}] | "
          f"accuracy-when-answering {m['acc']:.3f} [{ci['acc'][0]:.3f}-{ci['acc'][1]:.3f}] | "
          f"macroF1 {m['f1']:.3f} [{ci['f1'][0]:.3f}-{ci['f1'][1]:.3f}] | ticks {m['ticks']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True); ap.add_argument("--gt", required=True, nargs="+")
    ap.add_argument("--config", default=None); ap.add_argument("--grid", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=500)
    ap.add_argument("--continuous", action="store_true", help="one engine over the whole log (natural sessions) instead of one per segment")
    ap.add_argument("--write-calibration", default=None); ap.add_argument("--min-segments", type=int, default=20)
    a = ap.parse_args()
    cfgp = a.config or next(p for p in [os.path.join(HERE, "..", "app_drop_in", "fusion", "fusion_config.json"),
                                        os.path.join(HERE, "..", "fusion", "fusion_config.json")] if os.path.exists(p))
    cfg = json.load(open(cfgp))
    obs = load_obs(a.log)
    if not obs:
        sys.exit("no observations in log")
    segs = [g for f in a.gt for g in load_gt(f, obs[0].t)]

    def only(mods):
        c = json.loads(json.dumps(cfg))
        for m in c["modalities"]:
            c["modalities"][m]["enabled"] = m in mods
        return c
    print(f"{len(obs)} observations, {len(segs)} ground-truth segments (intervals: 95%, block bootstrap over segments)\n")
    fused_rows = None
    for name, mods in [("face only", {"face"}), ("voice only", {"voice"}), ("FUSED (face+voice)", {"face", "voice"}),
                       ("FUSED +behaviour", {"face", "voice", "behavior"})]:
        if "behavior" in mods and not any(o.modality == "behavior" for o in obs):
            continue
        rows = replay([o for o in obs if o.modality in mods], segs, only(mods), continuous=a.continuous)
        m = metrics(rows)
        if m:
            fmt(name, m, block_bootstrap(rows, a.bootstrap))
            if mods == {"face", "voice"}:
                fused_rows = rows
    if fused_rows:
        bins, ece = calibration_table(fused_rows)
        print("\nFUSED certainty -> measured accuracy (reliability table; ticks inside a segment are correlated, so the")
        print("Wilson intervals are optimistic - the bootstrap above is the honest one)")
        for b in bins:
            if b["n"]:
                print(f"  certainty {b['lo']:.2f}-{min(b['hi'], 1.0):.2f}: n={b['n']:5d}  accuracy {b['acc']:.3f}  "
                      f"[{b['wilson95'][0]:.2f}-{b['wilson95'][1]:.2f}]  mean certainty {b['mean_certainty']:.3f}"
                      f"  (smoothed {b['acc_iso']:.3f})")
        print(f"  ECE (|measured accuracy - stated certainty|, weighted): {ece:.3f}   (0 = certainty is perfectly honest)")
        print("\n  accuracy vs coverage if the certainty gate were raised:")
        for gate in (0.55, 0.65, 0.75, 0.85):
            r2 = [(s, g, p if (p is not None and c >= gate) else None, c) for s, g, p, c in fused_rows]
            m2 = metrics(r2)
            print(f"    gate {gate:.2f}: coverage {m2['coverage']:.2f}  accuracy-when-answering {m2['acc']:.3f}")
        if a.write_calibration:
            nseg = len({r[0] for r in fused_rows})
            if nseg < a.min_segments:
                print(f"\nNOT writing calibration: only {nseg} segments (< --min-segments {a.min_segments}). "
                      "A calibration from so little data would claim precision we do not have.")
            else:
                json.dump({"created": time.strftime("%Y-%m-%d %H:%M"), "segments": nseg,
                           "ticks_answered": sum(b["n"] for b in bins), "ece": ece, "min_bin_n": 20,
                           "note": "measured on acted/recorded sessions of the listed segments; not clinical validity",
                           "bins": [{k: v for k, v in b.items() if k != "wilson95"} for b in bins]},
                          open(a.write_calibration, "w"), indent=2)
                print(f"\ncalibration written to {a.write_calibration} (copy it next to fusion_config.json)")
    if a.grid:
        print("\ngrid search (fused, coverage >= 0.5, ranked by macro-F1) ...")
        res = []
        for wf, wv, hl, gate in itertools.product([0.3, 0.65, 1.0], [0.5, 0.85, 1.2], [2.0, 3.0, 5.0], [0.45, 0.55, 0.65]):
            c = json.loads(json.dumps(only({"face", "voice"})))
            c["modalities"]["face"].update(weight=wf, half_life_s=hl, gate=gate)
            c["modalities"]["voice"].update(weight=wv, gate=gate)
            m = metrics(replay([o for o in obs if o.modality in ("face", "voice")], segs, c, continuous=a.continuous))
            if m and m["coverage"] >= 0.5:
                res.append((m["f1"], m["coverage"], wf, wv, hl, gate))
        for r in sorted(res, reverse=True)[:8]:
            print(f"macroF1 {r[0]:.3f} cov {r[1]:.2f} | face_w {r[2]} voice_w {r[3]} half_life_face {r[4]} gate {r[5]}")


if __name__ == "__main__":
    main()
