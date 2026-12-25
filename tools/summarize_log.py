#!/usr/bin/env python3
"""One-screen health report of logs/fusion_log.jsonl:  python tools/summarize_log.py [logs/fusion_log.jsonl] [--last N]
Answers: which channels delivered readings, how many were used or gated, how confident, what the fusion answered, and WARNINGS
for the patterns that usually mean something is wrong (saturated voice output, face never above the gate, single-channel answers)."""
import json, sys, time
from collections import Counter
path = next((a for a in sys.argv[1:] if not a.startswith("--")), "logs/fusion_log.jsonl")
last = int(sys.argv[sys.argv.index("--last") + 1]) if "--last" in sys.argv else None
rows = []
for line in open(path, encoding="utf-8"):
    try: rows.append(json.loads(line))
    except Exception: pass
if last: rows = rows[-last:]
obs = [r for r in rows if r.get("type") == "obs"]; fused = [r for r in rows if r.get("type") == "fused"]
if not rows: sys.exit("log is empty")
t0, t1 = rows[0].get("t", 0), rows[-1].get("t", 0)
print(f"{path}: {len(rows)} lines, {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t0))} -> {time.strftime('%H:%M:%S', time.localtime(t1))} ({t1 - t0:.0f} s)\n")
warn = []
for mod in ("face", "voice", "behavior"):
    o = [r for r in obs if r["mod"] == mod]
    if not o:
        print(f"{mod:9s}: NO readings"); warn.append(f"{mod}: no readings at all (model missing, switches off, or nothing to analyse)"); continue
    gated = sum(1 for r in o if r["gated"])
    tops = [(max(r["probs"], key=r["probs"].get), max(r["probs"].values())) for r in o if r["probs"]]
    lab = Counter(l for l, _ in tops)
    mx = [c for _, c in tops]
    print(f"{mod:9s}: {len(o)} readings | gated (too unsure) {gated} ({100*gated/len(o):.0f}%) | top labels {dict(lab.most_common(4))}"
          f" | certainty median {sorted(mx)[len(mx)//2]:.2f} max {max(mx):.2f}")
    if mod == "voice":
        sat = sum(1 for c in mx if c >= 0.97)
        if sat: warn.append(f"voice: {sat}/{len(mx)} readings are saturated (>= 0.97) - the head is over-confident; check what audio it heard (noise? the robot's own voice?)")
        print(f"           clip lengths (s): {sorted({r.get('seconds') for r in o if r.get('seconds')})[:8]}")
    if mod == "face" and gated == len(o):
        warn.append("face: every reading was below the 0.55 gate - the face channel never contributed")
if fused:
    ans = [r for r in fused if not r["uncertain"]]
    print(f"\nfused states: {len(fused)} | answered {len(ans)} ({100*len(ans)/len(fused):.0f}%) | reasons {dict(Counter(r['reason'] for r in fused))}")
    print(f"answers: {dict(Counter(r['emotion'] for r in ans))} | evidence {dict(Counter(r.get('evidence') for r in ans))}")
    one = sum(1 for r in ans if r.get("n_channels") == 1)
    if ans and one == len(ans): warn.append("every fused answer came from ONE channel - nothing was cross-checked")
    print(f"max distress score {max((r['distress'] for r in fused), default=0):.2f}")
print("\nWARNINGS:" if warn else "\nno warnings")
for w in warn: print("  -", w)
