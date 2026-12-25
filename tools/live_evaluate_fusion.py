#!/usr/bin/env python3
"""
Live evaluator for Wanees FusionHub.

Run this in a SECOND terminal while Wanees is running:

    python tools/live_evaluate_fusion.py

Commands:
    label sadness 10   Label the PREVIOUS 10 seconds as sadness.
    label happy 5      Label the PREVIOUS 5 seconds as happy.
    stats              Show cumulative session metrics.
    help               Show commands.
    quit               Stop evaluation and save the report.

Only new fused records appended after this evaluator starts are considered.
Ground-truth labels are entered retrospectively using wall-clock time.
"""

import argparse
import json
import sys
import threading
import time
from collections import Counter
from pathlib import Path

EMOTIONS = ("anger", "fear", "happy", "neutral", "sadness", "surprise")


class LiveEvaluator:
    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.lock = threading.RLock()
        self.predictions = []  # {"t": float, "emotion": str|None, "confidence": float, "uncertain": bool}
        self.segments = []     # {"start": float, "end": float, "label": str}
        self.stop_event = threading.Event()
        self.file_position = 0
        self.session_started = time.time()
        self.read_errors = 0

    def start_reader(self):
        if not self.log_path.exists():
            raise FileNotFoundError(
                f"Fusion log not found: {self.log_path}\n"
                "Start Wanees first so FusionHub creates the log."
            )

        # Start at EOF: ignore records from previous sessions.
        with self.log_path.open("r", encoding="utf-8") as f:
            f.seek(0, 2)
            self.file_position = f.tell()

        thread = threading.Thread(target=self._reader_loop, daemon=True)
        thread.start()
        return thread

    def _reader_loop(self):
        while not self.stop_event.is_set():
            try:
                with self.log_path.open("r", encoding="utf-8") as f:
                    f.seek(self.file_position)
                    while True:
                        line_start = f.tell()
                        line = f.readline()
                        if not line:
                            break
                        self.file_position = f.tell()
                        if not line.endswith("\\n"):
                            # A partially written final line will be retried on the next poll.
                            self.file_position = line_start
                            break
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError:
                            self.read_errors += 1
                            continue

                        if record.get("type") != "fused":
                            continue
                        try:
                            timestamp = float(record["t"])
                        except (KeyError, TypeError, ValueError):
                            continue

                        emotion = record.get("emotion")
                        if not isinstance(emotion, str) or emotion.lower() in ("", "none", "null"):
                            emotion = None
                        else:
                            emotion = emotion.lower().strip()

                        try:
                            confidence = float(record.get("confidence", 0.0) or 0.0)
                        except (TypeError, ValueError):
                            confidence = 0.0

                        prediction = {
                            "t": timestamp,
                            "emotion": emotion,
                            "confidence": confidence,
                            "uncertain": bool(record.get("uncertain", False)),
                        }
                        with self.lock:
                            self.predictions.append(prediction)
            except OSError:
                self.read_errors += 1

            self.stop_event.wait(0.2)

    def add_label(self, emotion: str, duration: float):
        now = time.time()
        start = now - duration
        with self.lock:
            # Prevent overlapping ground-truth segments. Overlaps would count
            # the same prediction more than once or assign conflicting labels.
            for seg in self.segments:
                if max(start, seg["start"]) < min(now, seg["end"]):
                    raise ValueError(
                        f"This interval overlaps an existing label "
                        f"({seg['label']} from {seg['start']:.2f} to {seg['end']:.2f}). "
                        "Use non-overlapping label intervals."
                    )

            segment = {"start": start, "end": now, "label": emotion}
            self.segments.append(segment)

            in_segment = [
                p for p in self.predictions
                if start <= p["t"] <= now
            ]

            answered = [p for p in in_segment if p["emotion"] is not None]
            correct = sum(p["emotion"] == emotion for p in answered)
            abstained = len(in_segment) - len(answered)
            segment_accuracy = (100.0 * correct / len(answered)) if answered else None

        return {
            "segment": segment,
            "predictions": len(in_segment),
            "answered": len(answered),
            "correct": correct,
            "abstained": abstained,
            "accuracy": segment_accuracy,
        }

    def metrics(self):
        with self.lock:
            labelled_predictions = []
            for p in self.predictions:
                matching = [
                    s for s in self.segments
                    if s["start"] <= p["t"] <= s["end"]
                ]
                if matching:
                    # Overlaps are rejected at label-entry time.
                    labelled_predictions.append((p, matching[0]["label"]))

            total_in_labelled_time = len(labelled_predictions)
            answered = [(p, label) for p, label in labelled_predictions if p["emotion"] is not None]
            correct = sum(p["emotion"] == label for p, label in answered)
            abstentions = total_in_labelled_time - len(answered)
            accuracy = 100.0 * correct / len(answered) if answered else None
            coverage = 100.0 * len(answered) / total_in_labelled_time if total_in_labelled_time else None
            avg_conf = (
                sum(p["confidence"] for p, _ in answered) / len(answered)
                if answered else None
            )
            per_emotion = Counter(label for _, label in answered)
            return {
                "correct": correct,
                "evaluated": len(answered),
                "abstentions": abstentions,
                "labelled_ticks": total_in_labelled_time,
                "accuracy": accuracy,
                "coverage": coverage,
                "avg_confidence": avg_conf,
                "segments": len(self.segments),
                "per_emotion": per_emotion,
            }

    def print_stats(self):
        m = self.metrics()
        print("\n========== WAN EES LIVE EVALUATION ==========")
        print(f"Session accuracy:       {self._pct(m['accuracy'])}")
        print(f"Correct predictions:    {m['correct']}")
        print(f"Evaluated predictions:  {m['evaluated']}")
        print(f"Abstentions:            {m['abstentions']}")
        print(f"Segments labelled:      {m['segments']}")
        print(f"Prediction coverage:    {self._pct(m['coverage'])}")
        print(f"Average confidence:     {self._pct(m['avg_confidence'] * 100 if m['avg_confidence'] is not None else None)}")
        print("=============================================\n")

    @staticmethod
    def _pct(value):
        return f"{value:.1f}%" if value is not None else "N/A (no labelled predictions)"

    def save_report(self, path: Path):
        m = self.metrics()
        report = {
            "session_started_epoch": self.session_started,
            "session_ended_epoch": time.time(),
            "log_file": str(self.log_path),
            "accuracy_percent": m["accuracy"],
            "correct": m["correct"],
            "evaluated_predictions": m["evaluated"],
            "abstentions": m["abstentions"],
            "labelled_prediction_ticks": m["labelled_ticks"],
            "coverage_percent": m["coverage"],
            "average_fusion_confidence": m["avg_confidence"],
            "segments": self.segments,
            "per_ground_truth_emotion": dict(m["per_emotion"]),
            "note": (
                "Accuracy is correct answered fused predictions divided by all answered "
                "fused predictions inside labelled intervals. Confidence is not accuracy. "
                "Only fused records appended after this evaluator started are considered."
            ),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return path


def main():
    parser = argparse.ArgumentParser(description="Live Wanees fusion accuracy evaluator")
    parser.add_argument("--log", default="logs/fusion_log.jsonl", help="FusionHub JSONL log")
    parser.add_argument("--report", default="logs/live_evaluation_report.json", help="Output report JSON")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    log_path = Path(args.log)
    if not log_path.is_absolute():
        log_path = root / log_path
    report_path = Path(args.report)
    if not report_path.is_absolute():
        report_path = root / report_path

    evaluator = LiveEvaluator(log_path)
    try:
        evaluator.start_reader()
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1

    print("\nWanees live evaluator is monitoring:")
    print(f"  {log_path}")
    print("It starts at the END of the existing log, so old-session predictions are ignored.")
    print("\nEnter a label AFTER the segment has finished.")
    print("Example: label sadness 10  -> labels the previous 10 seconds as sadness.")
    print("Valid emotions:", ", ".join(EMOTIONS))
    print("Commands: label <emotion> <seconds> | stats | help | quit\n")

    try:
        while True:
            try:
                command = input("evaluator> ").strip()
            except EOFError:
                command = "quit"

            if not command:
                continue
            parts = command.split()

            if parts[0].lower() in ("quit", "exit", "q"):
                break
            if parts[0].lower() == "help":
                print("Use: label <anger|fear|happy|neutral|sadness|surprise> <duration_seconds>")
                print("Example: label sadness 10")
                print("Also: stats, quit")
                continue
            if parts[0].lower() == "stats":
                evaluator.print_stats()
                continue
            if parts[0].lower() == "label":
                if len(parts) != 3:
                    print("Usage: label <emotion> <seconds>")
                    continue
                emotion = parts[1].lower()
                if emotion not in EMOTIONS:
                    print("Unknown emotion. Valid:", ", ".join(EMOTIONS))
                    continue
                try:
                    duration = float(parts[2])
                    if duration <= 0:
                        raise ValueError
                    result = evaluator.add_label(emotion, duration)
                except ValueError as exc:
                    print(f"Could not add label: {exc or 'duration must be positive'}")
                    continue

                acc = result["accuracy"]
                acc_text = f"{acc:.1f}%" if acc is not None else "N/A (no answered predictions)"
                print(
                    f"Label saved: {emotion} | {duration:g}s | "
                    f"predictions={result['predictions']} | "
                    f"answered={result['answered']} | "
                    f"correct={result['correct']} | "
                    f"segment accuracy={acc_text}"
                )
                evaluator.print_stats()
                continue

            print("Unknown command. Type 'help' for instructions.")

    except KeyboardInterrupt:
        print("\nStopping evaluator...")

    evaluator.stop_event.set()
    time.sleep(0.25)
    saved = evaluator.save_report(report_path)
    evaluator.print_stats()
    print(f"Evaluation report saved to: {saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
