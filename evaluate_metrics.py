"""
Compare frame-by-frame (baseline) and tracking + voting (improved) against ground truth.

Run ppe_monitor.py on each video first (it writes results_monitor/frames_<video>.csv), then:
    python evaluate_metrics.py

Ground truth (GT) is set per video below. Positive class = NO HELMET (a violation the system should alarm).
Every tracked worker in every frame is one sample. A prediction counts as positive only when the
method shows NO HELMET for that worker in that frame; "checking" / "head not visible" are negatives
(no alarm is raised).
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RESULTS = Path("results_monitor")
OUT = Path("results_eval")

# GT segments: (start_s, end_s, label). "ignore" = transition frames left out of scoring.
GROUND_TRUTH = {
    "site_rooftop_crew": {
        "desc": "Rooftop rebar crew, everyone wears a hard hat (every NO HELMET alarm is a false alarm)",
        "segments": [(0, 1e9, "ok")],
    },
    "site_workers_walking": {
        "desc": "All workers wear helmets (every NO HELMET alarm is a false alarm)",
        "segments": [(0, 1e9, "ok")],
    },
    "hq_ppe1": {
        "desc": "One worker: helmet on until ~5.8 s, removes it, no helmet from 6.0 s",
        "segments": [(0, 5.6, "ok"), (5.6, 6.0, "ignore"), (6.0, 1e9, "violation")],
    },
}

# Detector quality of the original model (from the original repo's results/results.csv, epoch 100).
# Our method does not change the detector, so these numbers are the same for both methods.
MODEL_METRICS = {"precision": 0.900, "recall": 0.731, "mAP50": 0.809, "mAP50-95": 0.507}


def gt_label(segments, t):
    for a, b, lab in segments:
        if a <= t < b:
            return lab
    return "ignore"


def scores(y_true, y_pred):
    y_true, y_pred = np.array(y_true, bool), np.array(y_pred, bool)
    tp = int((y_true & y_pred).sum())
    tn = int((~y_true & ~y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum())
    n = tp + tn + fp + fn
    # undefined values (e.g. a video with no violations at all) are None -> shown as N/A
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = (2 * prec * rec / (prec + rec) if prec + rec else 0.0) if prec is not None and rec is not None else None
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "samples": n,
            "accuracy": (tp + tn) / n if n else 0.0, "precision": prec, "recall": rec, "f1": f1,
            "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0}


def alarm_events(rows, key, fps):
    """Alarm events = consecutive NO HELMET frames of one worker. Returns (false events, true events)."""
    by_id = {}
    for r in rows:
        by_id.setdefault(r["worker_id"], []).append(r)
    false_ev = true_ev = 0
    for seq in by_id.values():
        run = []
        for r in seq + [None]:
            if r is not None and r[key] == "violation":
                run.append(r)
                continue
            if run:
                if any(x["gt"] == "violation" for x in run):
                    true_ev += 1
                else:
                    false_ev += 1
                run = []
    return false_ev, true_ev


def main():
    OUT.mkdir(exist_ok=True)
    table, all_rows = {}, []
    for video, gt in GROUND_TRUTH.items():
        path = RESULTS / f"frames_{video}.csv"
        if not path.exists():
            print(f"skip {video}: run  python ppe_monitor.py --video source_files/{video}.mp4  first")
            continue
        rows = list(csv.DictReader(open(path, encoding="utf-8")))
        for r in rows:
            r["gt"] = gt_label(gt["segments"], float(r["time_s"]))
        rows = [r for r in rows if r["gt"] != "ignore"]
        all_rows += rows
        table[video] = evaluate_rows(rows)
    if not all_rows:
        return
    table["ALL"] = evaluate_rows(all_rows)

    with open(OUT / "metrics.json", "w", encoding="utf-8") as fp:
        json.dump({"model_detector_metrics": MODEL_METRICS, "per_video": table}, fp, indent=2, ensure_ascii=False)
    write_csv(table)
    plot_confusion(table["ALL"])
    plot_bars(table)
    print_table(table)


def evaluate_rows(rows):
    y = [r["gt"] == "violation" for r in rows]
    res = {}
    for name, key in (("baseline", "raw"), ("improved", "improved")):
        m = scores(y, [r[key] == "violation" for r in rows])
        m["false_alarm_events"], m["true_alarm_events"] = alarm_events(rows, key, 30)
        res[name] = m
    return res


def write_csv(table):
    keys = ["samples", "TP", "FP", "FN", "TN", "accuracy", "precision", "recall", "f1",
            "false_positive_rate", "false_alarm_events", "true_alarm_events"]
    with open(OUT / "metrics_table.csv", "w", newline="", encoding="utf-8-sig") as fp:
        wr = csv.writer(fp)
        wr.writerow(["video", "method"] + keys)
        for video, res in table.items():
            for method, m in res.items():
                wr.writerow([video, method] + [fmt(m[k], 4) for k in keys])


def plot_confusion(res):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, (name, title) in zip(axes, (("baseline", "Baseline (frame-by-frame)"),
                                        ("improved", "Improved (tracking + voting)"))):
        m = res[name]
        cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=15,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["pred: HELMET ON", "pred: NO HELMET"])
        ax.set_yticks([0, 1], ["true: HELMET ON", "true: NO HELMET"])
        ax.set_title(f"{title}\nF1 = {m['f1']:.3f}   FP = {m['FP']}")
    fig.suptitle("Confusion matrix (worker x frame, all test videos)")
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix.png", dpi=140)
    plt.close(fig)


def plot_bars(table):
    res = table["ALL"]
    labels = ["Accuracy", "Precision", "Recall", "F1-score"]
    keys = ["accuracy", "precision", "recall", "f1"]
    x = np.arange(len(labels))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [3, 2]})
    for i, (name, col) in enumerate((("baseline", "#93c5fd"), ("improved", "#2563eb"))):
        vals = [res[name][k] for k in keys]
        bars = ax1.bar(x + (i - 0.5) * 0.36, vals, 0.36, color=col, label=name)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    ax1.set_xticks(x, labels)
    ax1.set_ylim(0, 1.12)
    ax1.set_title("Classification metrics (NO HELMET = positive)")
    ax1.legend(loc="lower right")

    labels2 = ["False-positive\nframes", "False alarm\nevents"]
    b_vals = [res["baseline"]["FP"], res["baseline"]["false_alarm_events"]]
    i_vals = [res["improved"]["FP"], res["improved"]["false_alarm_events"]]
    x2 = np.arange(2)
    for vals, off, col, name in ((b_vals, -0.18, "#fca5a5", "baseline"), (i_vals, 0.18, "#dc2626", "improved")):
        bars = ax2.bar(x2 + off, vals, 0.36, color=col, label=name)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + max(b_vals) * 0.02, str(v), ha="center", fontsize=9)
    ax2.set_xticks(x2, labels2)
    ax2.set_title("False positives (lower is better)")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(OUT / "metrics_comparison.png", dpi=140)
    plt.close(fig)


def fmt(v, nd=3):
    if v is None:
        return "N/A"
    return round(v, nd) if isinstance(v, float) else v


def print_table(table):
    print(f"\n{'video':22}{'method':10}{'Acc':>7}{'Prec':>7}{'Rec':>7}{'F1':>7}{'FP':>6}{'FN':>6}{'false alarms':>14}")
    for video, res in table.items():
        for name, m in res.items():
            cells = "".join(f"{str(fmt(m[k])):>7}" for k in ("accuracy", "precision", "recall", "f1"))
            print(f"{video:22}{name:10}{cells}{m['FP']:6d}{m['FN']:6d}{m['false_alarm_events']:14d}")
    print(f"\nDetector (unchanged for both): mAP50 {MODEL_METRICS['mAP50']}, mAP50-95 {MODEL_METRICS['mAP50-95']}")
    print(f"Saved: {OUT.resolve()}")


# ----------------------------------------------------------------------------- ablation
# Re-run only the decision step on the saved raw detections, adding one idea at a time.
ABLATION_STEPS = [
    ("1. Baseline (frame-by-frame)", dict()),
    ("2. + Tracking (keep last state per worker)", dict(track=True)),
    ("3. + Majority vote (15 frames)", dict(track=True, vote=True)),
    ("4. + Hysteresis (0.7 / 0.3)", dict(track=True, vote=True, hyst=True)),
    ("5. + Confidence weighting", dict(track=True, vote=True, hyst=True, weight=True)),
    ("6. + New-track check (1 s) = final", dict(track=True, vote=True, hyst=True, weight=True, age=True)),
]


def decide(seq, fps, track=False, vote=False, hyst=False, weight=False, age=False,
           window=15, min_votes=5):
    """seq: list of (raw label or None, conf) for one worker. Returns predicted labels."""
    out, hist, state = [], [], None
    for n, (lab, conf) in enumerate(seq, 1):
        if not track:  # baseline: only what this frame says
            out.append(lab)
            continue
        if lab is not None:
            hist = (hist + [(lab, conf if weight else 1.0)])[-window:] if vote else [(lab, 1.0)]
        if not vote:
            state = hist[-1][0] if hist else state
        elif len(hist) >= min_votes and (not age or n >= round(fps)):
            share = sum(c for l, c in hist if l == "violation") / max(sum(c for _, c in hist), 1e-9)
            if hyst:
                state = "violation" if share >= 0.7 else "ok" if share <= 0.3 else state
            else:
                state = "violation" if share > 0.5 else "ok"
        out.append(state)
    return out


def run_ablation():
    data = []  # (gt rows grouped per worker, fps)
    for video, gt in GROUND_TRUTH.items():
        path = RESULTS / f"frames_{video}.csv"
        if not path.exists():
            continue
        rows = list(csv.DictReader(open(path, encoding="utf-8")))
        times = sorted({float(r["time_s"]) for r in rows})
        fps = 1 / np.median(np.diff(times)) if len(times) > 1 else 30
        by_id = {}
        for r in rows:
            by_id.setdefault(r["worker_id"], []).append(r)
        data.append((by_id, gt, fps))
    if not data:
        return
    table = []
    for name, opts in ABLATION_STEPS:
        y, yhat, ev_rows = [], [], []
        for by_id, gt, fps in data:
            for wid, seq in by_id.items():
                pred = decide([(r["raw"] or None, float(r["raw_conf"])) for r in seq], fps, **opts)
                for r, p in zip(seq, pred):
                    g = gt_label(gt["segments"], float(r["time_s"]))
                    if g == "ignore":
                        continue
                    y.append(g == "violation")
                    yhat.append(p == "violation")
                    ev_rows.append({"worker_id": f"{id(by_id)}-{wid}", "gt": g, "p": p or ""})
        m = scores(y, yhat)
        m["false_alarm_events"], _ = alarm_events(ev_rows, "p", 30)
        m["step"] = name
        table.append(m)

    with open(OUT / "ablation.csv", "w", newline="", encoding="utf-8-sig") as fp:
        wr = csv.writer(fp)
        wr.writerow(["step", "FP", "FN", "precision", "recall", "f1", "false_alarm_events"])
        for m in table:
            wr.writerow([m["step"], m["FP"], m["FN"], fmt(m["precision"], 4), fmt(m["recall"], 4),
                         fmt(m["f1"], 4), m["false_alarm_events"]])

    fig, ax1 = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(table))
    bars = ax1.bar(x, [m["FP"] for m in table], 0.55, color="#fca5a5", label="False-positive frames")
    for b, m in zip(bars, table):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, str(m["FP"]), ha="center", fontsize=9)
    ax1.set_ylabel("false-positive frames")
    ax2 = ax1.twinx()
    ax2.plot(x, [m["f1"] or 0 for m in table], "o-", color="#2563eb", lw=2, label="F1-score")
    for xi, m in zip(x, table):
        ax2.text(xi + 0.08, (m["f1"] or 0) - 0.035, f"{m['f1']:.3f}", ha="left", color="#1d4ed8", fontsize=9,
                 fontweight="bold")
    ax2.set_ylim(0.6, 1.05)
    ax2.set_ylabel("F1-score")
    ax1.set_xticks(x, [m["step"].split(" ", 1)[1].replace(" (", "\n(") for m in table], fontsize=8)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="center right")
    ax1.set_title("Ablation: adding one idea at a time")
    fig.tight_layout()
    fig.savefig(OUT / "ablation.png", dpi=140)
    plt.close(fig)

    print(f"\n{'ablation step':46}{'FP':>5}{'FN':>5}{'Prec':>7}{'Rec':>7}{'F1':>7}{'false alarms':>14}")
    for m in table:
        cells = "".join(f"{str(fmt(m[k])):>7}" for k in ("precision", "recall", "f1"))
        print(f"{m['step']:46}{m['FP']:5d}{m['FN']:5d}{cells}{m['false_alarm_events']:14d}")


if __name__ == "__main__":
    main()
    run_ablation()
