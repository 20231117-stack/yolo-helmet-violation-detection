"""
Construction-site helmet monitor: YOLOv8 + multi-object tracking + temporal voting.

Baseline (original repo): every frame is judged on its own, so one worker's status
flickers between "helmet" and "no helmet" and raises many short false alarms.

Improved (this project):
  1. Multi-object tracking (ByteTrack) gives every worker a persistent ID.
  2. Helmet / no-helmet boxes are linked to the head area of that worker.
  3. Confidence-weighted majority vote over the last N frames per worker,
     with hysteresis: a 1-2 frame flicker can't change the worker's status.
  4. Every confirmed violation is logged as one event (ID, start, end, duration)
     with an evidence snapshot.
  5. After the run, the voting window is swept offline to show the trade-off
     between false-alarm reduction and detection delay.

Run:
    python ppe_monitor.py --video source_files/hardhat.mp4 --show
    python ppe_monitor.py --video source_files/hardhat.mp4 --view both   # baseline vs improved
    python ppe_monitor.py --video 0 --show                               # webcam
Quit the window with q / Esc, or press Ctrl+C in the terminal (results are still saved).
"""
import argparse
import csv
import json
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
from ultralytics.utils import ROOT

ON, OFF, CHECK = "ok", "violation", "checking"
RGB = {ON: (34, 197, 94), OFF: (239, 68, 68), CHECK: (245, 158, 11), None: (148, 163, 184)}
BG, PANEL, CARD, MUTED, WHITE = (17, 24, 39), (31, 41, 55), (55, 65, 81), (156, 163, 175), (243, 244, 246)
HIGH, MID, LOW, WAIT = 3, 2, 1, 0
RISK_RGB = {HIGH: (220, 38, 38), MID: (217, 119, 6), LOW: (22, 163, 74), WAIT: (100, 116, 139)}

TEXT = {
    "en": {
        "status": {ON: "HELMET ON", OFF: "NO HELMET", CHECK: "CHECKING", None: "HEAD NOT VISIBLE"},
        "risk": {HIGH: "HIGH", MID: "CAUTION", LOW: "SAFE", WAIT: "CHECKING"},
        "title": "CONSTRUCTION PPE MONITOR  -  Helmet compliance",
        "sub": "YOLOv8 + ByteTrack tracking + {w}-frame weighted voting   |   t = {t}   |   {fps}",
        "base_title": "BASELINE  -  frame-by-frame (original)",
        "base_sub": "status flips {f}   |   alarms {a}   |   t = {t}",
        "site_risk": "SITE RISK", "workers": "WORKERS IN VIEW ({n})",
        "det_conf": "Detection conf.", "vote_conf": "Vote confidence",
        "no_helmet_for": "No helmet for {d:.1f} s", "helmet_kept": "Helmet confirmed",
        "waiting": "Collecting votes...", "more": "+ {n} more",
        "alarms": "Alarms {a}  (frame-by-frame: {b})", "suppressed": "Flickers suppressed: {n}",
        "log": "VIOLATION LOG", "now": "now", "none": "no violations yet",
        "foot_alarm": "NO HELMET  {ids}", "foot_id": "ID {t} (since {s})",
        "foot_ok": "All helmets on", "foot_empty": "No workers",
        "base_alarm": "NO HELMET  {ids}", "base_ok": "No violation",
    },
    "ko": {
        "status": {ON: "착용", OFF: "미착용", CHECK: "확인 중", None: "머리 미검출"},
        "risk": {HIGH: "높음", MID: "주의", LOW: "안전", WAIT: "확인 중"},
        "title": "건설현장 안전모 착용 모니터링",
        "sub": "YOLOv8 + ByteTrack 객체 추적 + {w}프레임 가중 다수결   |   t = {t}   |   {fps}",
        "base_title": "기존 방식  -  프레임 단위 판정 (원본)",
        "base_sub": "상태 깜빡임 {f}회   |   경고 {a}건   |   t = {t}",
        "site_risk": "현장 위험도", "workers": "작업자 현황 ({n}명)",
        "det_conf": "탐지 신뢰도", "vote_conf": "판정 확신도",
        "no_helmet_for": "미착용 {d:.1f}초 지속", "helmet_kept": "안전모 착용 확인",
        "waiting": "판정 데이터 수집 중", "more": "외 {n}명",
        "alarms": "경고 {a}건  (기존 방식 {b}건)", "suppressed": "걸러낸 깜빡임 {n}회",
        "log": "위반 기록", "now": "진행 중", "none": "위반 없음",
        "foot_alarm": "미착용 감지  {ids}", "foot_id": "ID {t} ({s}~)",
        "foot_ok": "전원 안전모 착용", "foot_empty": "작업자 없음",
        "base_alarm": "미착용  {ids}", "base_ok": "위반 없음",
    },
}
T = TEXT["en"]


# ----------------------------------------------------------------------------- options
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--video", default="source_files/site_rooftop_crew.mp4", help="video path or webcam index (0)")
    p.add_argument("--model", default="models/best.pt")
    p.add_argument("--out-dir", default="results_monitor")
    p.add_argument("--view", choices=["improved", "baseline", "both"], default="improved")
    p.add_argument("--show", action="store_true", help="show a live window while processing")
    p.add_argument("--scale", type=float, default=0, help="video size multiplier (0 = auto-fit to 1280x720)")
    p.add_argument("--conf", type=float, default=0.35, help="detection confidence threshold")
    p.add_argument("--window", type=int, default=15, help="frames per worker used for voting")
    p.add_argument("--min-votes", type=int, default=5, help="votes needed before the first decision")
    p.add_argument("--viol-ratio", type=float, default=0.7, help="weighted share needed to confirm NO HELMET")
    p.add_argument("--ok-ratio", type=float, default=0.3, help="weighted share at or below which HELMET ON")
    p.add_argument("--head-ratio", type=float, default=0.35, help="top part of the person box used as head area")
    p.add_argument("--track-buffer", type=int, default=60, help="frames a lost worker keeps its ID")
    p.add_argument("--min-track-sec", type=float, default=1.0,
                   help="a new worker must be tracked this long before any decision")
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = whole video)")
    p.add_argument("--lang", choices=["ko", "en"], default="ko", help="screen language")
    p.add_argument("--scene-cut", type=float, default=0.4,
                   help="colour-histogram change that counts as a scene cut (0 = off)")
    p.add_argument("--risk-seconds", type=float, default=3.0, help="no-helmet duration that raises risk to HIGH")
    return p.parse_args()


# ----------------------------------------------------------------------------- tracking + voting
def make_tracker_cfg(out_dir, track_buffer):
    cfg = yaml.safe_load(open(ROOT / "cfg/trackers/bytetrack.yaml", encoding="utf-8"))
    cfg["track_buffer"] = track_buffer
    path = out_dir / "bytetrack_ppe.yaml"
    with open(path, "w", encoding="utf-8") as fp:
        yaml.safe_dump(cfg, fp)
    return str(path)


def frame_signature(frame):
    """Small hue/saturation histogram used to compare consecutive frames."""
    hsv = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    return cv2.normalize(h, h)


def reset_tracker(model, next_id):
    """Forget every track after a scene cut, but keep numbering IDs from next_id (no ID reuse)."""
    for trk in getattr(getattr(model, "predictor", None), "trackers", None) or []:
        trk.reset()
        if hasattr(trk, "_ids"):  # ultralytics >= 8.4
            trk._ids = iter(range(next_id, sys.maxsize))
        else:  # older versions keep a class-level counter
            from ultralytics.trackers.basetrack import BaseTrack
            BaseTrack._count = next_id - 1


def class_id(names, wanted):
    for i, n in names.items():
        if n.lower() == wanted.lower():
            return i
    raise ValueError(f"class '{wanted}' not in model classes: {names}")


def head_area(box, head_ratio):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    return (x1 - 0.1 * w, y1 - 0.15 * h, x2 + 0.1 * w, y1 + head_ratio * h)


def inside_ratio(inner, outer):
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return inter / max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))


def judge_frame(person_box, helmets, head_ratio):
    """Link helmet / no-helmet boxes to this worker's head. Returns (label or None, confidence)."""
    head = head_area(person_box, head_ratio)
    best, best_conf = None, 0.0
    for box, conf, label in helmets:
        if inside_ratio(box, head) >= 0.5 and conf > best_conf:
            best, best_conf = label, float(conf)
    return best, best_conf


class TemporalVoter:
    """Per-worker confidence-weighted majority vote with hysteresis."""

    def __init__(self, window, min_votes, viol_ratio, ok_ratio, min_age=1):
        self.window, self.min_votes, self.min_age = window, min_votes, min_age
        self.age = defaultdict(int)  # frames this worker has been tracked
        self.viol_ratio, self.ok_ratio = viol_ratio, ok_ratio
        self.history = defaultdict(lambda: deque(maxlen=window))
        self.state = {}

    def update(self, tid, label, conf):
        self.age[tid] += 1
        if label is not None:  # frames where the head can't be judged don't vote
            self.history[tid].append((label, max(conf, 1e-3)))
        h = self.history[tid]
        # a newly appeared track must survive min_age frames first (filters one-off false "persons")
        if len(h) < self.min_votes or self.age[tid] < self.min_age:
            return self.state.get(tid, CHECK), None
        total = sum(c for _, c in h)
        share = sum(c for lab, c in h if lab == OFF) / total
        if share >= self.viol_ratio:
            self.state[tid] = OFF
        elif share <= self.ok_ratio:
            self.state[tid] = ON
        return self.state.get(tid, CHECK), share  # in between: keep previous decision


# ----------------------------------------------------------------------------- metrics
def decided(seq):
    return [s for s in seq if s in (ON, OFF)]


def count_flips(seq):
    v = decided(seq)
    return sum(1 for a, b in zip(v, v[1:]) if a != b)


def violation_runs(seq):
    """Lengths (in frames) of consecutive NO HELMET runs, ignoring undecided frames."""
    runs, cur = [], 0
    for s in decided(seq):
        if s == OFF:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    return runs


def confirm_delays(raw, stable):
    """Frames between a worker's raw NO HELMET run starting and the improved system confirming it."""
    delays, run_start, prev_raw, prev_stable = [], None, None, None
    for f, (r, s) in enumerate(zip(raw, stable)):
        if r == OFF and prev_raw != OFF:
            run_start = f
        if r in (ON, OFF):
            prev_raw = r
        if s == OFF and prev_stable != OFF and run_start is not None:
            delays.append(f - run_start)
        prev_stable = s
    return delays


def evaluate(raw_by_id, stable_by_id, fps):
    raw_runs = [r for seq in raw_by_id.values() for r in violation_runs(seq)]
    st_runs = [r for seq in stable_by_id.values() for r in violation_runs(seq)]
    short = int(0.5 * fps)
    delays = [d for t in raw_by_id for d in confirm_delays(raw_by_id[t], stable_by_id[t])]
    return {
        "baseline": {
            "status_flips": sum(count_flips(s) for s in raw_by_id.values()),
            "violation_alarms": len(raw_runs),
            "short_alarms_under_0.5s": sum(1 for r in raw_runs if r < short),
        },
        "improved": {
            "status_flips": sum(count_flips(s) for s in stable_by_id.values()),
            "violation_alarms": len(st_runs),
            "short_alarms_under_0.5s": sum(1 for r in st_runs if r < short),
            "avg_confirm_delay_s": round(float(np.mean(delays)) / fps, 2) if delays else None,
        },
    }


def sweep_windows(raw_conf_by_id, fps, args, out_dir, name):
    """Re-run only the voting step offline with different window sizes (detection is unchanged)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for win in (1, 3, 5, 10, 15, 20, 30, 45):
        mv = 1 if win == 1 else min(args.min_votes, win)
        vr, okr = (0.5, 0.5) if win == 1 else (args.viol_ratio, args.ok_ratio)
        voter = TemporalVoter(win, mv, vr, okr, 1 if win == 1 else max(1, int(round(args.min_track_sec * fps))))
        raw_by_id, st_by_id = {}, {}
        for tid, seq in raw_conf_by_id.items():
            raw_by_id[tid] = [lab for lab, _ in seq]
            st_by_id[tid] = [voter.update(tid, lab, c)[0] for lab, c in seq]
        m = evaluate(raw_by_id, st_by_id, fps)["improved"]
        rows.append({"window": win, "status_flips": m["status_flips"], "violation_alarms": m["violation_alarms"],
                     "short_alarms": m["short_alarms_under_0.5s"], "avg_delay_s": m["avg_confirm_delay_s"] or 0})

    with open(out_dir / f"window_sweep_{name}.csv", "w", newline="", encoding="utf-8") as fp:
        wr = csv.DictWriter(fp, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    x = [r["window"] for r in rows]
    fig, ax1 = plt.subplots(figsize=(8, 4.2))
    ax1.plot(x, [r["violation_alarms"] for r in rows], "o-", color="#ef4444", label="violation alarms")
    ax1.plot(x, [r["status_flips"] for r in rows], "s-", color="#3b82f6", label="status flips")
    ax1.set_xlabel("voting window (frames)   [1 = frame-by-frame baseline]")
    ax1.set_ylabel("count")
    ax2 = ax1.twinx()
    ax2.plot(x, [r["avg_delay_s"] for r in rows], "^--", color="#6b7280", label="avg confirm delay (s)")
    ax2.set_ylabel("delay (s)")
    ax1.axvline(args.window, color="#22c55e", ls=":", lw=2)
    ax1.text(args.window, ax1.get_ylim()[1] * 0.92, f" chosen = {args.window}", color="#16a34a")
    lines = ax1.get_legend_handles_labels()
    lines2 = ax2.get_legend_handles_labels()
    ax1.legend(lines[0] + lines2[0], lines[1] + lines2[1], loc="upper right")
    ax1.set_title("Effect of the voting window: fewer false alarms vs. slightly later alarms")
    fig.tight_layout()
    fig.savefig(out_dir / f"window_sweep_{name}.png", dpi=130)
    plt.close(fig)
    return rows


def save_timeline(raw_by_id, stable_by_id, fps, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ids = [t for t in raw_by_id if len(decided(raw_by_id[t])) >= 5]
    ids = sorted(ids, key=lambda t: (-count_flips(raw_by_id[t]), -len(decided(raw_by_id[t]))))[:4]
    if not ids:
        return
    fig, axes = plt.subplots(len(ids), 1, figsize=(10, 1.7 * len(ids)), sharex=True, squeeze=False)
    for ax, tid in zip(axes[:, 0], ids):
        for seq, lab, col, lw, off in ((raw_by_id[tid], "frame-by-frame (baseline)", "#93c5fd", 1.2, 0),
                                       (stable_by_id[tid], "tracking + voting (improved)", "#ef4444", 2.4, 0.04)):
            pts = [(i / fps, 1 if s == OFF else 0) for i, s in enumerate(seq) if s in (ON, OFF)]
            if pts:
                t, y = zip(*pts)
                ax.step(t, np.array(y) + off, where="post", color=col, lw=lw, label=lab)
        ax.set_yticks([0, 1], ["HELMET ON", "NO HELMET"])
        ax.set_ylim(-0.3, 1.3)
        ax.set_ylabel(f"ID {tid}", rotation=0, labelpad=22)
        ax.grid(alpha=0.25)
    axes[0, 0].legend(loc="upper right", fontsize=8)
    axes[-1, 0].set_xlabel("time in track (s)")
    fig.suptitle("Worker status over time: flicker in baseline vs. stable status after voting")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------- drawing
_FONTS = {}
KO_FONTS = {False: [("malgun.ttf", 0), ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 1)],
            True: [("malgunbd.ttf", 0), ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 1)]}
EN_FONTS = {False: [("segoeui.ttf", 0), ("arial.ttf", 0), ("DejaVuSans.ttf", 0)],
            True: [("segoeuib.ttf", 0), ("arialbd.ttf", 0), ("DejaVuSans-Bold.ttf", 0)]}
LANG = {"ko": False}


def font(size, bold=False):
    key = (size, bold, LANG["ko"])
    if key not in _FONTS:
        for name, idx in (KO_FONTS if LANG["ko"] else EN_FONTS)[bold]:
            try:
                _FONTS[key] = ImageFont.truetype(name, size, index=idx)
                break
            except OSError:
                continue
        else:
            _FONTS[key] = ImageFont.load_default()
    return _FONTS[key]


def set_language(lang):
    """Use Korean only if a Korean font exists; otherwise fall back to English."""
    global T
    if lang == "ko":
        for name, idx in KO_FONTS[False]:
            try:
                ImageFont.truetype(name, 12, index=idx)
                LANG["ko"], T = True, TEXT["ko"]
                return "ko"
            except OSError:
                continue
        print("Korean font not found - using English.")
    LANG["ko"], T = False, TEXT["en"]
    return "en"


def tsec(sec):
    return f"{int(sec // 60):02d}:{int(sec % 60):02d}"


def risk_level(state, share, no_helmet_sec, risk_seconds):
    """Rule-based risk: confirmed + long no-helmet = HIGH, confirmed or wavering = CAUTION, helmet = SAFE."""
    if state == OFF:
        return HIGH if no_helmet_sec >= risk_seconds else MID
    if state == ON:
        return MID if share is not None and share >= 0.4 else LOW
    return MID if share is not None and share >= 0.5 else WAIT


def _overlap(a, b):
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def draw_workers(d, people, s, u):
    """Corner-bracket boxes; label tags are placed so they never overlap each other."""
    f = font(int(10 * u), bold=True)
    pad = int(4 * u)
    # boxes first
    for w in people:
        x1, y1, x2, y2 = (int(v * s) for v in w["box"])
        col = RGB[w["status"]]
        d.rectangle([x1, y1, x2, y2], outline=col + (110,), width=max(2, int(1.5 * u)))
        L, t = int(min(x2 - x1, y2 - y1) * 0.18), max(3, int(2.5 * u))
        for (cx, cy, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
            d.line([cx, cy, cx + dx * L, cy], fill=col, width=t)
            d.line([cx, cy, cx, cy + dy * L], fill=col, width=t)
    # then tags, larger (closer) workers first, each moved until it is free
    placed = []
    for w in sorted(people, key=lambda w: -(w["box"][3] - w["box"][1])):
        x1, y1, x2, y2 = (int(v * s) for v in w["box"])
        status, share = w["status"], w["share"]
        text = f"ID {w['id']}  {T['status'][status]}"
        if share is not None and status in (ON, OFF) and (x2 - x1) > int(60 * u):
            text += f"  {int(round((share if status == OFF else 1 - share) * 100))}%"
        tw, th = d.textbbox((0, 0), text, font=f)[2:]
        bw, bh = tw + 2 * pad, th + 2 * pad
        cands = [(x1, y1 - bh - 1)] + [(x1, y1 - bh - 1 - k * (bh + 2)) for k in range(1, 6)] + \
                [(x1, y1 + 2 + k * (bh + 2)) for k in range(0, 6)]
        rect = None
        for cx, cy in cands:
            if cy < 0:
                continue
            r = (cx, cy, cx + bw, cy + bh)
            if not any(_overlap(r, q) for q in placed):
                rect = r
                break
        if rect is None:
            continue  # no free spot: the box colour still shows the status
        placed.append(rect)
        col = RGB[status]
        if rect[3] < y1:  # tag lifted above its box: draw a thin leader line
            d.line([x1 + int(4 * u), rect[3], x1 + int(4 * u), y1], fill=col, width=max(1, int(u)))
        d.rounded_rectangle(rect, radius=int(3 * u), fill=col + (235,))
        d.text((rect[0] + pad, rect[1] + pad - int(1 * u)), text, font=f, fill=(255, 255, 255))


def render(frame, people, s, title, subtitle, status_text, alarm, panel=None):
    """Header (title + status pill) + video (+ side panel). Returns a BGR image."""
    u = frame.shape[0] * s / 360  # UI size follows the displayed video height
    vid = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
    vh, vw = vid.shape[:2]
    hh = int(36 * u)
    pw = int(240 * u) if panel is not None else 0
    canvas = Image.new("RGB", (vw + pw, hh + vh), BG)
    canvas.paste(Image.fromarray(cv2.cvtColor(vid, cv2.COLOR_BGR2RGB)), (0, hh))

    overlay = Image.new("RGBA", (vw, vh), (0, 0, 0, 0))
    draw_workers(ImageDraw.Draw(overlay), people, s, u)
    canvas.paste(overlay, (0, hh), overlay)

    d = ImageDraw.Draw(canvas)
    d.text((int(10 * u), int(3 * u)), title, font=font(int(12 * u), True), fill=WHITE)
    d.text((int(10 * u), int(21 * u)), subtitle, font=font(int(8 * u)), fill=MUTED)

    # status pill at the right end of the header
    f = font(int(9 * u), True)
    tw = d.textbbox((0, 0), status_text, font=f)[2]
    pad, dot = int(8 * u), int(6 * u)
    x2, y1, y2 = vw + pw - int(10 * u), int(8 * u), int(28 * u)
    x1 = x2 - tw - 2 * pad - dot - int(6 * u)
    col = (239, 68, 68) if alarm else (34, 197, 94)
    d.rounded_rectangle([x1, y1, x2, y2], radius=(y2 - y1) // 2,
                        fill=(127, 29, 29) if alarm else (20, 83, 45), outline=col, width=max(1, int(u)))
    cy = (y1 + y2) // 2
    d.ellipse([x1 + pad, cy - dot // 2, x1 + pad + dot, cy + dot // 2], fill=col)
    d.text((x1 + pad + dot + int(6 * u), y1 + int(3 * u)), status_text, font=f, fill=(255, 255, 255))

    if alarm:  # red frame around the video while a violation is confirmed
        t = max(3, int(2 * u))
        d.rectangle([t // 2, hh + t // 2, vw - t // 2 - 1, hh + vh - t // 2 - 1], outline=(239, 68, 68), width=t)

    if panel is not None:
        draw_panel(canvas, d, frame, vw, hh, pw, vh, u, panel)
    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


def badge(d, x, y, text, col, s, right=False):
    f = font(int(9 * s), True)
    tw, th = d.textbbox((0, 0), text, font=f)[2:]
    pad = int(5 * s)
    if right:
        x -= tw + 2 * pad
    d.rounded_rectangle([x, y, x + tw + 2 * pad, y + int(15 * s)], radius=int(7 * s), fill=col)
    d.text((x + pad, y + int(1 * s)), text, font=f, fill=(255, 255, 255))


def bar(d, x, y, w, value, col, s):
    h = int(5 * s)
    d.rounded_rectangle([x, y, x + w, y + h], radius=h // 2, fill=(75, 85, 99))
    if value > 0:
        d.rounded_rectangle([x, y, x + max(h, int(w * value)), y + h], radius=h // 2, fill=col)


def worker_thumb(frame, box, size):
    """Upper body crop of the worker (where the helmet should be), letterboxed to `size`."""
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = box
    bh = y2 - y1
    x1, x2 = max(0, int(x1)), min(W, int(x2))
    y1, y2 = max(0, int(y1 - 0.05 * bh)), min(H, int(y1 + 0.55 * bh))
    tw, th = size
    if x2 - x1 < 2 or y2 - y1 < 2:
        return Image.new("RGB", size, (40, 40, 40))
    crop = Image.fromarray(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
    crop.thumbnail((tw, th), Image.LANCZOS)
    out = Image.new("RGB", size, (20, 20, 20))
    out.paste(crop, ((tw - crop.width) // 2, (th - crop.height) // 2))
    return out


def draw_panel(canvas, d, frame, x0, y0, pw, ph, s, p):
    d.rectangle([x0, y0, x0 + pw, y0 + ph], fill=PANEL)
    x, y, inner = x0 + int(10 * s), y0 + int(8 * s), pw - int(20 * s)
    small, med, medb = font(int(8 * s), True), font(int(9 * s)), font(int(11 * s), True)

    # overall site risk = worst worker
    site = max([w["risk"] for w in p["workers"]], default=WAIT)
    d.text((x, y + int(2 * s)), T["site_risk"], font=small, fill=MUTED)
    badge(d, x + inner, y, T["risk"][site] if p["workers"] else "-", RISK_RGB[site], s, right=True)
    y += int(22 * s)
    d.text((x, y), T["workers"].format(n=len(p["workers"])), font=small, fill=MUTED)
    y += int(13 * s)

    # worker cards, riskiest first
    card_h, th_w, th_h = int(70 * s), int(50 * s), int(60 * s)
    yb = y0 + ph - int(76 * s)  # top of the summary block at the bottom
    fit = max(0, (yb - int(18 * s) - y) // (card_h + int(6 * s)))
    shown = sorted(p["workers"], key=lambda w: (-w["risk"], w["id"]))[:min(3, fit)]
    for w in shown:
        d.rounded_rectangle([x, y, x + inner, y + card_h], radius=int(5 * s), fill=CARD)
        d.rectangle([x, y, x + int(3 * s), y + card_h], fill=RISK_RGB[w["risk"]])
        thumb = worker_thumb(frame, w["box"], (th_w, th_h))
        canvas.paste(thumb, (x + int(8 * s), y + int(5 * s)))
        d.rectangle([x + int(8 * s), y + int(5 * s), x + int(8 * s) + th_w, y + int(5 * s) + th_h],
                    outline=RGB[w["status"]], width=max(1, int(1.5 * s)))
        tx = x + int(64 * s)
        d.text((tx, y + int(3 * s)), f"ID {w['id']}", font=medb, fill=WHITE)
        d.text((tx + int(38 * s), y + int(3 * s)), T["status"][w["status"]], font=medb, fill=RGB[w["status"]])
        badge(d, x + inner - int(6 * s), y + int(4 * s), T["risk"][w["risk"]], RISK_RGB[w["risk"]], s, right=True)
        bw = inner - int((64 + 54 + 40) * s)  # card width minus thumbnail, label and percentage
        for i, (lab, val, col) in enumerate(((T["det_conf"], w["det_conf"], (96, 165, 250)),
                                             (T["vote_conf"], w["vote_conf"], RGB[w["status"]]))):
            ly = y + int((22 + i * 15) * s)
            d.text((tx, ly - int(2 * s)), lab, font=small, fill=MUTED)
            if val is None:
                d.text((tx + int(54 * s), ly - int(2 * s)), "-", font=small, fill=MUTED)
            else:
                bar(d, tx + int(54 * s), ly + int(2 * s), bw, val, col, s)
                d.text((tx + int(58 * s) + bw, ly - int(2 * s)), f"{int(round(val * 100))}%", font=small, fill=WHITE)
        note = (T["no_helmet_for"].format(d=w["no_helmet_sec"]) if w["status"] == OFF
                else T["helmet_kept"] if w["status"] == ON else T["waiting"])
        d.text((tx, y + int(53 * s)), note, font=med,
               fill=(252, 165, 165) if w["status"] == OFF else MUTED)
        y += card_h + int(6 * s)
    if len(p["workers"]) > len(shown):
        d.text((x, y - int(2 * s)), T["more"].format(n=len(p["workers"]) - len(shown)), font=small, fill=MUTED)

    # summary + log at the bottom of the panel
    d.line([x, yb - int(6 * s), x + inner, yb - int(6 * s)], fill=(75, 85, 99), width=1)
    d.text((x, yb), T["alarms"].format(a=p["alarms"], b=p["base_alarms"]), font=medb, fill=(252, 165, 165))
    d.text((x, yb + int(15 * s)), T["suppressed"].format(n=p["suppressed"]), font=med, fill=(134, 239, 172))
    yl = yb + int(32 * s)
    d.text((x, yl), T["log"], font=small, fill=MUTED)
    yl += int(12 * s)
    for ev in p["events"][-2:][::-1]:
        end = tsec(ev["end"]) if ev["end"] is not None else T["now"]
        d.text((x, yl), f"ID {ev['id']}   {tsec(ev['start'])} - {end}", font=med,
               fill=(248, 113, 113) if ev["end"] is None else WHITE)
        yl += int(13 * s)
    if not p["events"]:
        d.text((x, yl), T["none"], font=med, fill=MUTED)


# ----------------------------------------------------------------------------- live window
class Viewer:
    """Tk window (normal arrow cursor, fits the screen). Falls back to an OpenCV window."""

    def __init__(self, title):
        self.closed = False
        try:
            import tkinter as tk
            from PIL import ImageTk
            self.tk, self.ImageTk = tk, ImageTk
            self.root = tk.Tk()
            self.root.title(title)
            self.root.configure(bg="#111827")
            self.label = tk.Label(self.root, bg="#111827")
            self.label.pack()
            for key in ("<q>", "<Q>", "<Escape>"):
                self.root.bind(key, lambda e: self.close())
            self.root.protocol("WM_DELETE_WINDOW", self.close)
            self.root.lift()  # bring the window in front of VS Code
            self.root.attributes("-topmost", True)
            self.root.after(1500, lambda: self.root.attributes("-topmost", False))
            self.maxw = int(self.root.winfo_screenwidth() * 0.95)
            self.maxh = int(self.root.winfo_screenheight() * 0.82)
        except Exception:
            self.root = None
            self.title = title
            cv2.namedWindow(title, cv2.WINDOW_NORMAL)

    def close(self):
        self.closed = True

    def show(self, bgr):
        if self.root is None:
            cv2.imshow(self.title, bgr)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                self.closed = True
            return
        img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        k = min(1.0, self.maxw / img.width, self.maxh / img.height)
        if k < 1.0:
            img = img.resize((int(img.width * k), int(img.height * k)), Image.LANCZOS)
        self._photo = self.ImageTk.PhotoImage(img)
        self.label.configure(image=self._photo)
        if not getattr(self, "_placed", False):  # center the window once
            sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
            self.root.geometry(f"+{max(0, (sw - img.width) // 2)}+{max(0, (sh - img.height) // 2 - 40)}")
            self._placed = True
        self.root.update()

    def destroy(self):
        if self.root is not None:
            try:
                self.root.destroy()
            except Exception:
                pass
        else:
            cv2.destroyAllWindows()


# ----------------------------------------------------------------------------- main loop
def main():
    args = parse_args()
    set_language(args.lang)
    src = int(args.video) if str(args.video).isdigit() else args.video
    name = "webcam" if isinstance(src, int) else Path(args.video).stem
    out_dir = Path(args.out_dir)
    snap_dir = out_dir / f"violations_{name}"
    snap_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.model)
    PERSON, HAT, NOHAT = (class_id(model.names, n) for n in ("Person", "Hardhat", "NO-Hardhat"))
    tracker_cfg = make_tracker_cfg(out_dir, args.track_buffer)

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    src_w, src_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    shrink = min(1.0, 1280 / max(src_w, 1), 1280 / max(src_h, 1))  # 4K input -> at most 1280 px

    min_age = max(1, int(round(args.min_track_sec * fps)))
    voter = TemporalVoter(args.window, args.min_votes, args.viol_ratio, args.ok_ratio, min_age)
    raw_conf_by_id = defaultdict(list)            # tid -> [(raw label, conf), ...] per frame seen
    frame_rows = []                                # per worker per frame, for evaluate_metrics.py
    raw_by_id, stable_by_id = defaultdict(list), defaultdict(list)
    prev_state, last_seen, active, events = {}, {}, {}, []
    writer, viewer = None, Viewer("Construction PPE Monitor  (q / Esc to quit)") if args.show else None
    det_t = vote_t = 0.0
    f = 0
    fw, fh = src_w * shrink, src_h * shrink
    sc = args.scale or min(1280 / fw, 720 / fh)  # auto: fit the video area into 1280x720
    prev_sig, scene_cuts, max_tid, last_cut = None, 0, 0, -10**9
    grace = int(0.5 * fps)  # frames: one cut is counted once; people seen right after a cut skip the 1 s check

    try:
        while True:
            ok, frame = cap.read()
            if not ok or (args.max_frames and f >= args.max_frames):
                break
            if shrink < 1.0:
                frame = cv2.resize(frame, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
            now = f / fps

            # scene cut (edited video): a continuous CCTV stream never changes this much between frames
            sig = frame_signature(frame)
            if args.scene_cut and prev_sig is not None and f - last_cut > grace and \
                    cv2.compareHist(prev_sig, sig, cv2.HISTCMP_BHATTACHARYYA) > args.scene_cut:
                scene_cuts += 1
                last_cut = f
                reset_tracker(model, max_tid + 1)
                voter.history.clear()
                voter.state.clear()
                voter.age.clear()
                prev_state.clear()
                for tid in list(active):
                    active.pop(tid)["end"] = last_seen[tid]
            prev_sig = sig

            t0 = time.perf_counter()
            r = model.track(frame, persist=True, tracker=tracker_cfg, conf=args.conf, verbose=False)[0]
            t1 = time.perf_counter()

            persons, helmets = [], []
            if r.boxes is not None and len(r.boxes):
                xyxy = r.boxes.xyxy.cpu().numpy()
                cls = r.boxes.cls.cpu().numpy().astype(int)
                cf = r.boxes.conf.cpu().numpy()
                ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else [None] * len(cls)
                for b, c, cc, tid in zip(xyxy, cls, cf, ids):
                    if c == PERSON and tid is not None:
                        persons.append((b, int(tid)))
                        max_tid = max(max_tid, int(tid))
                    elif c == HAT:
                        helmets.append((b, cc, ON))
                    elif c == NOHAT:
                        helmets.append((b, cc, OFF))

            base_people, imp_people, new_events = [], [], []
            for box, tid in persons:
                if tid not in voter.age and f - last_cut <= grace:
                    voter.age[tid] = min_age - 1  # appeared with a new scene, not out of nowhere
                raw, conf = judge_frame(box, helmets, args.head_ratio)
                state, share = voter.update(tid, raw, conf)
                raw_conf_by_id[tid].append((raw, conf))
                raw_by_id[tid].append(raw)
                stable_by_id[tid].append(state)
                last_seen[tid] = now
                frame_rows.append([f, round(now, 3), tid, raw or "", round(conf, 3), state])
                hist = voter.history[tid]
                base_people.append({"box": box, "id": tid, "status": raw, "share": None})
                imp_people.append({"box": box, "id": tid, "status": state, "share": share,
                                   "det_conf": float(np.mean([c for _, c in hist])) if hist else None,
                                   "vote_conf": None if share is None else (share if state != ON else 1 - share)})
                # violation events
                if state == OFF and prev_state.get(tid) != OFF:
                    ev = {"id": tid, "start": now, "end": None, "box": box}
                    active[tid] = ev
                    events.append(ev)
                    new_events.append(ev)
                elif state == ON and tid in active:
                    active.pop(tid)["end"] = now
                prev_state[tid] = state
            # a worker who left the scene closes their open violation
            for tid in [t for t, ev in active.items() if now - last_seen[t] > args.track_buffer / fps]:
                active.pop(tid)["end"] = last_seen[tid]
            t2 = time.perf_counter()
            det_t += t1 - t0
            vote_t += t2 - t1

            for w in imp_people:
                w["no_helmet_sec"] = now - active[w["id"]]["start"] if w["id"] in active else 0.0
                w["risk"] = risk_level(w["status"], w["share"], w["no_helmet_sec"], args.risk_seconds)
            m = evaluate(raw_by_id, stable_by_id, fps)
            viol_now = [w["id"] for w in imp_people if w["status"] == OFF]
            raw_viol_now = [w["id"] for w in base_people if w["status"] == OFF]
            speed = f"{(f + 1) / max(det_t + vote_t, 1e-6):.1f} FPS"
            imp = render(
                frame, imp_people, sc, T["title"],
                T["sub"].format(w=args.window, t=tsec(now), fps=speed),
                T["foot_alarm"].format(ids=", ".join(T["foot_id"].format(t=t, s=tsec(active[t]["start"]))
                                                     for t in viol_now if t in active)) if viol_now
                else (T["foot_ok"] if imp_people else T["foot_empty"]),
                bool(viol_now),
                panel=None if args.view == "both" else {
                    "workers": imp_people,
                    "alarms": m["improved"]["violation_alarms"],
                    "base_alarms": m["baseline"]["violation_alarms"],
                    "suppressed": max(0, m["baseline"]["status_flips"] - m["improved"]["status_flips"]),
                    "events": events,
                })
            if args.view == "improved":
                out = imp
            else:
                base = render(
                    frame, base_people, sc, T["base_title"],
                    T["base_sub"].format(f=m["baseline"]["status_flips"], a=m["baseline"]["violation_alarms"],
                                         t=tsec(now)),
                    T["base_alarm"].format(ids=", ".join(f"ID {t}" for t in raw_viol_now)) if raw_viol_now
                    else T["base_ok"], bool(raw_viol_now))
                out = base if args.view == "baseline" else np.hstack([base, imp])

            for ev in new_events:  # evidence snapshot of the moment a violation is confirmed
                ev["snapshot"] = str(snap_dir / f"ID{ev['id']}_{tsec(ev['start']).replace(':', 'm')}s.jpg")
                cv2.imwrite(ev["snapshot"], imp)

            if writer is None:
                writer = cv2.VideoWriter(str(out_dir / f"{name}_{args.view}.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), fps, (out.shape[1], out.shape[0]))
            writer.write(out)
            if viewer is not None:
                viewer.show(out)
                if viewer.closed:
                    break
            f += 1
    except KeyboardInterrupt:
        print("Stopped with Ctrl+C - saving results so far...")

    cap.release()
    if writer is not None:
        writer.release()
    if viewer is not None:
        viewer.destroy()
    for tid, ev in active.items():
        ev["end"] = last_seen[tid]

    # ---- save results
    with open(out_dir / f"events_{name}.csv", "w", newline="", encoding="utf-8") as fp:
        wr = csv.writer(fp)
        wr.writerow(["worker_id", "start", "end", "duration_s", "snapshot"])
        for ev in events:
            wr.writerow([ev["id"], tsec(ev["start"]), tsec(ev["end"]), round(ev["end"] - ev["start"], 1),
                         ev.get("snapshot", "")])
    with open(out_dir / f"frames_{name}.csv", "w", newline="", encoding="utf-8") as fp:
        wr = csv.writer(fp)
        wr.writerow(["frame", "time_s", "worker_id", "raw", "raw_conf", "improved"])
        wr.writerows(frame_rows)

    summary = {"video": str(args.video), "frames": f, "workers_tracked": len(raw_by_id)}
    summary.update(evaluate(raw_by_id, stable_by_id, fps))
    summary["violation_events"] = len(events)
    summary["scene_cuts"] = scene_cuts
    summary["speed"] = {
        "detect_track_ms_per_frame": round(1000 * det_t / max(f, 1), 1),
        "voting_ms_per_frame": round(1000 * vote_t / max(f, 1), 3),
        "fps": round(f / max(det_t + vote_t, 1e-6), 1),
    }
    summary["params"] = {k: getattr(args, k) for k in
                         ("conf", "window", "min_votes", "viol_ratio", "ok_ratio", "head_ratio", "track_buffer",
                          "min_track_sec", "scene_cut")}
    summary["window_sweep"] = sweep_windows(raw_conf_by_id, fps, args, out_dir, name)
    with open(out_dir / f"summary_{name}.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)
    save_timeline(raw_by_id, stable_by_id, fps, out_dir / f"timeline_{name}.png")

    b, i = summary["baseline"], summary["improved"]
    print(f"\nFrames: {f}   Workers tracked: {summary['workers_tracked']}")
    print(f"{'':28}{'baseline':>10}{'improved':>10}")
    print(f"{'status flips':28}{b['status_flips']:>10}{i['status_flips']:>10}")
    print(f"{'no-helmet alarms':28}{b['violation_alarms']:>10}{i['violation_alarms']:>10}")
    print(f"{'short alarms (<0.5 s)':28}{b['short_alarms_under_0.5s']:>10}{i['short_alarms_under_0.5s']:>10}")
    print(f"avg confirm delay: {i['avg_confirm_delay_s']} s   |   speed: {summary['speed']['fps']} FPS "
          f"(voting adds {summary['speed']['voting_ms_per_frame']} ms/frame)")
    if scene_cuts:
        print(f"Scene cuts detected: {scene_cuts} (tracking was reset at each cut)")
    print(f"Results saved in: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
