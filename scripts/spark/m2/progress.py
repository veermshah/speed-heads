#!/usr/bin/env python3
"""Live progress view for the M2 head training (stdlib only; run in a tmux pane).

    python3 scripts/spark/m2/progress.py [--run runs/train/v0-armA] [--epochs 3] [--every 10]

Reads the trainer log; never touches the training process.
"""

import argparse
import os
import re
import shutil
import subprocess
import time
from datetime import datetime, timedelta

TIME_RE = re.compile(r"\[(\d\d:\d\d:\d\d)\]")
GSTEP_RE = re.compile(r"global_step=(\d+)")
METRIC_RE = re.compile(r"train/(loss|full_acc_\d)=([0-9.e+-]+)")
TPS_RE = re.compile(r"profile/tokens_per_s=([0-9.e+-]+)")
BAR_RE = re.compile(r"(\d+)/(\d+) \[")
VAL_RE = re.compile(r"Validation epoch (\d+)/(\d+) started")


def bar(frac, width):
    frac = max(0.0, min(1.0, frac))
    full = int(frac * width)
    return "█" * full + "░" * (width - full)


def tail(path, nbytes=4_000_000):
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - nbytes))
        return f.read().decode(errors="ignore")


def sh(cmd):
    try:
        return subprocess.run(
            cmd, shell=True, capture_output=True, text=True, timeout=5
        ).stdout.strip()
    except Exception:
        return ""


def secs(hms):
    h, m, s = map(int, hms.split(":"))
    return h * 3600 + m * 60 + s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/train/v0-armA")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--steps-per-epoch", type=int, default=3553)
    ap.add_argument(
        "--val-min", type=float, default=25.0, help="estimated minutes per validation pass"
    )
    ap.add_argument("--every", type=int, default=10)
    a = ap.parse_args()
    log = os.path.join(a.run, "train.log")
    total = a.epochs * a.steps_per_epoch
    while True:
        cols = shutil.get_terminal_size((100, 30)).columns
        w = max(20, cols - 30)
        out = [
            f"Speed Heads M2 · EAGLE-3 head for Nanbeige4.3-33B · {datetime.now():%a %H:%M:%S}",
            "",
        ]
        if not os.path.exists(log):
            out.append(f"waiting for {log} ...")
        else:
            s = tail(log)
            times = [(mt.start(), mt.group(1)) for mt in TIME_RE.finditer(s)]
            steps, ti = [], 0
            for mg in GSTEP_RE.finditer(s):  # pair each step with the latest timestamp before it
                while ti + 1 < len(times) and times[ti + 1][0] < mg.start():
                    ti += 1
                if times and times[ti][0] < mg.start():
                    steps.append((times[ti][1], int(mg.group(1))))
            g = steps[-1][1] if steps else 0
            done = g + 1 if steps else 0
            ep = min(done // a.steps_per_epoch, a.epochs - 1)
            in_ep = done - ep * a.steps_per_epoch
            # s/step over the last ~200 logged steps (handles midnight wrap)
            rate = None
            win = steps[-200:]
            if len(win) > 5:
                dt = secs(win[-1][0]) - secs(win[0][0])
                if dt < 0:
                    dt += 86400
                rate = dt / max(1, win[-1][1] - win[0][1])
            m = dict(METRIC_RE.findall(s[-20000:]))
            tps = TPS_RE.findall(s[-20000:])
            val = VAL_RE.findall(s)
            last_val_pos = s.rfind("Validation epoch")
            in_val = last_val_pos > s.rfind("global_step=") if last_val_pos >= 0 else False
            out.append(f"Total   {bar(done / total, w)} {100 * done / total:5.1f}%  {done}/{total}")
            spe = a.steps_per_epoch
            ep_bar = bar(in_ep / spe, w)
            out.append(
                f"Epoch {ep + 1}/{a.epochs} {ep_bar} {100 * in_ep / spe:5.1f}%  {in_ep}/{spe}"
            )
            if in_val:
                vb = BAR_RE.findall(s[last_val_pos:])
                if vb:
                    i, n = map(int, vb[-1])
                    out.append(f"Valid   {bar(i / n, w)} {100 * i / n:5.1f}%  {i}/{n}")
                else:
                    out.append("Valid   starting ...")
            out.append("")
            if rate:
                remaining_val = (a.epochs - len(val) + (1 if in_val else 0)) * a.val_min * 60
                eta = (total - done) * rate + max(0, remaining_val)
                out.append(
                    f"pace {rate:5.2f} s/step   tok/s {float(tps[-1]):,.0f}"
                    if tps
                    else f"pace {rate:5.2f} s/step"
                )
                finish = datetime.now() + timedelta(seconds=eta)
                out.append(f"ETA  {timedelta(seconds=int(eta))}  →  ~{finish:%a %H:%M}")
            if m:
                accs = "  ".join(
                    f"{k[-1]}:{float(v):.3f}"
                    for k, v in sorted(m.items())
                    if k.startswith("full_acc")
                )
                out.append(f"loss {float(m.get('loss', 'nan')):.3f}   acc by TTT step  {accs}")
            ck = sorted(d for d in os.listdir(a.run) if d.isdigit() or d.startswith("epoch"))
            out.append(f"checkpoints: {', '.join(ck) if ck else 'none yet'}")
        out.append("")
        mem = sh("free -g | awk 'NR==2{print $7}'")
        gpu = sh(
            "nvidia-smi --query-gpu=utilization.gpu,power.draw,temperature.gpu"
            " --format=csv,noheader"
        )
        sup = sh("tail -1 runs/m2-train/supervisor.log")
        url = re.findall(r"View run \S+ at (\S+)", sh("tail -c 20000 runs/m2-train/wandb-sync.log"))
        out.append(f"GPU {gpu}   MemAvailable {mem} GiB")
        out.append(f"supervisor: {sup[26:] if len(sup) > 26 else sup}")
        if url:
            out.append(f"W&B: {url[-1]}")
        print("\033[H\033[J" + "\n".join(out), flush=True)
        time.sleep(a.every)


if __name__ == "__main__":
    main()
