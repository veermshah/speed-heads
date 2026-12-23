#!/usr/bin/env bash
# One-screen status of the M3/M4 pipeline (for a tmux pane): watch -t -n 30 bash scripts/spark/m3m4/status.sh
cd "$(dirname "$0")/../../.."
date '+%a %H:%M:%S'; echo
echo "Pipeline:"; tail -n 6 runs/bench/pipeline.log 2>/dev/null | cut -c12-
echo; echo "Latest cells:"
grep -h -E '^\[[a-z0-9-]+\] [a-z0-9]+ b=[0-9]+ n=[0-9]+: ' runs/bench/m3.log runs/bench/m4-r1.log runs/bench/m4-dflash.log 2>/dev/null | tail -8
echo; free -g | awk 'NR==2{print "MemAvailable " $7 " GiB"}'
