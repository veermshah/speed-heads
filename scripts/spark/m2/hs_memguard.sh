#!/usr/bin/env bash
# Stops the M2 hidden-state server and extraction client if MemAvailable < 15 GiB.
# Targets only our own processes: the server's session (started with setsid) and the client's PID,
# read from runs/m2-hs/*.pid. Logs a per-process memory breakdown every minute.
D=~/projects/veer/speed-heads/runs/m2-hs; LOG=$D/memguard.log
LIMIT_KB=$((15*1024*1024)); n=0
mi() { awk -v k="$1:" '$1==k{print int($2/1024)}' /proc/meminfo; }
while true; do
  avail=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  if (( n % 12 == 0 )); then
    spid=$(cat $D/serve.pid 2>/dev/null); cpid=$(cat $D/client.pid 2>/dev/null)
    sid=$(ps -o sid= -p "$spid" 2>/dev/null | tr -d ' ')
    ours=$( [ -n "$sid" ] && ps -s "$sid" -o rss=,comm= | awk '{s+=$1; printf "%s:%dM ", $2, $1/1024} END{printf "sum:%dM", s/1024}')
    crss=$(ps -o rss= -p "$cpid" 2>/dev/null | awk '{print int($1/1024)"M"}')
    gpu=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits | awk -F', ' '{printf "%s/%s:%sM ", $1, $2, $3}')
    top=$(ps -eo rss=,pid=,comm= --sort=-rss | head -6 | awk '{printf "%s(%s):%dM ", $3, $2, $1/1024}')
    echo "$(date -Is) avail_gib=$((avail/1048576)) cached_m=$(mi Cached) shmem_m=$(mi Shmem) dirty_m=$(mi Dirty) slab_unrecl_m=$(mi SUnreclaim) | server[$ours] client=$crss | gpu[$gpu] | top[$top]" >> "$LOG"
  fi
  if (( avail < LIMIT_KB )); then
    echo "$(date -Is) LOW MEMORY avail_kib=$avail: stopping server and extraction" >> "$LOG"
    ps -eo rss=,pid=,comm= --sort=-rss | head -15 >> "$LOG"
    spid=$(cat $D/serve.pid 2>/dev/null); cpid=$(cat $D/client.pid 2>/dev/null)
    sid=$(ps -o sid= -p "$spid" 2>/dev/null | tr -d ' ')
    [ -n "$cpid" ] && kill -TERM "$cpid" 2>/dev/null
    [ -n "$sid" ] && pkill -TERM -s "$sid"
    sleep 20
    [ -n "$sid" ] && pkill -KILL -s "$sid"
    echo "$(date -Is) STOPPED" >> "$LOG"; exit 0
  fi
  n=$((n+1)); sleep 5
done
