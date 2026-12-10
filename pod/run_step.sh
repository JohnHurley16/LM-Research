#!/bin/bash
# One step of PLAN.md on a rented pod, with nobody watching.
#
# This is the container's command, so it runs again if the container restarts, and every stage
# picks up where it left off. It keeps one line in logs/status (python3 /workspace/progress.py
# turns that and the logs into a report), and it stops the pod itself: at once if the GPU does
# not work, ten minutes after finding the machine too slow for the money, when the money for the
# run is spent, and an hour after the results are ready.
#
#   PRICE      dollars per hour for this pod        CAP  dollars the whole run may cost
#   AUTOSTART  1: start the run as soon as the machine has passed (the default)
#              0: time the machine, then wait for the file logs/go before starting
#
# The default is Step 2: rung 0, full preset, five seeds side by side. More runs can be put beside
# it on the same pod while it goes: see pod/add_job.sh.
set -u
W=${WORKDIR:-/workspace}
R=$W/LM-Research
L=$W/logs
RUN=${RUN_NAME:-rung0-full}
OUT=$R/runs/$RUN
SEEDS=${SEEDS:-0 1 2 3 4}
RUNG=${RUNG:-0}
PRESET=${PRESET:-full}
DEVICE=${DEVICE:-cuda}
EXTRA=${EXTRA_ARGS:-}
PRICE=${PRICE:-0.25}
CAP=${CAP:-3.00}
AUTOSTART=${AUTOSTART:-1}
WAIT=${WAIT_SECONDS:-3600}          # how long to wait for the word to start, or for the results to be collected
HOLD=${HOLD_SECONDS:-600}           # how long to stay up after giving up, so that the reason can be read
mkdir -p "$L" "$OUT"
cd "$R" || exit 1
cp pod/progress.py "$W/progress.py"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

say() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee "$L/status" | tee -a "$L/step.log"; }     # also to the container's own log
stop_pod() {       # keeps the pod's disk. The key a pod is given lets it stop itself, and little else.
  if [ -n "${STOP_COMMAND:-}" ]; then $STOP_COMMAND; else runpodctl stop pod "${RUNPOD_POD_ID:-}"; fi >> "$L/step.log" 2>&1
}
remove_pod() {     # gives the pod up: for a machine that is no use
  if [ -n "${STOP_COMMAND:-}" ]; then $STOP_COMMAND; else runpodctl remove pod "${RUNPOD_POD_ID:-}" || runpodctl stop pod "${RUNPOD_POD_ID:-}"; fi >> "$L/step.log" 2>&1
}
hold() { say "HELD $*"; sleep "$HOLD"; say "STOPPED $*"; stop_pod; sleep infinity; }

# Started again by hand after the run was finished and the pod had stopped itself: someone wants the files. Do nothing.
if [ -f "$L/run.done" ] && [ -f "$L/stopped" ]; then
  say "IDLE the run finished earlier and its files are in $OUT. Nothing will stop this pod."
  sleep infinity
fi

# The money. Counted from the first start, and enforced until the run is done.
[ -f "$L/started" ] || date +%s > "$L/started"
START=$(cat "$L/started")
BUDGET=$(python3 -c "print(int($CAP / $PRICE * 3600) - 300)")
( left=$(( START + BUDGET - $(date +%s) )); [ "$left" -gt 0 ] && sleep "$left"; say "STOPPED the money for this run is spent ($CAP dollars at $PRICE an hour)"; touch "$L/stopped"; stop_pod ) &
WATCHDOG=$!

# The machine. A GPU that does not answer is a reason to leave at once.
if [ "$DEVICE" = cuda ] && ! python3 -c "import torch; x = torch.randn(512, 512, device='cuda'); print(float((x @ x).sum()))" > "$L/cuda.log" 2>&1; then
  say "STOPPED the GPU does not work on this machine: $(tail -n 1 "$L/cuda.log" | cut -c1-160)"
  remove_pod
  sleep infinity
fi

# The code on this machine.
if [ ! -f "$L/tests.ok" ]; then
  say "TESTING the quick tests on this machine"
  if LADDER_DEVICE=$DEVICE python3 tests/test_ladder.py > "$L/tests.log" 2>&1; then
    touch "$L/tests.ok"
  else
    hold "the quick tests fail on this machine: $(grep -c '^FAIL' "$L/tests.log") failed, $(tail -n 1 "$L/tests.log" | cut -c1-120)"
  fi
fi

# The speed of this machine, and whether the run fits the money.
if [ ! -f "$L/speed.txt" ]; then
  say "TIMING a minute of training, seeds side by side"
  pids=""
  for s in $SEEDS; do
    python3 pod/bench.py "$DEVICE" 20 "$RUNG" "$PRESET" > "$L/bench-$s.log" 2>&1 &
    pids="$pids $!"
  done
  wait $pids
  python3 - "$L" "$START" "$PRICE" "$CAP" "$(echo $SEEDS | wc -w)" > "$L/speed.tmp" <<'EOF'
import glob, sys, time
L, start, price, cap, seeds = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
hours = [float(line.split()[3]) for f in glob.glob(L + "/bench-*.log") for line in open(f) if "all learners:" in line]
peak = [float(line.split()[-1]) for f in glob.glob(L + "/bench-*.log") for line in open(f) if "peak GPU memory" in line]
if len(hours) < seeds:                          # a seed that could not be timed: most likely the card ran out of memory
    print(f"timed {len(hours)} of {seeds} seeds"); print("verdict FAILED"); sys.exit()
train = max(hours)                              # the slowest seed sets the time
total = 0.05 + train * 1.11 + 0.25              # the pool; training and then sleep (a ninth as long); tests and the trace
elapsed, budget = (time.time() - start) / 3600, cap / price
print(f"train_hours {train:.2f}")
print(f"total_hours {total:.2f}")
print(f"elapsed_hours {elapsed:.2f}")
print(f"budget_hours {budget:.2f}")
print(f"cost_dollars {(elapsed + total) * price:.2f}")
if peak:
    print(f"gpu_memory_gb {sum(peak):.1f}")
print("verdict " + ("GO" if elapsed + total <= budget - 0.1 else "SLOW"))
EOF
  mv "$L/speed.tmp" "$L/speed.txt"
fi
if ! grep -q "^verdict GO" "$L/speed.txt"; then
  hold "this machine is too slow for the money, or the timing failed: $(tr '\n' ' ' < "$L/speed.txt")"
fi

# The word to start, where it was asked to wait for one.
if [ "$AUTOSTART" != 1 ] && [ ! -f "$L/go" ] && [ ! -f "$L/launched" ]; then
  say "READY this machine fits the money, waiting for the word to start: $(tr '\n' ' ' < "$L/speed.txt")"
  waited=0
  while [ ! -f "$L/go" ] && [ "$waited" -lt "$WAIT" ]; do sleep 5; waited=$((waited + 5)); done
  if [ ! -f "$L/go" ]; then say "STOPPED nobody gave the word to start"; stop_pod; sleep infinity; fi
fi

# Runs that had been added beside this one before a restart (pod/add_job.sh): carry them on.
if [ -f "$L/jobs" ]; then
  while IFS='|' read -r name seeds args; do
    if [ -n "$name" ] && [ ! -f "$L/done-$name" ]; then nohup bash pod/add_job.sh "$name" "$seeds" $args > /dev/null 2>&1 & fi
  done < "$L/jobs"
fi

# The run. A seed that was interrupted loads the learners it had finished and carries on.
if [ ! -f "$L/run.done" ]; then
  [ -f "$L/launched" ] || date +%s > "$L/launched"
  say "RUNNING $RUN, seeds $SEEDS: $(tr '\n' ' ' < "$L/speed.txt")"
  pids=""
  for s in $SEEDS; do
    python3 -m ladder.run --rung "$RUNG" --preset "$PRESET" --device "$DEVICE" --seed "$s" --reuse $EXTRA --out "$OUT/seed$s" >> "$OUT/seed$s.out" 2>&1 &
    pids="$pids $!"
  done
  wait $pids
  date -u > "$L/run.done"
fi

# The results, small enough to read out over a command line.
n=$(ls "$OUT"/seed*/metrics.json 2> /dev/null | wc -l)
if [ "$n" -ge 2 ]; then
  python3 -m ladder.report "$OUT" >> "$L/step.log" 2>&1
  python3 pod/export_rows.py "$OUT/metrics_mean_std.json" > "$L/rows.txt" 2>> "$L/step.log"
elif [ "$n" -eq 1 ]; then
  python3 pod/export_rows.py "$(ls "$OUT"/seed*/metrics.json)" > "$L/rows.txt" 2>> "$L/step.log"
fi
say "DONE $n of $(echo $SEEDS | wc -w) seeds finished. Results: $L/rows.txt and $OUT/summary.md"

# Runs added beside this one (pod/add_job.sh) finish first. Then wait to be read, and stop.
# The disk stays, with the models and the traces on it.
while ls "$L"/job-*.running > /dev/null 2>&1; do sleep 30; done
kill "$WATCHDOG" 2> /dev/null
waited=0
while [ ! -f "$L/picked-up" ] && [ "$waited" -lt "$WAIT" ]; do sleep 15; waited=$((waited + 15)); done
say "STOPPED $n seeds finished; results $([ -f "$L/picked-up" ] && echo collected || echo 'not collected yet'). The files are on this pod's disk."
touch "$L/stopped"
stop_pod
sleep infinity
