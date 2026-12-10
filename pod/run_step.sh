#!/bin/bash
# One step of PLAN.md on a rented pod, with nobody watching.
#
# This is the container's command, so it runs again if the container restarts, and every stage
# picks up where it left off. It keeps one line in logs/status, and it stops the pod itself:
# at once if the GPU does not work, when the money for the run is spent, after an hour on hold,
# and an hour after the results are ready.
#
#   PRICE  dollars per hour for this pod        CAP  dollars the whole run may cost
#
# The default is Step 2: rung 0, full preset, five seeds side by side.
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
WAIT=${WAIT_SECONDS:-3600}          # how long to sit on hold, or to wait for the results to be collected
mkdir -p "$L" "$OUT"
cd "$R" || exit 1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

say() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee "$L/status" >> "$L/step.log"; }
API=https://rest.runpod.io/v1/pods/${RUNPOD_POD_ID:-}
stop_pod() {       # keeps the pod's disk. By the command-line tool, or failing that by RunPod's web interface
  if [ -n "${STOP_COMMAND:-}" ]; then $STOP_COMMAND
  else runpodctl stop pod "${RUNPOD_POD_ID:-}" || curl -s -X POST "$API/stop" -H "Authorization: Bearer ${RUNPOD_API_KEY:-}"
  fi >> "$L/step.log" 2>&1
}
remove_pod() {     # gives the pod up: for a machine that is no use
  if [ -n "${STOP_COMMAND:-}" ]; then $STOP_COMMAND
  else runpodctl remove pod "${RUNPOD_POD_ID:-}" || curl -s -X DELETE "$API" -H "Authorization: Bearer ${RUNPOD_API_KEY:-}" || stop_pod
  fi >> "$L/step.log" 2>&1
}
hold() { say "HELD $*"; sleep "$WAIT"; say "STOPPED after waiting on hold: $*"; stop_pod; sleep infinity; }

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
if [ -z "${STOP_COMMAND:-}" ] && ! runpodctl get pod "${RUNPOD_POD_ID:-}" > "$L/runpodctl.log" 2>&1; then
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) WARNING runpodctl cannot reach RunPod from here: this pod may not be able to stop itself" >> "$L/step.log"
fi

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
kill "$WATCHDOG" 2> /dev/null

# The results, small enough to read out over a command line.
n=$(ls "$OUT"/seed*/metrics.json 2> /dev/null | wc -l)
if [ "$n" -ge 2 ]; then
  python3 -m ladder.report "$OUT" >> "$L/step.log" 2>&1
  python3 pod/export_rows.py "$OUT/metrics_mean_std.json" > "$L/rows.txt" 2>> "$L/step.log"
elif [ "$n" -eq 1 ]; then
  python3 pod/export_rows.py "$(ls "$OUT"/seed*/metrics.json)" > "$L/rows.txt" 2>> "$L/step.log"
fi
say "DONE $n of $(echo $SEEDS | wc -w) seeds finished. Results: $L/rows.txt and $OUT/summary.md"

# Wait to be read, then stop. The disk stays, with the models and the traces on it.
waited=0
while [ ! -f "$L/picked-up" ] && [ "$waited" -lt "$WAIT" ]; do sleep 15; waited=$((waited + 15)); done
say "STOPPED $n seeds finished; results $([ -f "$L/picked-up" ] && echo collected || echo 'not collected yet'). The files are on this pod's disk."
touch "$L/stopped"
stop_pod
sleep infinity
