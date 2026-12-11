#!/bin/bash
# A week of days and nights (ladder/week.py) at full size, on the models Step 2 trained: one process per seed, side by side.
# Nothing is trained before the first night. Each seed loads its looped core and its RLS fast weights, and the core sleeps six nights
# in each way of sleeping.
#
#   nohup bash pod/week.sh [MINUTES] > /workspace/logs/week.out 2>&1 &
#
# on a pod where runs/rung0-full (seeds 0-4) is finished. The pod is stopped MINUTES after this starts (default 130) whatever has
# happened; COLLECT_SECONDS (default ten minutes) after the week is in; or at once when logs/week-collected appears.
# Results: logs/rows-rung0-week.txt (pod/export_week.py); while it runs, python3 pod/export_week.py runs/rung0-week --partial gives the nights
# every seed has finished. SEEDS, PRESET, DEVICE and WEEK_ARGS (more arguments for ladder.week) can be set.
set -u
W=${WORKDIR:-/workspace}
R=$W/LM-Research
L=$W/logs
MIN=${1:-130}
SEEDS=${SEEDS:-0 1 2 3 4}
NAME=rung0-week
cd "$R" || exit 1
say() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee "$L/status" >> "$L/step.log"; }
stop_pod() {       # keeps the pod's disk
  touch "$L/stopped"
  if [ -n "${STOP_COMMAND:-}" ]; then $STOP_COMMAND; else runpodctl stop pod "${RUNPOD_POD_ID:-}"; fi >> "$L/step.log" 2>&1
}

# The money first: a timer that stops the pod, started before anything else.
( sleep $((MIN * 60)); python3 pod/export_week.py "runs/$NAME" --partial > "$L/rows-$NAME-so-far.txt" 2>> "$L/step.log"
  say "STOPPED after $MIN minutes, the limit set for this run. The files are on this pod's disk."; stop_pod ) &
date +%s > "$L/started"                 # pod/progress.py counts this run's cost from here
at=$(TZ=America/New_York date -d "+$MIN minutes" +"%-I:%M %p")
echo "This pod stops itself when the week is in, and at $at Eastern at the latest." > "$L/stop-note"
rm -f "$L"/job-hold-*.running "$L/week-collected" "$L/done-$NAME"
cp pod/progress.py "$W/progress.py"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${THREADS:-2} MKL_NUM_THREADS=${THREADS:-2} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

say "RUNNING a week of days and nights on the models of Step 2: a new kind of world each day, the looped core sleeping each night, $(echo $SEEDS | wc -w) seeds"
mkdir -p "runs/$NAME"
touch "$L/job-$NAME.running"
pids=""
for s in $SEEDS; do
  python3 -m ladder.week --models "runs/rung0-full/seed$s/models" --preset "${PRESET:-full}" --device "${DEVICE:-cuda}" --seed "$s" \
    --out "runs/$NAME/seed$s" ${WEEK_ARGS:-} >> "runs/$NAME/seed$s.out" 2>&1 &
  pids="$pids $!"
done
wait $pids
n=$(ls runs/$NAME/seed*/metrics.json 2> /dev/null | wc -l)
python3 pod/export_week.py "runs/$NAME" > "$L/rows-$NAME.txt" 2>> "$L/step.log"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) FINISHED $NAME: $n of $(echo $SEEDS | wc -w) seeds" >> "$L/step.log"
date -u > "$L/done-$NAME"
rm -f "$L/job-$NAME.running"

if [ "$n" -eq 0 ]; then      # nothing to read but the reason: ten minutes for that, then the pod stops
  say "FAILED the week: no seed finished. Seed ${SEEDS%% *} ended with: $(tail -n 1 "runs/$NAME/seed${SEEDS%% *}.out" | cut -c1-240)"
  hold=600; what="failed; its logs were"
else
  say "DONE the week, $n of $(echo $SEEDS | wc -w) seeds. Results: $L/rows-$NAME.txt"
  hold=${COLLECT_SECONDS:-600}; what="is done; results"
fi
waited=0
while [ ! -f "$L/week-collected" ] && [ "$waited" -lt "$hold" ]; do sleep 10; waited=$((waited + 10)); done
say "STOPPED the week $what $([ -f "$L/week-collected" ] && echo collected || echo 'not collected yet'). The files are on this pod's disk."
stop_pod
