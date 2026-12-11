#!/bin/bash
# Step 11 at full size: what a core of this size can hold, and whether more sleep gets a sleeping core there.
# Two runs side by side, on a pod where runs/rung0-full (seeds 0-4) is finished:
#
#   rung0-all    one looped core per seed trained from the start on home and the six kinds of the week (ladder.run --family all),
#                then asked the week's morning questions (runs/rung0-all-week): the most a core of this size holds
#   rung0-long   Step 2's core through the rehearsed week again, then six nights more with nothing new and the whole week
#                rehearsed (ladder.week --arms long)
#
#   nohup bash pod/ceiling.sh [MINUTES] > /workspace/logs/ceiling.out 2>&1 &
#
# The pod is stopped MINUTES after this starts (default 150) whatever has happened; COLLECT_SECONDS (default ten minutes) after both
# runs are in; or at once when logs/ceiling-collected appears. Results: logs/rows-rung0-long.txt, logs/rows-rung0-all-week.txt
# (pod/export_week.py) and logs/rows-rung0-all.txt (pod/export_rows.py: the usual tests of the core trained on everything).
# SEEDS, PRESET, DEVICE, ALL_ARGS (arguments for ladder.run), LONG_ARGS (more arguments for ladder.week) and THREADS (CPU threads
# a process, 2 unless set: 1 where there are fewer cores than processes) can be set.
set -u
W=${WORKDIR:-/workspace}
R=$W/LM-Research
L=$W/logs
MIN=${1:-150}
SEEDS=${SEEDS:-0 1 2 3 4}
ALL_ARGS=${ALL_ARGS:---family all --learners looped-3 --sleep-steps 0}
cd "$R" || exit 1
say() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee "$L/status" >> "$L/step.log"; }
stop_pod() {       # keeps the pod's disk
  touch "$L/stopped"
  if [ -n "${STOP_COMMAND:-}" ]; then $STOP_COMMAND; else runpodctl stop pod "${RUNPOD_POD_ID:-}"; fi >> "$L/step.log" 2>&1
}

# The money first: a timer that stops the pod, started before anything else.
( sleep $((MIN * 60)); python3 pod/export_week.py runs/rung0-long --partial > "$L/rows-rung0-long-so-far.txt" 2>> "$L/step.log"
  say "STOPPED after $MIN minutes, the limit set for this run. The files are on this pod's disk."; stop_pod ) &
date +%s > "$L/started"                 # pod/progress.py counts this run's cost from here
at=$(TZ=America/New_York date -d "+$MIN minutes" +"%-I:%M %p")
echo "This pod stops itself when both runs are in, and at $at Eastern at the latest." > "$L/stop-note"
rm -f "$L"/job-hold-*.running "$L/ceiling-collected" "$L/done-rung0-long" "$L/done-rung0-all" "$L/done-rung0-all-week"
cp pod/progress.py "$W/progress.py"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${THREADS:-2} MKL_NUM_THREADS=${THREADS:-2} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
many=$(echo $SEEDS | wc -w)

say "RUNNING Step 11, $many seeds each: one core trained on home and all six kinds at once, and the rehearsed week followed by six nights with nothing new"

(                                       # the longer sleep
  mkdir -p runs/rung0-long
  touch "$L/job-rung0-long.running"
  pids=""
  for s in $SEEDS; do
    python3 -m ladder.week --models "runs/rung0-full/seed$s/models" --preset "${PRESET:-full}" --device "${DEVICE:-cuda}" --seed "$s" \
      --arms long --out "runs/rung0-long/seed$s" ${LONG_ARGS:-} >> "runs/rung0-long/seed$s.out" 2>&1 &
    pids="$pids $!"
  done
  wait $pids
  python3 pod/export_week.py runs/rung0-long > "$L/rows-rung0-long.txt" 2>> "$L/step.log"
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) FINISHED rung0-long: $(ls runs/rung0-long/seed*/metrics.json 2> /dev/null | wc -l) of $many seeds" >> "$L/step.log"
  date -u > "$L/done-rung0-long"
  rm -f "$L/job-rung0-long.running"
) &
a=$!

(                                       # the ceiling: train on everything, then the week's morning questions
  bash pod/add_job.sh rung0-all "$SEEDS" $ALL_ARGS
  mkdir -p runs/rung0-all-week
  touch "$L/job-rung0-all-week.running"
  pids=""
  for s in $SEEDS; do
    if [ -s "runs/rung0-all/seed$s/models/looped-3.pt" ]; then       # the pair needs its other member: Step 2's fast weights of the same seed
      cp "runs/rung0-full/seed$s/models/fast-rls.pt" "runs/rung0-all/seed$s/models/fast-rls.pt"
      python3 -m ladder.week --models "runs/rung0-all/seed$s/models" --preset "${PRESET:-full}" --device "${DEVICE:-cuda}" --seed "$s" \
        --arms '' --out "runs/rung0-all-week/seed$s" >> "runs/rung0-all-week/seed$s.out" 2>&1 &
      pids="$pids $!"
    fi
  done
  wait $pids
  python3 pod/export_week.py runs/rung0-all-week > "$L/rows-rung0-all-week.txt" 2>> "$L/step.log"
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) FINISHED rung0-all-week: $(ls runs/rung0-all-week/seed*/metrics.json 2> /dev/null | wc -l) of $many seeds" >> "$L/step.log"
  date -u > "$L/done-rung0-all-week"
  rm -f "$L/job-rung0-all-week.running"
) &
b=$!
wait $a $b

n=$(ls runs/rung0-long/seed*/metrics.json 2> /dev/null | wc -l)
m=$(ls runs/rung0-all-week/seed*/metrics.json 2> /dev/null | wc -l)
if [ "$n" -eq 0 ] && [ "$m" -eq 0 ]; then      # nothing to read but the reason: ten minutes for that, then the pod stops
  say "FAILED Step 11: no seed finished in either run. The longer sleep ended with: $(tail -n 1 "runs/rung0-long/seed${SEEDS%% *}.out" | cut -c1-160) The training ended with: $(tail -n 1 "runs/rung0-all/seed${SEEDS%% *}.out" | cut -c1-160)"
  hold=600; what="failed; its logs were"
else
  say "DONE Step 11: the longer sleep $n of $many seeds, the core trained on everything $m of $many seeds. Results: $L/rows-rung0-long.txt, $L/rows-rung0-all-week.txt, $L/rows-rung0-all.txt"
  hold=${COLLECT_SECONDS:-600}; what="is done; results"
fi
waited=0
while [ ! -f "$L/ceiling-collected" ] && [ "$waited" -lt "$hold" ]; do sleep 10; waited=$((waited + 10)); done
say "STOPPED Step 11 $what $([ -f "$L/ceiling-collected" ] && echo collected || echo 'not collected yet'). The files are on this pod's disk."
stop_pod
