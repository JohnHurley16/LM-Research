#!/bin/bash
# Another run on a pod that is already busy with one (pod/run_step.sh), side by side with it.
#
#   nohup bash pod/add_job.sh NAME "SEEDS" [arguments for ladder.run] > /dev/null 2>&1 &
#   e.g.  bash pod/add_job.sh rung0-wide "0 1 2" --family wide
#
# The pod stays up until every run added this way has finished. Each leaves its results in
# logs/rows-NAME.txt. After a restart of the container, run_step.sh starts unfinished ones again.
set -u
W=${WORKDIR:-/workspace}
R=$W/LM-Research
L=$W/logs
NAME=$1
SEEDS=$2
shift 2
OUT=$R/runs/$NAME
mkdir -p "$OUT"
cd "$R" || exit 1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${THREADS:-2} MKL_NUM_THREADS=${THREADS:-2} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
touch "$L/job-$NAME.running"
grep -q "^$NAME|" "$L/jobs" 2> /dev/null || echo "$NAME|$SEEDS|$*" >> "$L/jobs"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) ADDED $NAME, seeds $SEEDS: $*" >> "$L/step.log"
pids=""
for s in $SEEDS; do
  python3 -m ladder.run --rung "${RUNG:-0}" --preset "${PRESET:-full}" --device "${DEVICE:-cuda}" --seed "$s" --reuse "$@" --out "$OUT/seed$s" >> "$OUT/seed$s.out" 2>&1 &
  pids="$pids $!"
done
wait $pids
n=$(ls "$OUT"/seed*/metrics.json 2> /dev/null | wc -l)
if [ "$n" -ge 2 ]; then
  python3 -m ladder.report "$OUT" >> "$L/step.log" 2>&1
  python3 pod/export_rows.py "$OUT/metrics_mean_std.json" > "$L/rows-$NAME.txt" 2>> "$L/step.log"
elif [ "$n" -eq 1 ]; then
  python3 pod/export_rows.py "$(ls "$OUT"/seed*/metrics.json)" > "$L/rows-$NAME.txt" 2>> "$L/step.log"
fi
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) FINISHED $NAME: $n of $(echo $SEEDS | wc -w) seeds" >> "$L/step.log"
date -u > "$L/done-$NAME"
rm -f "$L/job-$NAME.running"
