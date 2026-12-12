#!/bin/bash
# One job of ladder.week on a pod: every seed side by side, then the rows. It stops nothing: pod/session.sh owns the pod.
#
#   bash pod/weekjob.sh NAME [arguments for ladder.week]
#   bash pod/weekjob.sh rung0-bank --arms bank,bank-pure
#   MODELS=runs/rung0-all-x2 bash pod/weekjob.sh rung0-all-x2-week --arms '' --core looped-3-x2
#   EXPERTS=runs/rung0-bank bash pod/weekjob.sh rung0-bank-shared --arms bank-pure --choose rate=0.01,heat=1
#
# Each seed reads its models from $MODELS/seedN/models (default runs/rung0-full); where that folder has no fast weights,
# Step 2's of the same seed are copied in, since the pair needs them. Results: runs/NAME, logs/rows-NAME.txt (pod/export_week.py)
# and logs/done-NAME. While it runs, python3 pod/export_week.py runs/NAME --partial gives the nights every seed has finished.
# EXPERTS names an earlier run of this kind whose banks kept their sleepers: each seed loads its own (EXPERTS/seedN/experts)
# instead of sleeping, so the same bank is asked again at the price of the mornings. SEEDS, PRESET, DEVICE and THREADS can be set.
set -u
W=${WORKDIR:-/workspace}
R=$W/LM-Research
L=$W/logs
NAME=$1
shift
SEEDS=${SEEDS:-0 1 2 3 4}
MODELS=${MODELS:-runs/rung0-full}
cd "$R" || exit 1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${THREADS:-2} MKL_NUM_THREADS=${THREADS:-2} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "runs/$NAME"
rm -f "$L/done-$NAME"
touch "$L/job-$NAME.running"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) ADDED $NAME, seeds $SEEDS, models $MODELS${EXPERTS:+, experts kept by $EXPERTS}: $*" >> "$L/step.log"
pids=""
for s in $SEEDS; do
  m="$MODELS/seed$s/models"
  [ -s "$m/fast-rls.pt" ] || cp "runs/rung0-full/seed$s/models/fast-rls.pt" "$m/fast-rls.pt"
  kept=""
  [ -n "${EXPERTS:-}" ] && kept="--experts $EXPERTS/seed$s/experts"
  python3 -m ladder.week --models "$m" --preset "${PRESET:-full}" --device "${DEVICE:-cuda}" --seed "$s" --out "runs/$NAME/seed$s" "$@" $kept \
    >> "runs/$NAME/seed$s.out" 2>&1 &
  pids="$pids $!"
done
wait $pids
n=$(ls "runs/$NAME"/seed*/metrics.json 2> /dev/null | wc -l)
python3 pod/export_week.py "runs/$NAME" > "$L/rows-$NAME.txt" 2>> "$L/step.log"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) FINISHED $NAME: $n of $(echo $SEEDS | wc -w) seeds" >> "$L/step.log"
date -u > "$L/done-$NAME"
rm -f "$L/job-$NAME.running"
[ "$n" -gt 0 ]
