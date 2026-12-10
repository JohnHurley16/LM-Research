#!/bin/bash
# A few lines on where a run stands, for whoever checks in on the pod.
W=${WORKDIR:-/workspace}
L=$W/logs
OUT=$W/LM-Research/runs/${RUN_NAME:-rung0-full}
echo "now $(date -u +%Y-%m-%dT%H:%M:%SZ) $(date +%s)"
echo "status $(cat "$L/status" 2> /dev/null)"
grep -h WARNING "$L/step.log" 2> /dev/null | tail -n 1
[ -f "$L/started" ] && echo "started $(cat "$L/started")"
[ -f "$L/launched" ] && echo "launched $(cat "$L/launched")"
[ -f "$L/speed.txt" ] && echo "speed $(tr '\n' ' ' < "$L/speed.txt")"
for d in "$OUT"/seed*/; do
  f=$d/log.txt
  [ -f "$f" ] || continue
  echo "$(basename "$d"): $(grep -c '^training ' "$f") learners started, $(grep -c '^tested ' "$f") tested, $(grep -c '^slept ' "$f") slept, metrics $([ -f "$d/metrics.json" ] && echo yes || echo no) | $(grep -E '^training |step ' "$f" | tail -n 1 | sed 's/  */ /g' | cut -c1-100)"
done
grep -l -i -E 'Traceback|out of memory' "$OUT"/seed*.out 2> /dev/null | sed 's/^/error in /'
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2> /dev/null
