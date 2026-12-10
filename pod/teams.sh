#!/bin/bash
# The combined learners (ladder/learners.py: Arbiter, Corrected) at full size, on models that finished runs trained.
# Nothing is trained: each seed loads its models, tests the members and the teams, and sleeps the members.
#
#   nohup bash pod/teams.sh [MINUTES] > /workspace/logs/teams.out 2>&1 &
#
# on a pod where runs/rung0-full (seeds 0-4) and runs/rung0-wide (seeds 0-2) are finished. The pod is stopped
# MINUTES after this starts (default 95) whatever has happened; ten minutes after both runs are in (COLLECT_SECONDS,
# for a pod nobody may be watching: pod/boot.sh waits longer, so that the results are not left on a stopped pod);
# or at once when logs/teams-collected appears. Results: logs/rows-rung0-teams.txt and logs/rows-rung0-teams-wide.txt.
set -u
W=${WORKDIR:-/workspace}
R=$W/LM-Research
L=$W/logs
MIN=${1:-95}
LEARNERS=${LEARNERS:-looped-3,gru,fast-rls}
cd "$R" || exit 1
say() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee "$L/status" >> "$L/step.log"; }
stop_pod() {       # keeps the pod's disk
  touch "$L/stopped"
  if [ -n "${STOP_COMMAND:-}" ]; then $STOP_COMMAND; else runpodctl stop pod "${RUNPOD_POD_ID:-}"; fi >> "$L/step.log" 2>&1
}

# The money first: a timer that stops the pod, started before anything else.
( sleep $((MIN * 60)); say "STOPPED after $MIN minutes, the limit set for this run. The files are on this pod's disk."; stop_pod ) &
date +%s > "$L/started"                 # pod/progress.py counts this run's cost from here
at=$(TZ=America/New_York date -d "+$MIN minutes" +"%-I:%M %p")
echo "This pod stops itself when the runs are in, and at $at Eastern at the latest." > "$L/stop-note"
rm -f "$L"/job-hold-*.running "$L/teams-collected" "$L/done-rung0-teams" "$L/done-rung0-teams-wide"
cp pod/progress.py "$W/progress.py"

for s in 0 1 2 3 4; do                  # each seed's own folder, with a link to the models it trained
  mkdir -p "runs/rung0-teams/seed$s"
  [ -e "runs/rung0-teams/seed$s/models" ] || ln -s "../../rung0-full/seed$s/models" "runs/rung0-teams/seed$s/models"
done
for s in 0 1 2; do
  mkdir -p "runs/rung0-teams-wide/seed$s"
  [ -e "runs/rung0-teams-wide/seed$s/models" ] || ln -s "../../rung0-wide/seed$s/models" "runs/rung0-teams-wide/seed$s/models"
done

say "TESTING the combined learners on the trained models: five seeds of Step 2 and three of Step 3, no training, about 45 minutes"
bash pod/add_job.sh rung0-teams "0 1 2 3 4" --learners "$LEARNERS" &
a=$!
bash pod/add_job.sh rung0-teams-wide "0 1 2" --family wide --learners "$LEARNERS" &
b=$!
wait $a $b

say "DONE the combined learners. Results: $L/rows-rung0-teams.txt and $L/rows-rung0-teams-wide.txt"
waited=0
while [ ! -f "$L/teams-collected" ] && [ "$waited" -lt "${COLLECT_SECONDS:-600}" ]; do sleep 10; waited=$((waited + 10)); done
say "STOPPED the combined learners are done; results $([ -f "$L/teams-collected" ] && echo collected || echo 'not collected yet'). The files are on this pod's disk."
stop_pod
