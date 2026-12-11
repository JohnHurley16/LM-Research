#!/bin/bash
# What the pod does when it is started, now that the runs of rung 0 are finished and their models are on its disk.
#
# It starts one job once, by itself, as soon as the pod is up: pod/$JOB.sh, where JOB is set on the pod (teams: the test of the
# combined learners; week: a week of days and nights; ceiling: Step 11; session: a queue of jobs, see pod/session.sh). That works on the
# pod's own machine, and on a machine RunPod has moved the
# pod to. On a moved pod the files may still be arriving when the container starts (they did, on 10 December: the disk was empty
# for a minute), so nothing on the disk is touched until every model the job loads is there and the disk has stopped changing.
# A pod started for any other reason (the job has already been started here, no GPU, no models) waits, and the container's
# command stops it after 30 minutes with nothing running.
#
# The container's command, set on the pod (this file is fetched fresh, so it does not depend on the disk):
#
#   ( sleep 1800; while ps -eo args | grep -Eq 'm ladder[.]|pod/(teams|week|ceiling|session)[.]sh' || find /tmp/arriving -mmin -3 2> /dev/null | grep -q .;
#     do sleep 60; done; [ -f /tmp/keep ] || runpodctl stop pod $RUNPOD_POD_ID ) > /tmp/deadman.log 2>&1 &
#   for i in 1 2 3 4 5 6; do git clone -q --depth 1 -b claude/first-gpu-session https://github.com/JohnHurley16/LM-Research /root/boot
#     > /tmp/clone.log 2>&1 && break; rm -rf /root/boot; sleep 20; done;
#   [ -f /root/boot/pod/boot.sh ] && bash /root/boot/pod/boot.sh > /tmp/boot.out 2>&1; sleep infinity
#
# with JOB and LIMIT_MINUTES in the pod's environment. To keep a started pod up for other work: touch /tmp/keep (it holds for
# this start only).
set -u
W=${WORKDIR:-/workspace}
R=$W/LM-Research
L=$W/logs
BRANCH=${BRANCH:-claude/first-gpu-session}
DEVICE=${DEVICE:-cuda}
LIMIT=${LIMIT_MINUTES:-95}            # the pod is stopped this many minutes after it started, whatever has happened
SETTLE=${SETTLE_SECONDS:-30}          # the disk counts as complete when it has not changed for two of these
ARRIVING=${ARRIVING:-/tmp/arriving}   # kept fresh while files are arriving: the container's command does not stop the pod then
JOB=${JOB:-teams}                     # the job this pod starts once by itself: pod/$JOB.sh, marked by logs/$JOB-launched
MARK=$JOB${JOB_ID:+-$JOB_ID}          # JOB_ID names one start of the job, so that the same job can be started again another day
LAUNCH=${LAUNCH:-bash pod/$JOB.sh}
T0=$(date +%s)

note() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }                    # to the container's own disk
status() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee "$L/status" >> "$L/step.log"; note "$*"; }
models() {       # the trained models the job loads
  if [ "$JOB" = teams ]; then
    for s in 0 1 2 3 4; do for n in looped-3 gru fast-rls; do echo "$R/runs/rung0-full/seed$s/models/$n.pt"; done; done
    for s in 0 1 2; do for n in looped-3 gru fast-rls; do echo "$R/runs/rung0-wide/seed$s/models/$n.pt"; done; done
  else       # week, ceiling: Step 2's looped core and its fast weights
    for s in 0 1 2 3 4; do for n in looped-3 fast-rls; do echo "$R/runs/rung0-full/seed$s/models/$n.pt"; done; done
  fi
}
ALL=$(models | wc -l)
missing() { n=0; for f in $(models); do [ -s "$f" ] || n=$((n + 1)); done; echo "$n"; }

# The files. Wait until the models are all there and the disk has stopped changing. Give up when nothing has
# changed for twenty minutes, or after an hour.
last=""; still=0; waited=0
while :; do
  size=$(du -sb "$W" 2> /dev/null | cut -f1)
  if [ "$size" = "$last" ]; then
    still=$((still + 1))
  else
    still=0
    if [ -n "$last" ]; then touch "$ARRIVING"; note "files are arriving: $size bytes on the disk, $(missing) of $ALL models missing"; fi
  fi
  if [ "$still" -ge 2 ] && [ "$(missing)" -eq 0 ]; then break; fi
  if [ "$((still * SETTLE))" -ge "${GIVE_UP_SECONDS:-1200}" ] || [ "$waited" -ge 3600 ]; then break; fi
  last=$size
  sleep "$SETTLE"
  waited=$((waited + SETTLE))
done
m=$(missing)
if [ "$m" -ne 0 ]; then
  note "NOT STARTED $m of the $ALL trained models the job loads ($JOB) are not on this pod's disk ($W). Nothing was touched."
  exit 0
fi
mkdir -p "$L"

# Once only. A pod started again after the job is started for its files.
if [ -f "$L/$MARK-launched" ]; then
  status "IDLE the job this pod starts by itself ($MARK) was started here earlier ($(cat "$L/$MARK-launched")). Nothing is running; the pod stops itself after 30 minutes."
  exit 0
fi

# The machine: a pod started without its GPU is for reading files.
if [ "$DEVICE" = cuda ] && ! python3 -c "import torch; x = torch.randn(512, 512, device='cuda'); print(float((x @ x).sum()))" > /tmp/cuda.log 2>&1; then
  status "IDLE this pod has no working GPU, so its job ($JOB) was not started: $(tail -n 1 /tmp/cuda.log | cut -c1-160). The pod stops itself after 30 minutes."
  exit 0
fi

# The models: every one has to load.
if ! python3 - $(models) > /tmp/models.log 2>&1 <<'EOF'
import sys, torch
for f in sys.argv[1:]:
    torch.load(f, map_location="cpu")
print(len(sys.argv) - 1, "models load")
EOF
then
  status "IDLE a trained model on this pod's disk does not load, so its job ($JOB) was not started: $(tail -n 1 /tmp/models.log | cut -c1-160)"
  exit 0
fi

# The code of the job.
git config --global --add safe.directory "$R" 2> /dev/null
cd "$R" || exit 0
pulled=0
for i in 1 2 3 4 5 6; do
  if git pull -q --ff-only origin "$BRANCH" > /tmp/pull.log 2>&1; then pulled=1; break; fi
  sleep "${RETRY_SECONDS:-20}"
done
if [ "$pulled" != 1 ] || [ ! -f "pod/$JOB.sh" ]; then
  status "IDLE the code of the job could not be brought to this pod, so its job ($JOB) was not started: $(tail -n 1 /tmp/pull.log | cut -c1-160)"
  exit 0
fi

# The job, with what is left of the limit on its clock (two minutes are counted for the start of the pod itself).
left=$(( LIMIT - 2 - ( $(date +%s) - T0 ) / 60 ))
if [ "$left" -lt 50 ]; then
  status "IDLE only $left of the $LIMIT minutes this pod may run are left, too few for its job ($JOB), so it was not started."
  exit 0
fi
date -u +%Y-%m-%dT%H:%M:%SZ > "$L/$MARK-launched"
COLLECT_SECONDS=${COLLECT_SECONDS:-3600} nohup $LAUNCH "$left" > "$L/$JOB.out" 2>&1 &      # waits to be read until the clock runs out
note "STARTED the job ($JOB) at $(git log --oneline | head -n 1), with $left minutes on its clock"
