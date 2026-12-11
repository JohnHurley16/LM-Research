#!/bin/bash
# A session on a pod: jobs run one after another from a queue, so a pod that has its GPU keeps it from one experiment to the next.
#
#   nohup bash pod/session.sh [MINUTES] > /workspace/logs/session.out 2>&1 &
#
# The queue is the file logs/queue: one command a line, run with `bash -c` from the repo's folder, in the order the lines were
# added. Lines that were there before the session began are not run again. FIRST_JOB, if set, is the session's first line. Add one
# from outside with:
#
#   echo 'bash pod/weekjob.sh rung0-bank --arms bank   # the bank's week' >> /workspace/logs/queue
#
# What follows " # " at the end of a line is what the pod's status says while that job runs (to bash it is a comment).
# Before each job the branch is pulled, so a job can use code that was pushed after the session began.
#
# The pod is stopped MINUTES after the session starts whatever has happened (default 180); IDLE_SECONDS (default 900) after the
# queue ran empty; or as soon as logs/session-end appears and no job is running. A job stops nothing itself.
set -u
W=${WORKDIR:-/workspace}
R=$W/LM-Research
L=$W/logs
MIN=${1:-180}
IDLE=${IDLE_SECONDS:-900}
BRANCH=${BRANCH:-claude/first-gpu-session}
cd "$R" || exit 1
say() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee "$L/status" >> "$L/step.log"; }
stop_pod() {       # keeps the pod's disk
  touch "$L/stopped"
  if [ -n "${STOP_COMMAND:-}" ]; then $STOP_COMMAND; else runpodctl stop pod "${RUNPOD_POD_ID:-}"; fi >> "$L/step.log" 2>&1
}

# The money first: a timer that stops the pod, started before anything else.
( sleep $((MIN * 60)); say "STOPPED after $MIN minutes, the limit set for this session. The files are on this pod's disk."; stop_pod ) &
date +%s > "$L/started"                 # pod/progress.py counts this session's cost from here
at=$(TZ=America/New_York date -d "+$MIN minutes" +"%-I:%M %p")
echo "This pod stops itself when its queue of jobs has been empty for $(( (IDLE + 59) / 60 )) minutes, and at $at Eastern at the latest." > "$L/stop-note"
rm -f "$L/session-end"
touch "$L/queue"
wc -l < "$L/queue" > "$L/queue-done"    # what was queued before this session is not run again
[ -n "${FIRST_JOB:-}" ] && echo "$FIRST_JOB" >> "$L/queue"
say "IDLE a session of at most $MIN minutes has begun; waiting for its first job"

idle=0
while :; do
  total=$(wc -l < "$L/queue")
  consumed=$(cat "$L/queue-done")
  if [ "$consumed" -lt "$total" ]; then
    n=$((consumed + 1))
    cmd=$(sed -n "${n}p" "$L/queue")
    echo "$n" > "$L/queue-done"
    [ -z "$cmd" ] && continue
    pulled=no
    for i in 1 2 3; do git pull -q --ff-only origin "$BRANCH" >> "$L/step.log" 2>&1 && { pulled=yes; break; }; sleep 10; done
    cp pod/progress.py "$W/progress.py"
    label=$cmd
    case "$cmd" in *" # "*) label=${cmd##* # } ;; esac
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) job $n at $(git log --oneline | head -1 | cut -c1-50)$([ $pulled = no ] && echo ' (the pull failed: the code is as it was)'): $cmd" >> "$L/step.log"
    say "RUNNING job $n: $label"
    bash -c "$cmd" > "$L/job-$n.out" 2>&1
    rc=$?
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $n $rc $cmd" >> "$L/jobs-done"
    say "IDLE job $n has ended (exit $rc): $label. Waiting for the next job."
    idle=0
  else
    [ -f "$L/session-end" ] && break
    sleep 10
    idle=$((idle + 10))
    [ "$idle" -ge "$IDLE" ] && break
  fi
done
say "STOPPED the session is over: $(cat "$L/queue-done") lines of the queue were run$([ -f "$L/session-end" ] && echo ', and it was ended from outside' || echo ', and nothing was added for a while'). The files are on this pod's disk."
stop_pod
