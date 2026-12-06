#!/usr/bin/env bash
# Start pod <k> of the study with one command, from the repository root on the pod:
#
#   bash scripts/pod_start.sh <k> <YOUR_COMPUTER_DEVICE_ID> [--phase all|milestone|rest] [--parts 5] [--no-smoke]
#
#   1. software stack of proposal v2 (first time only; scripts/setup_pod.sh)
#   2. Syncthing: this pod's runs/ -> your computer's sync/pod<k> (scripts/syncthing_setup.py)
#   3. smoke test: one short run + sweep under runs/smoke (seed k+100, never used as a result)
#   4. part k of the study (run_part.py k) in the background; it keeps running after you log out
#
# --phase milestone runs only what the progress presentation needs (CURL on all tasks + Cartpole
# ablation) and then stops; later, --phase rest (or all) runs the remaining experiments.
# Run the same command again after a pod restart: finished steps are skipped, finished experiments too,
# and an interrupted training run starts again.
set -euo pipefail
cd "$(dirname "$0")/.."

USAGE="usage: bash scripts/pod_start.sh <part 1-5> <YOUR_COMPUTER_DEVICE_ID> [--phase all|milestone|rest] [--parts N] [--no-smoke]"
if [ $# -lt 2 ]; then
  echo "$USAGE"
  exit 2
fi
PART=$1; LOCAL_ID=$2; shift 2
PARTS=5; SMOKE=1; PHASE=all
while [ $# -gt 0 ]; do
  case "$1" in
    --parts) PARTS=$2; shift 2 ;;
    --phase) PHASE=$2; shift 2 ;;
    --no-smoke) SMOKE=0; shift ;;
    *) echo "unknown option: $1"; echo "$USAGE"; exit 2 ;;
  esac
done
case "$PHASE" in
  all|milestone|rest) ;;
  *) echo "--phase must be all, milestone or rest (got: $PHASE)"; exit 2 ;;
esac
PY=.venv/bin/python
export MUJOCO_GL=egl

echo "== 1/4 software"
if [ -f .venv/setup_ok ]; then
  echo "already set up (.venv/setup_ok exists)"
else
  bash scripts/setup_pod.sh
fi

echo "== 2/4 Syncthing: runs/ -> sync/pod$PART on your computer"
$PY scripts/syncthing_setup.py pod "$PART" --local-id "$LOCAL_ID"

if [ "$SMOKE" = 1 ]; then
  echo "== 3/4 smoke test (a few minutes; runs/smoke, never used as a result)"
  if ! $PY run_part.py "$PART" --parts "$PARTS" --smoke --max_jobs 1; then
    echo "SMOKE TEST FAILED: read the output above. The study was NOT started."
    exit 1
  fi
else
  echo "== 3/4 smoke test skipped (--no-smoke)"
fi

echo "== 4/4 part $PART of $PARTS, phase $PHASE, in the background"
mkdir -p runs/pod_logs
LOG="runs/pod_logs/part${PART}_of_${PARTS}.log"
RUNNING="run_part.py $PART --parts $PARTS --phase"    # matches this part in any phase, never the smoke test
if pgrep -f "$RUNNING" >/dev/null 2>&1; then
  echo "part $PART is already running; not starting it twice"
else
  echo "---- $(date -Is) pod_start.sh $PART --phase $PHASE" >> "$LOG"
  setsid nohup $PY run_part.py "$PART" --parts "$PARTS" --phase "$PHASE" >> "$LOG" 2>&1 < /dev/null &
  sleep 5
  if pgrep -f "$RUNNING" >/dev/null 2>&1; then
    echo "started"
  else
    echo "run_part.py is no longer running (everything done, or it stopped). The end of $LOG:"
    tail -n 30 "$LOG"
  fi
fi

cat <<EOF

Pod $PART is running part $PART of $PARTS (phase $PHASE).
  follow the output:   tail -f $LOG
  progress:            $PY run_part.py --status $PART --parts $PARTS
  status file:         STUDY_STATUS.md (this pod's block; a copy syncs to your sync/pod$PART/status/)
  GPU:                 nvidia-smi
  sync:                $PY scripts/syncthing_setup.py status
You can log out; the study and Syncthing keep running. If the pod restarts, run this command again.
EOF
