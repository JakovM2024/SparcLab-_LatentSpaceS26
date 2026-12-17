#!/usr/bin/env bash
# Train the wm2 pipeline (DINO-WM world model -> margin -> value) on data from the physical rig.
# Same settings as run_wm2_pipeline.sh. Leaves out the steps that simulate the sim pendulum:
# check_dino_wm.py (torque test against sim physics), safety_filter.py and diagnose_policy.py
# (closed loop in the sim env). On the rig, evaluation = ROADMAP Phase 3 deployment ladder.
#
#   bash run_real_pipeline.sh                    # full run
#   SMOKE=1 bash run_real_pipeline.sh            # few iterations: checks that everything runs
#   SESSIONS="data/real/raw/20261214_*" bash run_real_pipeline.sh
#   ALLOW_UNCHECKED=1 bash run_real_pipeline.sh  # also use sessions without an end-of-session check
#   SESSIONS="data/real/raw/20261214_*" EVAL_SESSIONS="data/real/raw/20261215_1200*" bash run_real_pipeline.sh
#       -> trains on SESSIONS and evaluates (eval_real.py) on the held-out EVAL_SESSIONS.
#          Keep EVAL_SESSIONS out of SESSIONS. Without EVAL_SESSIONS it evaluates on the training data.
#
# Detached: setsid nohup bash run_real_pipeline.sh > data/runs/pipeline_real.log 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1        # live log output when detached
PY=${PY:-venv/bin/python}
SESSIONS=${SESSIONS:-data/real/raw/*}
NAME=${NAME:-real}
DATA=data/real/trajectories
TOKENS=data/real/dino_tokens
WM=data/models/dynamics_${NAME}.pt
MARGIN=data/models/margin_${NAME}.pt
HORIZON=${HORIZON:-16}          # 0.53 s at 30 Hz, as wm2

if [[ "${SMOKE:-0}" == "1" ]]; then
    WM_ITERS=500; MARGIN_EPOCHS=2; VALUE_STEPS=2000; NAME="${NAME}_smoke"
    WM=data/models/dynamics_${NAME}.pt; MARGIN=data/models/margin_${NAME}.pt
else
    WM_ITERS=${WM_ITERS:-50000}; MARGIN_EPOCHS=${MARGIN_EPOCHS:-50}; VALUE_STEPS=${VALUE_STEPS:-120000}
fi
stamp() { echo; echo "=== $(date '+%a %H:%M:%S')  $*"; }
mkdir -p data/models data/runs

stamp "0/5 merge raw sessions: $SESSIONS"
rm -f $DATA/*_policy.npz $TOKENS/*_policy.npz     # stale outputs from older merges would be picked up too
CHECK_ARG="--require-check"; [[ "${ALLOW_UNCHECKED:-0}" == "1" ]] && CHECK_ARG=""
$PY rig/merge_real.py $SESSIONS --keep-full --out-dir $DATA $CHECK_ARG

stamp "1/5 cache DINO tokens (256 px frames)"
$PY cache_features.py --data-dir $DATA --out-dir $TOKENS --obs-key obs_full

stamp "2/5 world model ($WM_ITERS iterations)"
$PY train_dynamics.py --tokens-dir $TOKENS --wm-iters $WM_ITERS --out $WM --run-name $NAME

stamp "3/5 margin"
$PY train_margin.py --tokens-dir $TOKENS --wm-path $WM --lr 1e-4 --hidden-size 512 --bound 1 \
    --hinge-delta 0 --lambda-hinge 1 --lambda-rank 0.1 --lambda-gp 10 --beta 0.1 \
    --epochs $MARGIN_EPOCHS --out $MARGIN --run-name $NAME

stamp "4/5 value"
$PY train_value.py --tokens-dir $TOKENS --data-dir $DATA --wm-path $WM \
    --margin $MARGIN --margin-hidden 512 --margin-bound 1 \
    --horizon $HORIZON --buffer-size 100000 --target-noise 0 --policy-delay 1 --explore-std 0.1 \
    --steps $VALUE_STEPS --out-prefix data/models/value_${NAME} --run-name $NAME

if [[ -n "${EVAL_SESSIONS:-}" ]]; then
    stamp "5/5 evaluate on held-out sessions: $EVAL_SESSIONS"
    rm -f data/real_eval/trajectories/*_policy.npz data/real_eval/dino_tokens/*_policy.npz
    $PY rig/merge_real.py $EVAL_SESSIONS --keep-full --out-dir data/real_eval/trajectories $CHECK_ARG
    $PY cache_features.py --data-dir data/real_eval/trajectories --out-dir data/real_eval/dino_tokens --obs-key obs_full
    $PY eval_real.py --name $NAME --tokens-dir data/real_eval/dino_tokens --run-name ${NAME}_heldout \
        --plot data/runs/eval_${NAME}_heldout.png
else
    stamp "5/5 evaluate (on the TRAINING data: optimistic; set EVAL_SESSIONS for a held-out number)"
    $PY eval_real.py --name $NAME --tokens-dir $TOKENS --run-name ${NAME}_train --plot data/runs/eval_${NAME}_train.png
fi

stamp "done: $WM, $MARGIN, data/models/value_${NAME}_*; metrics in data/runs/*_${NAME}*.json"
