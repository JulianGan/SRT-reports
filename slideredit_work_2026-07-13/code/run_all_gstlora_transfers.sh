#!/usr/bin/env bash
set -uo pipefail

ROOT="/mnt/workspace/slideredit_repro"
SCRIPT="$ROOT/tools/run_gstlora_transfer.py"
IMAGE="$ROOT/experiments/gstlora_transfer/inputs/anime_input.png"

source "$ROOT/activate_slideredit_rocm.sh"
unset TRANSFORMERS_CACHE

export PYTHONUNBUFFERED=1

NAMES=(
    "laugh"
    "curly"
    "sad"
    "thicker_lines"
)

PROMPTS=(
    "make the person laugh"
    "make the hair curly"
    "make the person sad"
    "make the lines thicker"
)

if [ ! -f "$SCRIPT" ]; then
    echo "ERROR: missing script: $SCRIPT"
    exit 1
fi

if [ ! -f "$IMAGE" ]; then
    echo "ERROR: missing image: $IMAGE"
    exit 1
fi

echo "============================================================"
echo "GSTLORA TRANSFER BATCH START"
echo "TIME: $(date --iso-8601=seconds)"
echo "IMAGE: $IMAGE"
echo "============================================================"

for INDEX in "${!NAMES[@]}"; do
    NAME="${NAMES[$INDEX]}"
    PROMPT="${PROMPTS[$INDEX]}"

    LOG="$ROOT/logs/gstlora_transfer_${NAME}_$(date +%Y%m%d_%H%M%S).log"
    LATEST="$ROOT/logs/gstlora_transfer_${NAME}.latest_log"

    echo "$LOG" > "$LATEST"

    echo
    echo "============================================================"
    echo "EXPERIMENT $((INDEX + 1))/${#NAMES[@]}"
    echo "NAME: $NAME"
    echo "PROMPT: $PROMPT"
    echo "LOG: $LOG"
    echo "START: $(date --iso-8601=seconds)"
    echo "============================================================"

    set +e

    python "$SCRIPT" \
        --image "$IMAGE" \
        --prompt "$PROMPT" \
        --exp-name "$NAME" \
        --steps 28 \
        --guidance-scale 3.5 \
        --seed 0 \
        --alphas 1.0 0.5 0.0 -0.5 -1.0 \
        --overwrite \
        2>&1 | tee "$LOG"

    RETURN_CODE=${PIPESTATUS[0]}

    set -e

    if [ "$RETURN_CODE" -ne 0 ]; then
        echo
        echo "EXPERIMENT_FAILED=$NAME"
        echo "EXIT_CODE=$RETURN_CODE"
        echo "FAILED_AT=$(date --iso-8601=seconds)"
        exit "$RETURN_CODE"
    fi

    if ! grep -q "GSTLORA_TRANSFER=PASS" "$LOG"; then
        echo
        echo "EXPERIMENT_FAILED=$NAME"
        echo "REASON=PASS_FLAG_MISSING"
        exit 1
    fi

    echo
    echo "EXPERIMENT_PASS=$NAME"
    echo "FINISH: $(date --iso-8601=seconds)"
done

echo
echo "============================================================"
echo "ALL_GSTLORA_TRANSFER_EXPERIMENTS=PASS"
echo "TIME: $(date --iso-8601=seconds)"
echo "============================================================"
