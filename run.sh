#!/usr/bin/env bash
# Train every (model, task) combination sequentially, each for a fixed budget of
# accumulated optimization time (default 5 h of `training_time_s`).
#
#   bash run.sh                                  # all models x all tasks
#   MODELS=qwen3 bash run.sh                     # one model, all tasks
#   TASKS="tooluse biology" bash run.sh          # all models, two tasks
#   MODELS=olmo3 TASKS=tooluse HOURS=1 bash run.sh
#   HW=h200x4 bash run.sh | HW=h100x8 bash run.sh     # hardware profile (default gh200x4)
#
# Results go to results/<model>/<task>/, one directory per combination.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR=${ENV_DIR:-$HERE/.venv}          # created by env_preparation.sh
MODELS_DIR=${MODELS_DIR:-$HERE/models}   # filled by env_preparation.sh
CACHE_DIR=${CACHE_DIR:-$HERE/.cache}     # compiled kernels (DeepSpeed CPU-Adam, inductor)

# ---------------------------------------------------------------------------
# Models and tasks. MODEL_PATHS maps the short name used in MODELS/output paths
# to a local checkpoint directory. TASKS entries must have matching
# data/<task>_train.json and data/<task>_test.json files.
# ---------------------------------------------------------------------------
declare -A MODEL_PATHS=(
  [qwen3]=$MODELS_DIR/Qwen3-8B
  [olmo3]=$MODELS_DIR/Olmo-3-7B-Instruct
)
MODELS=${MODELS:-"qwen3 olmo3"}
TASKS=${TASKS:-"tooluse chemistry biology physics material"}

# ---------------------------------------------------------------------------
# Budget and schedule
# ---------------------------------------------------------------------------
HOURS=${HOURS:-5}                  # budget on accumulated optimization time, not wall clock
MAX_STEPS=${MAX_STEPS:-100000}     # effectively unbounded; HOURS is the terminator
LR=${LR:-1e-5}
MIN_LR=${MIN_LR:-1e-6}
LR_DECAY_STEPS=${LR_DECAY_STEPS:-200}
WARMUP_STEPS=${WARMUP_STEPS:-10}

# ---------------------------------------------------------------------------
# Sampling and evaluation
# ---------------------------------------------------------------------------
# Hardware profile (HW). The optimization problem is identical in every profile:
# GLOBAL_BATCH_SIZE problems x ROLLOUTS rollouts per step, split evenly over the
# ranks (local batch = 32/NPROC). Every loss term is normalized by the GLOBAL token
# count (x world, then DeepSpeed's rank average), so the gradient does not depend
# on NPROC or on LOSS_MICRO_BATCH; only per-GPU memory and speed change.
#   gh200x4  4x GH200 (96/144 GB) - the paper's setting   local batch 8
#   h200x4   4x H200  (141 GB)                             local batch 8
#   h100x8   8x H100  (80 GB)                              local batch 4
HW=${HW:-gh200x4}
case "$HW" in
  gh200x4|h200x4) HW_NPROC=4; HW_GPUS=0,1,2,3 ;;
  h100x8)         HW_NPROC=8; HW_GPUS=0,1,2,3,4,5,6,7 ;;
  *) echo "Unknown HW='$HW'. Use gh200x4, h200x4 or h100x8." >&2; exit 1 ;;
esac
GLOBAL_BATCH_SIZE=32               # fixed across profiles; do not change per machine
ROLLOUTS=${ROLLOUTS:-8}
LOSS_MICRO_BATCH=${LOSS_MICRO_BATCH:-4}
GPUS=${GPUS:-$HW_GPUS}             # override to pick physical devices, e.g. GPUS=4,5,6,7
EVAL_GPU=${EVAL_GPU:-$GPUS}
EVAL_GPU_MEM=${EVAL_GPU_MEM:-0.35} # co-resident vLLM eval share; lower it if H100 runs out of memory
VAL_EVERY=${VAL_EVERY:-1}
VAL_N=${VAL_N:-16}
TEMPERATURE=${TEMPERATURE:-1.0}
TOP_P=${TOP_P:-1.0}
VAL_TEMPERATURE=${VAL_TEMPERATURE:-0.6}
VAL_TOP_P=${VAL_TOP_P:-0.95}
BASE_PORT=${BASE_PORT:-29840}      # each combination gets its own port

# ---------------------------------------------------------------------------
# Token lengths. Prompt/reprompt ceilings follow the SDPO reference. Generation
# caps are kept task-sized: an 8192 response cap turns the rare non-terminating
# generation into a multi-minute stall in both rollouts and the co-resident eval.
# ---------------------------------------------------------------------------
MAX_PROMPT_TOKENS=${MAX_PROMPT_TOKENS:-2048}
MAX_ROLLOUT_TOKENS=${MAX_ROLLOUT_TOKENS:-1024}
MAX_REPROMPT_TOKENS=${MAX_REPROMPT_TOKENS:-10240}
EVAL_MAX_MODEL_LEN=${EVAL_MAX_MODEL_LEN:-4096}
ROLLOUT_CHUNK=${ROLLOUT_CHUNK:-2}
# Tool-use answers are short; multiple-choice tasks need room for a reasoning trace.
VAL_MAX_TOKENS_TOOLUSE=${VAL_MAX_TOKENS_TOOLUSE:-512}
VAL_MAX_TOKENS_MCQ=${VAL_MAX_TOKENS_MCQ:-1024}

# ---------------------------------------------------------------------------
# Objective:  L = (1-rho)*(L_cur + lambda_neg*L_neg) + rho*L_temp + lambda_ce*L_ce
# ---------------------------------------------------------------------------
TEMPORAL=${TEMPORAL:-1}
RHO_CYC_MIN=${RHO_CYC_MIN:-0.3}
RHO_CYC_MAX=${RHO_CYC_MAX:-0.5}
RHO_CYC_PERIOD=${RHO_CYC_PERIOD:-5}
TEMP_REPLAY_MULT=${TEMP_REPLAY_MULT:-1}
CACHE_TOPK=${CACHE_TOPK:-32}
REFRESH_INTERVAL=${REFRESH_INTERVAL:-4}
TAU_SUCC=${TAU_SUCC:-0.5}
CACHE_SEED=${CACHE_SEED:-1}
CACHE_SEED_N=${CACHE_SEED_N:-128}
CACHE_REFRESH_EVERY=${CACHE_REFRESH_EVERY:-10}
CACHE_REFRESH_FRAC=${CACHE_REFRESH_FRAC:-0.5}
CACHE_REFRESH_FROM_BEST=${CACHE_REFRESH_FROM_BEST:-1}
CACHE_BETA=${CACHE_BETA:-0.5}
LAMBDA_NEG_HINGE=${LAMBDA_NEG_HINGE:-0.1}
NEG_HINGE_GAMMA=${NEG_HINGE_GAMMA:-0.5}
NEG_HINGE_TAU_P=${NEG_HINGE_TAU_P:-0.0}
LAMBDA_CE=${LAMBDA_CE:-0.1}
ADAPTIVE_CE=${ADAPTIVE_CE:-1}
CE_TAU_TARGET=${CE_TAU_TARGET:-0.6}
CE_REWARD_EMA=${CE_REWARD_EMA:-0.3}
BALANCED_SAMPLER=${BALANCED_SAMPLER:-1}
SINGLE_PER_BATCH=${SINGLE_PER_BATCH:-25}
SAVE_DS_STATE=${SAVE_DS_STATE:-1}

# ---------------------------------------------------------------------------
# Environment. Everything lives inside this folder: .venv, models/, .cache/.
# DeepSpeed CPU-Adam links against -lcurand; the pip package ships only
# libcurand.so.10, so env_preparation.sh adds a libcurand.so symlink in
# .cache/curand and that directory goes on the linker path.
# ---------------------------------------------------------------------------
[ -x "$ENV_DIR/bin/python" ] || { echo "No venv at $ENV_DIR. Run: bash env_preparation.sh" >&2; exit 1; }
CURAND_SRC=$(ls -d "$ENV_DIR"/lib/python3*/site-packages/nvidia/curand/lib 2>/dev/null | head -1)
CURAND_LIB=$CACHE_DIR/curand
export LIBRARY_PATH="$CURAND_LIB${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="${CURAND_SRC:+$CURAND_SRC:}$CURAND_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES=$GPUS
export USER=${USER:-$(id -un 2>/dev/null || echo ftsd)} LOGNAME=${LOGNAME:-${USER:-ftsd}}
export DS_ACCELERATOR=cuda CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$CACHE_DIR/torch_extensions}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$CACHE_DIR/torchinductor}
export HF_HUB_OFFLINE=1                    # models are read from models/ only
export PYTHONPATH=$HERE${PYTHONPATH:+:$PYTHONPATH}
export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"
# Some images put a CUDA forward-compat libcuda (/usr/local/cuda/compat) on
# LD_LIBRARY_PATH; with a newer host driver it fails (cudaGetDeviceCount error 803).
# Drop it only when CUDA does not initialize with it.
if [[ "${LD_LIBRARY_PATH:-}" == *cuda/compat* ]] && \
   ! "$ENV_DIR/bin/python" -c "import torch; torch.cuda.init()" 2>/dev/null; then
  export LD_LIBRARY_PATH=$(tr ':' '\n' <<<"$LD_LIBRARY_PATH" | grep -v 'cuda/compat' | paste -sd: -)
fi
# flash-attn when installed, PyTorch SDPA otherwise (override with ATTN_IMPL)
if [ -z "${ATTN_IMPL:-}" ]; then
  "$ENV_DIR/bin/python" -c "import flash_attn" 2>/dev/null && ATTN_IMPL=flash_attention_2 || ATTN_IMPL=sdpa
fi

MAX_SECONDS=$("$ENV_DIR/bin/python" -c "print(int(float('$HOURS') * 3600))")
NPROC=$("$ENV_DIR/bin/python" -c 'import os; print(len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")))')
[ "$NPROC" = "$HW_NPROC" ] || { echo "HW=$HW expects $HW_NPROC GPUs, got $NPROC (GPUS=$GPUS)" >&2; exit 1; }
(( GLOBAL_BATCH_SIZE % NPROC == 0 )) || { echo "global batch $GLOBAL_BATCH_SIZE not divisible by $NPROC GPUs" >&2; exit 1; }

# --- validate the requested combinations before launching anything ----------
for model in $MODELS; do
  [ -n "${MODEL_PATHS[$model]:-}" ] || { echo "Unknown model '$model'. Known: ${!MODEL_PATHS[*]}" >&2; exit 1; }
  [ -d "${MODEL_PATHS[$model]}" ]   || { echo "Model directory missing: ${MODEL_PATHS[$model]}" >&2; exit 1; }
done
for task in $TASKS; do
  for split in train test; do
    [ -f "$HERE/data/${task}_${split}.json" ] || { echo "Missing data/${task}_${split}.json" >&2; exit 1; }
  done
done

n_total=$(( $(wc -w <<<"$MODELS") * $(wc -w <<<"$TASKS") ))
echo "=========================================================="
echo "Models : $MODELS"
echo "Tasks  : $TASKS"
echo "Runs   : $n_total, each ${HOURS}h of accumulated optimization time"
echo "GPUs   : $GPUS (HW=$HW, NPROC=$NPROC, attention=$ATTN_IMPL)"
echo "Batch  : global $GLOBAL_BATCH_SIZE x $ROLLOUTS rollouts, local $((GLOBAL_BATCH_SIZE / NPROC)) per GPU"
echo "=========================================================="

idx=0
for model in $MODELS; do
  for task in $TASKS; do
    idx=$((idx + 1))
    MODEL_PATH=${MODEL_PATHS[$model]}
    OUTPUT=${OUTPUT_ROOT:-$HERE/results}/$model/$task
    PORT=$((BASE_PORT + idx))
    if [ "$task" = "tooluse" ]; then
      VAL_MAX_TOKENS=$VAL_MAX_TOKENS_TOOLUSE
    else
      VAL_MAX_TOKENS=$VAL_MAX_TOKENS_MCQ
    fi

    if [ -f "$OUTPUT/COMPLETED" ] && [ "${FORCE:-0}" != "1" ]; then
      echo "[$idx/$n_total] skip $model/$task (already completed; FORCE=1 to rerun)"
      continue
    fi
    mkdir -p "$OUTPUT"

    FLAGS=()
    [ "$TEMPORAL" = "1" ] && FLAGS+=(--temporal) || FLAGS+=(--no-temporal)
    [ "$CACHE_SEED" = "1" ] && FLAGS+=(--cache-seed) || FLAGS+=(--no-cache-seed)
    [ "${LOOP_TRUNCATE:-1}" = "1" ] && FLAGS+=(--loop-truncate) || FLAGS+=(--no-loop-truncate)
    [ "$BALANCED_SAMPLER" = "1" ] && FLAGS+=(--balanced-sampler) || FLAGS+=(--no-balanced-sampler)
    [ "$CACHE_REFRESH_FROM_BEST" = "1" ] && FLAGS+=(--cache-refresh-from-best) || FLAGS+=(--no-cache-refresh-from-best)
    [ "$SAVE_DS_STATE" = "1" ] && FLAGS+=(--save-ds-state) || FLAGS+=(--no-save-ds-state)
    [ "$ADAPTIVE_CE" = "1" ] && FLAGS+=(--adaptive-ce) || FLAGS+=(--no-adaptive-ce)

    echo "[$idx/$n_total] $model/$task -> $OUTPUT (port $PORT)"
    set +e
    "$ENV_DIR/bin/torchrun" --standalone --nnodes=1 --nproc-per-node="$NPROC" \
      --master-port="$PORT" "$HERE/train.py" \
      --model "$MODEL_PATH" \
      --data "$HERE/data/${task}_train.json" \
      --val-data "$HERE/data/${task}_test.json" \
      --output "$OUTPUT" \
      --global-batch-size "$GLOBAL_BATCH_SIZE" --rollouts "$ROLLOUTS" --loss-micro-batch "$LOSS_MICRO_BATCH" \
      --deepspeed "$HERE/ds_zero1.json" \
      --learning-rate "$LR" --min-lr "$MIN_LR" \
      --warmup-steps "$WARMUP_STEPS" --lr-decay-steps "$LR_DECAY_STEPS" \
      --max-training-seconds "$MAX_SECONDS" --max-steps "$MAX_STEPS" \
      --eval-gpu "$EVAL_GPU" --eval-gpu-memory-utilization "$EVAL_GPU_MEM" \
      --val-every-steps "$VAL_EVERY" --val-n "$VAL_N" \
      --val-temperature "$VAL_TEMPERATURE" --val-top-p "$VAL_TOP_P" \
      --temperature "$TEMPERATURE" --top-p "$TOP_P" \
      --rho-cyc-min "$RHO_CYC_MIN" --rho-cyc-max "$RHO_CYC_MAX" --rho-cyc-period "$RHO_CYC_PERIOD" \
      --temp-replay-mult "$TEMP_REPLAY_MULT" --cache-topk "$CACHE_TOPK" \
      --refresh-interval "$REFRESH_INTERVAL" --tau-succ "$TAU_SUCC" \
      --cache-seed-n "$CACHE_SEED_N" --cache-beta "$CACHE_BETA" \
      --cache-refresh-every "$CACHE_REFRESH_EVERY" --cache-refresh-frac "$CACHE_REFRESH_FRAC" \
      --lambda-neg-hinge "$LAMBDA_NEG_HINGE" --neg-hinge-gamma "$NEG_HINGE_GAMMA" \
      --neg-hinge-tau-p "$NEG_HINGE_TAU_P" \
      --lambda-ce "$LAMBDA_CE" --ce-tau-target "$CE_TAU_TARGET" --ce-reward-ema "$CE_REWARD_EMA" \
      --single-per-batch "$SINGLE_PER_BATCH" \
      --max-prompt-tokens "$MAX_PROMPT_TOKENS" --max-rollout-tokens "$MAX_ROLLOUT_TOKENS" \
      --max-reprompt-tokens "$MAX_REPROMPT_TOKENS" --val-max-tokens "$VAL_MAX_TOKENS" \
      --eval-max-model-len "$EVAL_MAX_MODEL_LEN" --rollout-chunk "$ROLLOUT_CHUNK" \
      --attn-implementation "$ATTN_IMPL" \
      "${FLAGS[@]}" "$@" > "$OUTPUT/train.log" 2>&1
    rc=$?
    set -e

    if [ $rc -eq 0 ]; then
      touch "$OUTPUT/COMPLETED"
      echo "[$idx/$n_total] done: $(tail -1 "$OUTPUT/train.log" | cut -c1-160)"
    else
      echo "[$idx/$n_total] FAILED (exit $rc); see $OUTPUT/train.log" >&2
      [ "${STOP_ON_FAIL:-0}" = "1" ] && exit $rc
    fi
    # let GPU memory drain before the next combination starts
    sleep 20
  done
done

echo "=========================================================="
echo "All requested combinations finished."
for model in $MODELS; do
  for task in $TASKS; do
    f=${OUTPUT_ROOT:-$HERE/results}/$model/$task/validation_metrics.jsonl
    if [ -f "$f" ]; then
      printf "  %-7s %-10s %s\n" "$model" "$task" \
        "$("$ENV_DIR/bin/python" -c "
import json,sys
rows=[json.loads(l) for l in open('$f')]
b=max(rows, key=lambda r: r['avg_at_n'])
print(f\"best avg@{b['n'] if 'n' in b else ''} {b['best_avg_at_n']:.2f} @ step {b['best_step']} ({len(rows)} evals)\")" 2>/dev/null || echo "unreadable")"
    else
      printf "  %-7s %-10s no results\n" "$model" "$task"
    fi
  done
done
echo "=========================================================="
