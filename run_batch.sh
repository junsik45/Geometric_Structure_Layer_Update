#!/usr/bin/env bash
set -euo pipefail

PY=python
SCRIPT=pythia_diag-Large.py
OUTDIR=results_v2
mkdir -p "$OUTDIR"

# -----------------------------
# datasets to sweep
# -----------------------------
TEXT_SOURCES=(
  "wikitext"
  "fineweb-edu"
  # "c4"
  # "tinystories"
  # "openwebtext"
)

# -----------------------------
# shared data params
# -----------------------------
TRAIN_TEXTS=2000
TEST_TEXTS=500
SEQ_LEN=192
SAMPLES_PER_TEXT=8
BATCH_TEXTS=8

ANCHORS=2000
KFIT=64
M_INTERP=1
TEMP=0.01

USE_SKLEARN=""
PSD_FLAG="--psd"

# -----------------------------
# device / dtype
# -----------------------------
DEVICE="cuda"
DTYPE="auto"
HEAD_DEVICE="cpu"

# -----------------------------
# KL / head metrics
# -----------------------------
WITH_KL=${WITH_KL:-1}
HEAD_TOPK=${HEAD_TOPK:-20}
HEAD_TEMP=${HEAD_TEMP:-1.0}

# -----------------------------
# seeds / layers
# -----------------------------
SEEDS=(0 1 2 3 4)

LAYERS_DISTIL=(0 1 2 3 4)
LAYERS_PYTHIA=(0 1 2 3 4 5)
# LAYERS_PYTHIA=(0 1 2 3 4 5 7 9 11 13 15)
LAYERS_MAMBA=(1 8 10 14 21 22 23)
RANKS_MAMBA=(64 72 96)

# -----------------------------
# helpers
# -----------------------------
ts() { date +"%Y-%m-%d_%H-%M-%S"; }

tag_model() {
  echo "$1" | tr '/' '_'
}

tag_source() {
  echo "$1" | tr '/ ' '__' | tr '-' '_'
}

make_cfg_tag() {
  echo "tr${TRAIN_TEXTS}_te${TEST_TEXTS}_sl${SEQ_LEN}_sp${SAMPLES_PER_TEXT}_bt${BATCH_TEXTS}_a${ANCHORS}_kf${KFIT}"
}

write_config_file() {
  local cfg_dir="$1"
  mkdir -p "$cfg_dir"
  cat > "${cfg_dir}/config.txt" <<EOF
timestamp=$(ts)
SCRIPT=$SCRIPT
PY=$PY
OUTDIR=$OUTDIR

TRAIN_TEXTS=$TRAIN_TEXTS
TEST_TEXTS=$TEST_TEXTS
SEQ_LEN=$SEQ_LEN
SAMPLES_PER_TEXT=$SAMPLES_PER_TEXT
BATCH_TEXTS=$BATCH_TEXTS

ANCHORS=$ANCHORS
KFIT=$KFIT
M_INTERP=$M_INTERP
TEMP=$TEMP

DEVICE=$DEVICE
DTYPE=$DTYPE
HEAD_DEVICE=$HEAD_DEVICE

WITH_KL=$WITH_KL
HEAD_TOPK=$HEAD_TOPK
HEAD_TEMP=$HEAD_TEMP

PSD_FLAG=$PSD_FLAG
USE_SKLEARN=$USE_SKLEARN

SEEDS=${SEEDS[*]}
LAYERS_DISTIL=${LAYERS_DISTIL[*]}
LAYERS_PYTHIA=${LAYERS_PYTHIA[*]}
LAYERS_MAMBA=${LAYERS_MAMBA[*]}
RANKS_MAMBA=${RANKS_MAMBA[*]}
TEXT_SOURCES=${TEXT_SOURCES[*]}
EOF
}

run_one () {
  local text_source="$1"
  local model="$2"
  local layer="$3"
  local seed="$4"
  local kfit="$5"
  local mode="$6"      # diag | unitary | lr
  local rank="${7:-}"

  local model_tag source_tag cfg_tag
  model_tag="$(tag_model "$model")"
  source_tag="$(tag_source "$text_source")"
  cfg_tag="$(make_cfg_tag)"

  local subdir="${OUTDIR}/${source_tag}/${cfg_tag}/${model_tag}/L${layer}/k${kfit}/${mode}"
  [[ "$mode" == "lr" ]] && subdir="${subdir}/r${rank}"
  mkdir -p "$subdir"

  local base="${source_tag}_seed${seed}"
  local out_npz="${subdir}/${base}.npz"
  local log="${subdir}/${base}.log"

  if [[ -f "$out_npz" ]]; then
    echo "[skip] $out_npz"
    return 0
  fi

  echo "[run] source=$text_source model=$model layer=$layer seed=$seed k=$kfit mode=$mode r=${rank:-NA}"

  local local_seq_len="$SEQ_LEN"
  local local_batch_texts="$BATCH_TEXTS"
  local local_head_device="$HEAD_DEVICE"

  if [[ "$model" == "EleutherAI/pythia-1b" ]]; then
    local_seq_len=192
    local_batch_texts=2
    local_head_device="cpu"
  fi

  local cmd=(
    "$PY" "$SCRIPT"
      --model "$model"
      --seed "$seed"
      --layer-from "$layer"
      --text-source "$text_source"
      --train-texts "$TRAIN_TEXTS"
      --test-texts "$TEST_TEXTS"
      --seq-len "$local_seq_len"
      --samples-per-text "$SAMPLES_PER_TEXT"
      --batch-texts "$local_batch_texts"
      --anchors "$ANCHORS"
      --k-fit "$kfit"
      --m-interp "$M_INTERP"
      --temp "$TEMP"
      --device "$DEVICE"
      --dtype "$DTYPE"
      --head-device "$local_head_device"
      --out "$out_npz"
  )

  if [[ -n "$USE_SKLEARN" ]]; then
    cmd+=( "$USE_SKLEARN" )
  fi

  if [[ -n "$PSD_FLAG" ]]; then
    cmd+=( "$PSD_FLAG" )
  fi

  #if [[ "$model" != state-spaces/mamba-* ]]; then
    # cmd+=( --collect-proxy )
  #fi

  if [[ "$WITH_KL" == "1" ]]; then
    cmd+=( --collect-targets --head-topk "$HEAD_TOPK" --head-temp "$HEAD_TEMP" )
  fi

  if [[ "$mode" == "unitary" ]]; then
    cmd+=( --run-unitary )
  fi

  if [[ "$mode" == "lr" ]]; then
    local anchors_lr=300
    if [[ "$model" == *"-1.4b"* || "$model" == *"-2.8b"* || "$model" == *"-6.9b"* ]]; then
      anchors_lr=1000
    fi
    cmd+=( --run-lowrank --rank "$rank" --ridge 0.01 --anchors-lr "$anchors_lr" )
  fi

  (
    echo "=== $(ts) ==="
    echo "TEXT_SOURCE=$text_source"
    echo "MODEL=$model"
    echo "LAYER=$layer"
    echo "SEED=$seed"
    echo "MODE=$mode"
    echo "RANK=${rank:-NA}"
    echo "OUT=$out_npz"
    echo "CMD: ${cmd[*]}"
    "${cmd[@]}"
    echo "=== DONE $(ts) ==="
  ) >"$log" 2>&1
}

run_distilgpt2_for_source () {
  local text_source="$1"
  local model="distilgpt2"
  for seed in "${SEEDS[@]}"; do
    for layer in "${LAYERS_DISTIL[@]}"; do
      run_one "$text_source" "$model" "$layer" "$seed" "$KFIT" "diag"
      run_one "$text_source" "$model" "$layer" "$seed" "$KFIT" "lr" 64
    done
  done
}

run_pythia_core_for_source () {
  local text_source="$1"
  #local model="EleutherAI/pythia-1b"
  #local model="EleutherAI/pythia-1.4b"
  #local model="EleutherAI/pythia-410m"
  #local model="EleutherAI/pythia-160m"
  local model="EleutherAI/pythia-70m"
  for seed in "${SEEDS[@]}"; do
    for layer in "${LAYERS_PYTHIA[@]}"; do
      run_one "$text_source" "$model" "$layer" "$seed" "$KFIT" "diag"
      run_one "$text_source" "$model" "$layer" "$seed" "$KFIT" "lr" 64
      # run_one "$text_source" "$model" "$layer" "$seed" "$KFIT" "unitary"
    done
  done
}

run_mamba_core_for_source () {
  local text_source="$1"
  #local model="state-spaces/mamba-370m-hf"
  local model="state-spaces/mamba-130m-hf"
  for seed in "${SEEDS[@]}"; do
    for layer in "${LAYERS_MAMBA[@]}"; do
      run_one "$text_source" "$model" "$layer" "$seed" "$KFIT" "lr" 64
    done
    for rank in "${RANKS_MAMBA[@]}"; do
      run_one "$text_source" "$model" 22 "$seed" "$KFIT" "lr" "$rank"
    done
  done
}

run_for_source () {
  local text_source="$1"
  local source_tag cfg_tag topdir
  source_tag="$(tag_source "$text_source")"
  cfg_tag="$(make_cfg_tag)"
  topdir="${OUTDIR}/${source_tag}/${cfg_tag}"

  mkdir -p "$topdir"
  write_config_file "$topdir"

  echo
  echo "============================================================"
  echo "[info] source=$text_source"
  echo "[info] topdir=$topdir"
  echo "[info] start $(ts)"
  echo "============================================================"

  # 필요한 것만 켜라
  run_distilgpt2_for_source "$text_source"
  # run_pythia_core_for_source "$text_source"
  # run_mamba_core_for_source "$text_source"

  echo "[info] finished source=$text_source at $(ts)"
}

run_all_sources () {
  for text_source in "${TEXT_SOURCES[@]}"; do
    run_for_source "$text_source"
  done
}

echo "[info] results -> $OUTDIR"
echo "[info] start $(ts)"
echo "[info] WITH_KL=$WITH_KL"
echo "[info] TEXT_SOURCES=${TEXT_SOURCES[*]}"

run_all_sources

echo "[done] all experiments finished $(ts)"
