#!/usr/bin/env bash
# inspect_evals' AIME 2025 on the 8 GB RTX 4060, three stages, resumable.
#
#   setsid nohup inspect_aime/run_4060.sh >> logs/inspect/run.log 2>&1 &
#
# Inspect starts and stops its own vLLM server per stage. If a stage dies
# (power cut, OOM), re-running this script retries its last log, which keeps
# every sample already finished and runs only the rest.
#
# ponytail: no temperature watchdog here; run_aime_4060.sh has one if the card
# starts hitting 85C again.
set -u
cd "$(dirname "$0")/.."
LOGS=${LOGS:-logs/inspect}
GPU_MEM=${GPU_MEM:-0.90}     # 0.90 was the floor and ceiling on this card, see run_aime_4060.sh
mkdir -p "$LOGS"

# The sweep applies these in backends.prepare_cuda_env(), which runs inside
# VllmBackend.__init__. Inspect starts vLLM itself and never constructs that
# class, so nothing sets them on this path and vLLM fails to find nvcc.
# A pip-only install ships nvcc and ninja inside the venv but not on PATH, and
# flashinfer's JIT sampler does not compile against that nvcc.
VENV=${VENV:-.venv-inspect}
if [[ -z "${CUDA_HOME:-}" ]]; then
  nvcc=$(ls -d "$VENV"/lib/python*/site-packages/nvidia/cu*/bin/nvcc 2>/dev/null | tail -1)
  [[ -n "$nvcc" ]] && export CUDA_HOME="${nvcc%/bin/nvcc}"
fi
export PATH="$PWD/$VENV/bin${CUDA_HOME:+:$CUDA_HOME/bin}:$PATH"
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}
INSPECT=${INSPECT:-$VENV/bin/inspect}
[[ -x "$INSPECT" ]] || INSPECT=inspect

# `conn` is per stage, not global. MiniCPM5 must run one answer at a time:
# at 32k only ~1 sequence fits the ~36k-token KV cache on 8 GB, and with more
# in flight vLLM preempts one and rebuilds it in 8,192-token prefill chunks,
# whose activations hit fragmented memory. That crashed the earlier sweep three
# times on 18 Sep, which is why run_aime_4060.sh uses --chunk-size 1 for it.
# Qwen3.5-2B is smaller and tolerated 6 in flight there.
# --log-buffer 1: write each sample when it finishes; the default buffer lost about an hour of samples to a power-off on 15 Oct.
stage() {  # name model thinking conn
  local name=$1 model=$2 thinking=$3 conn=$4 dir="$LOGS/$1"
  if [[ -f "$dir/DONE" ]]; then echo "== $name: done, skipping"; return; fi
  mkdir -p "$dir"
  # models/ holds local copies; without this Inspect re-downloads from the Hub.
  local path="models/${model##*/}"; path="${path,,}"
  [[ -d "$path" ]] && model="$PWD/$path"
  local last; last=$(ls -t "$dir"/*.eval 2>/dev/null | head -1)
  echo "== $name: $(date '+%F %T') ${last:+retrying $last}"
  if [[ -n "$last" ]]; then
    "$INSPECT" eval-retry "$last" --log-dir "$dir" --max-connections "$conn" --log-buffer 1 --display plain
  else
    "$INSPECT" eval inspect_aime/task.py -T thinking="$thinking" \
      --model "vllm/$model" \
      -M gpu_memory_utilization="$GPU_MEM" -M enforce_eager=true -M max_model_len=34816 \
      --max-connections "$conn" --log-buffer 1 --log-dir "$dir" --display plain
  fi && touch "$dir/DONE"
}

stage minicpm5-think  openbmb/MiniCPM5-2B true  "${CONN_MINICPM:-1}" || exit 1
stage qwen-think      Qwen/Qwen3.5-2B    true  "${CONN_QWEN:-6}"    || exit 1
stage qwen-nothink    Qwen/Qwen3.5-2B    false "${CONN_QWEN:-6}"    || exit 1

"$VENV/bin/python" inspect_aime/analyze.py "$LOGS"/*/*.eval | tee "$LOGS/summary.txt"
