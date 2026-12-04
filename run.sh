#!/usr/bin/env bash
# Deploy Qwen via vLLM, expose it through an opencode server, run the 2-agent MAS.
# Servers stay up between runs and shut down after IDLE_MIN minutes without a run.
# Usage: ./run.sh "your question" [extra mas.py args]
#        ./run.sh --stop             # shut servers down now
set -euo pipefail
cd "$(dirname "$0")"

MODEL=${MODEL:-Qwen/Qwen3.6-35B-A3B}   # local HF cache; ~67GB bf16, fits one A100 80GB
SERVED=qwen3.6-35b-a3b                 # 2nd served name selects no-thinking mode in opencode.json
VLLM_PORT=8011                         # must match baseURL in opencode.json
OC_PORT=${OC_PORT:-4096}
VLLM=${VLLM:-$HOME/VLLM/.venv/bin/vllm}
IDLE_MIN=${IDLE_MIN:-15}
MIN_FREE_MIB=72000                     # weights 65.5GiB + KV cache headroom
STATE=logs/.servers                    # heartbeat file; its mtime = last use
mkdir -p logs

stop_servers() {
  pkill -f "opencode serve --port $OC_PORT" || true   # the binary re-setsid's itself: match by cmdline
  pkill -f "vllm serve $MODEL" || true
  rm -f "$STATE"
}

if [[ ${1:-} == --stop ]]; then stop_servers; echo "servers stopped"; exit 0; fi

if [[ ${1:-} == __watchdog ]]; then   # detached: kill servers after IDLE_MIN of no runs
  while sleep 30; do
    [[ -f $STATE ]] || exit 0                          # stopped manually
    pgrep -f "python3 mas.py" >/dev/null && touch "$STATE"   # a run in progress counts as use
    if (( $(date +%s) - $(stat -c %Y "$STATE") > IDLE_MIN * 60 )); then
      echo "$(date +%T) idle ${IDLE_MIN}min, shutting down" >> logs/watchdog.log
      stop_servers; exit 0
    fi
  done
fi

wait_for() { for _ in $(seq "$2"); do curl -sf "$1" >/dev/null && return 0; sleep 2; done; echo "timeout: $1" >&2; exit 1; }

if ! curl -sf "localhost:$VLLM_PORT/v1/models" >/dev/null; then
  # shared node: pick the GPU with the most free memory
  read -r GPU FREE TOTAL < <(nvidia-smi --query-gpu=index,memory.free,memory.total --format=csv,noheader,nounits \
                             | tr -d ',' | sort -k2 -nr | head -1)
  GPU=${GPU_OVERRIDE:-$GPU}
  (( FREE >= MIN_FREE_MIB )) || { echo "no GPU with ${MIN_FREE_MIB}MiB free (best: GPU $GPU, ${FREE}MiB)" >&2; exit 1; }
  UTIL=$(python3 -c "print(round(min(0.95, ($FREE - 1500) / $TOTAL), 3))")
  echo "starting vLLM ($MODEL) on GPU $GPU, mem util $UTIL ..."
  VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_VISIBLE_DEVICES=$GPU setsid nohup "$VLLM" serve "$MODEL" \
    --served-model-name $SERVED $SERVED-nothink --port $VLLM_PORT \
    --max-num-seqs 2 --max-model-len 65536 --gpu-memory-utilization "$UTIL" \
    --limit-mm-per-prompt '{"image": 0, "video": 0}' \
    --enable-prefix-caching --mamba-cache-mode align \
    --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder > logs/vllm.log 2>&1 &
  wait_for "localhost:$VLLM_PORT/v1/models" 300
fi

if ! curl -sf "localhost:$OC_PORT/doc" >/dev/null; then
  echo "starting opencode server on :$OC_PORT ..."
  OPENCODE_ENABLE_EXA=1 setsid nohup opencode serve --port "$OC_PORT" > logs/opencode.log 2>&1 &   # reads ./opencode.json
  wait_for "localhost:$OC_PORT/doc" 30
fi

touch "$STATE"
pgrep -f "run.sh __watchdog" >/dev/null || { setsid nohup "$PWD/run.sh" __watchdog >/dev/null 2>&1 & }

python3 mas.py --url "http://127.0.0.1:$OC_PORT" "$@"
touch "$STATE"
