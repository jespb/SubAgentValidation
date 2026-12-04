# Shared server lifecycle, sourced by ./run.sh and script_version/run.sh (cwd = that version's dir).
# Each version has its own opencode server (own port + opencode.json); vLLM is shared.
# Caller sets: OC_PORT, RUN_PATTERN (pgrep pattern matching a run in progress of that version).

MODEL=${MODEL:-Qwen/Qwen3.6-35B-A3B}   # local HF cache; ~67GB bf16, fits one A100 80GB
SERVED=qwen3.6-35b-a3b                 # 2nd served name (-nothink) disables thinking, see opencode.json
VLLM_PORT=8011                         # must match baseURL in opencode.json
VLLM=${VLLM:-$HOME/VLLM/.venv/bin/vllm}
IDLE_MIN=${IDLE_MIN:-15}
MIN_FREE_MIB=72000                     # weights 65.5GiB + KV cache headroom
STATE=logs/.servers                                    # mtime = last use of this version's opencode
VLLM_STATE=$HOME/.cache/subagent_validation/vllm.last  # mtime = last use of vLLM by either version
mkdir -p logs "$(dirname "$VLLM_STATE")"

idle() { [[ ! -f $1 ]] || (( $(date +%s) - $(stat -c %Y "$1") > IDLE_MIN * 60 )); }
stop_opencode() { pkill -f "opencode serve --port $OC_PORT" || true; rm -f "$STATE"; }  # binary re-setsid's: match cmdline
stop_vllm() { pkill -f "vllm serve $MODEL" || true; rm -f "$VLLM_STATE"; }
wait_for() { for _ in $(seq "$2"); do curl -sf "$1" >/dev/null && return 0; sleep 2; done; echo "timeout: $1" >&2; exit 1; }

watchdog() {  # detached loop: stop this version's opencode when idle, then vLLM once no version uses it
  while sleep 30; do
    pgrep -f "$RUN_PATTERN" >/dev/null && touch "$STATE" "$VLLM_STATE"   # a run in progress counts as use
    if [[ -f $STATE ]] && idle "$STATE"; then
      echo "$(date +%T) opencode :$OC_PORT idle ${IDLE_MIN}min, stopping" >> logs/watchdog.log; stop_opencode
    fi
    if [[ ! -f $STATE ]]; then
      pgrep -f "[v]llm serve $MODEL" >/dev/null || exit 0
      if idle "$VLLM_STATE"; then
        echo "$(date +%T) vLLM idle ${IDLE_MIN}min, stopping" >> logs/watchdog.log; stop_vllm; exit 0
      fi
    fi
  done
}

ensure_servers() {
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
    OPENCODE_ENABLE_EXA=1 setsid nohup opencode serve --port "$OC_PORT" > logs/opencode.log 2>&1 &  # reads ./opencode.json
    wait_for "localhost:$OC_PORT/doc" 30
  fi
  touch "$STATE" "$VLLM_STATE"
  pgrep -f "[r]un.sh __watchdog $OC_PORT" >/dev/null || { setsid nohup "$PWD/run.sh" __watchdog "$OC_PORT" >/dev/null 2>&1 & }
}
