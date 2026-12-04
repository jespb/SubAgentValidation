#!/usr/bin/env bash
# Python version: mas.py enforces the protocol (critique or debate) over persistent opencode sessions.
# Usage: ./run.sh "your question" [extra mas.py args]
#        ./run.sh --stop             # stop this version's opencode server and vLLM now
set -euo pipefail
cd "$(dirname "$0")"

OC_PORT=${OC_PORT:-4096}   # the subagent version uses 4097: separate opencode servers, separate configs
RUN_PATTERN="[p]ython3 mas.py"
source ../servers.sh

case ${1:-} in
  --stop) stop_opencode; stop_vllm; echo "servers stopped"; exit 0 ;;
  __watchdog) watchdog; exit 0 ;;
  "") echo 'usage: ./run.sh "your question" [mas.py args]' >&2; exit 1 ;;
esac

ensure_servers
python3 mas.py --url "http://127.0.0.1:$OC_PORT" "$@"
touch "$STATE" "$VLLM_STATE"
