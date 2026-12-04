#!/usr/bin/env bash
# Subagent version: the proposer (opencode primary agent) runs the protocol itself and calls the two
# critics as opencode subagents (task tool). audit.py then checks the run followed the protocol.
# Usage: ./run.sh "your question"
#        ./run.sh --stop             # stop this version's opencode server and vLLM now
set -euo pipefail
cd "$(dirname "$0")"

OC_PORT=${OC_PORT:-4097}   # script_version uses 4096: separate opencode servers, separate configs
RUN_PATTERN="[o]pencode run --attach http://127.0.0.1:$OC_PORT"
source ../servers.sh

case ${1:-} in
  --stop) stop_opencode; stop_vllm; echo "servers stopped"; exit 0 ;;
  __watchdog) watchdog; exit 0 ;;
  "") echo 'usage: ./run.sh "your question"' >&2; exit 1 ;;
esac

ensure_servers
TITLE="sav-$(date +%Y%m%d_%H%M%S)"
MSG="QUESTION: $*

Follow your protocol: research, write the argument JSON, have BOTH critics review it (one message,
two task calls; from round 2 give each critic its previous blocking objections and your responses),
revise until no blocking objection remains (max 4 review rounds), then reply with the final status
JSON only - never restate or edit the reviewed argument. An answer not reviewed by both critics is
not valid."
opencode run --attach "http://127.0.0.1:$OC_PORT" --agent proposer --title "$TITLE" "$MSG" | tee "logs/$TITLE.txt"
touch "$STATE" "$VLLM_STATE"
python3 audit.py "$TITLE" | tee -a "logs/$TITLE.txt"
