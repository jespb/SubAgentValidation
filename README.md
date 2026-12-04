# SubAgentValidation

A small multi-agent system (classical MAS sense: agents, a shared blackboard, an environment that
enforces the protocol) where local LLM agents validate each other's answers before one is printed.
Agents run as persistent [opencode](https://opencode.ai) sessions on a local vLLM server
(Qwen3.6-35B-A3B by default), with read-only tools and web access.

## Protocols

**`critique` (default)** — proposer + two specialised critics
```
round 0   proposer: answer + argument as tagged steps
            s1 [fact] claim (source URL)   s2 [inference] claim (from s1) ...
round k   logic critic ‖ fact critic   (in parallel)
            logic critic: checks inference steps (no tools, thinking on)
            fact critic:  checks fact steps online, reports verified/refuted/unverifiable per step
          no blocking objection  -> answer + argument printed
          otherwise              -> proposer fixes or rebuts every objection -> next round
max rounds  -> answer printed with its unresolved objections
```
Objections are `blocking` (answer may be wrong/unsupported) or `minor` (cannot change the answer).
The environment derives verdicts from objections, re-asks on malformed JSON, and sends the fact
critic back if it replies without any web call (marking its checks `unverified` if it still won't).

**`debate`** — two symmetric agents PROPOSE / ACCEPT / REJECT until their answers match.
Kept as a baseline for comparison.

## Usage

```bash
./run.sh "Which is taller, the Eiffel Tower or the Chrysler Building, and by how much?"
./run.sh "..." --protocol debate --max-rounds 6
./run.sh "..." --think-rounds 0     # proposer/debaters without thinking mode
./run.sh --stop                     # stop servers now
```

`run.sh` starts vLLM (on the GPU with most free memory) and `opencode serve` if they are not
already running, then runs `mas.py`. Servers are reused across runs and stopped by a watchdog after
15 idle minutes (`IDLE_MIN`). Other overrides: `MODEL`, `GPU_OVERRIDE`, `OC_PORT`, `VLLM`.

Output: live transcript (messages and tool calls) on stdout, one JSONL chat log per run in `logs/`.

## Files

| File | Purpose |
|---|---|
| `run.sh` | server lifecycle (vLLM, opencode, idle watchdog) + entry point |
| `opencode.json` | vLLM provider (thinking / `-nothink` aliases) and agent profiles: `proposer`, `critic-facts`, `critic-logic`, `debater` with per-role tool permissions |
| `mas.py` | Message, Blackboard, OpencodeClient, agents (Proposer, Critic, Debater), environments |
| `profile_runs.py` | post-hoc per-turn profile (LLM vs tool time, steps, tokens) from opencode's session DB |

## Requirements

- vLLM (default path `~/VLLM/.venv/bin/vllm`) and the model in the HF cache; ~72 GB free on one GPU
- opencode ≥ 1.19; web search uses Exa via `OPENCODE_ENABLE_EXA=1` (queries leave the machine)
- Python ≥ 3.10, standard library only

## Known issues / next steps

- Agent sessions accumulate fetched pages; long runs trigger opencode context compaction and
  format failures (~19% of time spent on JSON re-asks in profiling).
- Planned: stateless per-round agents (state on the blackboard), cap on fact steps, single-step
  JSON repair, shared evidence store with quote verification, and a benchmark comparing
  single-agent self-consistency vs `debate` vs `critique`.
