# SubAgentValidation

Local LLM agents that validate each other's answers before one is printed: a **proposer** writes an
answer as an explicit argument (tagged `fact` / `inference` steps), a **logic critic** checks the
inferences and a **fact critic** checks the facts online. The answer is final only when neither
critic has a blocking objection. Agents run on [opencode](https://opencode.ai) with a local vLLM
server (Qwen3.6-35B-A3B by default), read-only tools and web access.

Two implementations of the same protocol, for comparison:

| | Subagent version (`subagent_version/`) | Script version (`script_version/`) |
|---|---|---|
| Who runs the protocol | the proposer itself, calling the critics as opencode **subagents** (task tool) | `mas.py` (environment + blackboard, classical MAS) |
| Enforcement | prompt only; **`audit.py` checks every run afterwards** | in code (derived verdicts, re-asks, forced web use) |
| Extras | — | `--protocol debate` baseline (two symmetric agents) |

## Subagent version

```bash
cd subagent_version
./run.sh "Which is taller, the Eiffel Tower or the Chrysler Building, and by how much?"
python3 audit.py [sav-<timestamp> | ses_<id>]   # re-audit a run (default: latest)
./run.sh --stop
```

Protocol (`subagent_version/prompts/proposer.md`):
```
proposer researches, writes argument JSON
round n: task(critic-logic) ‖ task(critic-facts)    one message, fresh critic sessions,
         same argument; from round 2 each critic also gets ITS previous blocking objections
         + the proposer's responses, and first rules on whether each was resolved
         no blocking objection -> done; else proposer fixes/rebuts -> round n+1 (max 4)
final message: {"status", "rounds", "unresolved"} only -- the answer is never restated
```
The printed **final answer is the argument the critics last reviewed**, extracted by `audit.py` from
the review prompts, so it cannot be modified after acceptance.

`audit.py` reads opencode's session DB and checks, per run: critics called and only critics; each
round reviewed by both critics, in parallel, on the same argument; previous blocking objections
passed on and judged; fact critic used the web; final status matches the critics' last reviews;
no restated/modified argument. It prints the reviewed answer, the checks, cost per agent, appends to
`logs/audit.jsonl`, and exits 1 on any FAIL.

## Script version

```bash
cd script_version
./run.sh "question"                          # critique protocol
./run.sh "question" --protocol debate        # symmetric debate baseline
./run.sh "question" --think-rounds 0 --max-rounds 4
```

## Servers

`servers.sh` (shared) starts vLLM on the GPU with the most free memory and one opencode server per
version (subagent version :4097, script version :4096, each with its own `opencode.json`). Servers
are reused across runs; an idle watchdog stops a version's opencode after 15 idle minutes and vLLM
once neither version has used it for 15 minutes (`IDLE_MIN`). Overrides: `MODEL`, `GPU_OVERRIDE`,
`OC_PORT`, `VLLM`.

## Files

| File | Purpose |
|---|---|
| `subagent_version/` | `run.sh`, `audit.py`, `opencode.json`, `prompts/*.md`: proposer (primary) + `critic-logic` / `critic-facts` (subagents) |
| `servers.sh` | shared vLLM / opencode lifecycle and idle watchdog |
| `profile_runs.py` | per-turn profile (LLM vs tool time, steps, tokens) from opencode's session DB |
| `script_version/` | Python-enforced version: `run.sh`, `mas.py`, `opencode.json` |

Each version lives in its own directory on purpose: opencode merges `opencode.json` files from parent
directories up to the git root, so a config at the repo root would leak into the other version.

## Requirements

- vLLM (default `~/VLLM/.venv/bin/vllm`) and the model in the HF cache; ~72 GB free on one GPU
- opencode ≥ 1.19; web search uses Exa via `OPENCODE_ENABLE_EXA=1` (queries leave the machine)
- Python ≥ 3.10, standard library only

## Known issues

- Subagent version: without the protocol reminder in the user message the proposer sometimes skips
  the critics; the model does not reliably reuse `task_id`, hence fresh critics + explicit previous
  objections. Critics can still miss factual errors (they validate, they do not guarantee).
- Script version: persistent sessions accumulate fetched pages (context compaction, JSON re-asks).
- Planned: benchmark single-agent self-consistency vs debate vs both critique versions.
