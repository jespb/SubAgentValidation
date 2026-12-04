#!/usr/bin/env python3
"""Multi-agent system over persistent opencode sessions (classical MAS view).

  Message     - speech act posted by an agent (role-specific JSON content)
  Blackboard  - shared, append-only communication medium (the chat log, JSONL)
  Agents      - beliefs + perceive -> deliberate (LLM call) -> act (post a message)
  Environment - mediator: owns the clock, routes messages, decides termination

Protocols:
  critique (default) - a PROPOSER argues for an answer as tagged steps (fact / inference);
                       a LOGIC critic checks inferences, a FACT critic checks facts (web).
                       Accepted when neither critic has a blocking objection; otherwise the
                       proposer fixes or rebuts every objection and the critics re-review.
  debate             - two symmetric agents propose/accept/reject until their answers match.
"""
import argparse
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path


# --------------------------------------------------------------------------- messages / blackboard

@dataclass
class Message:
    sender: str
    role: str        # debater | proposer | critic-logic | critic-facts
    round: int
    content: dict
    ts: float = field(default_factory=time.time)

    def render(self) -> str:
        c, head = self.content, f"[{self.sender} | {self.role} | round {self.round}"
        if self.role == "debater":
            return (f"{head} | {c['performative']} | conf {c['confidence']:.2f}]\n"
                    f"answer: {c['answer']}\nrationale: {c['rationale']}")
        if self.role == "proposer":
            lines = [f"{head}]", f"answer: {c['answer']}"]
            for s in c["steps"]:
                ref = f"  (source: {s.get('source')})" if s.get("type") == "fact" else f"  (from: {s.get('from')})"
                lines.append(f"  {s.get('id')} [{s.get('type')}] {s.get('claim')}{ref}")
            for r in c["responses"]:
                lines.append(f"  re {r.get('objection')}: {str(r.get('action')).upper()} - {r.get('note')}")
            return "\n".join(lines)
        lines = [f"{head} | {c['verdict']}]"]
        for k in c.get("checked", []):
            lines.append(f"  check {k.get('step')}: {k.get('status')}  ({k.get('source')})")
        for o in c["objections"]:
            lines.append(f"  {o.get('id')} -> {o.get('step')} [{o.get('severity')}] {o.get('issue')}"
                         + (f"  (evidence: {o['evidence']})" if o.get("evidence") else ""))
        return "\n".join(lines)


class Blackboard:
    """Append-only shared log; persisted as JSONL."""

    def __init__(self, path: Path):
        self.messages: list[Message] = []
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def post(self, msg: Message):
        self.messages.append(msg)
        with self.path.open("a") as f:
            f.write(json.dumps(asdict(msg)) + "\n")
        print(msg.render() + "\n", flush=True)

    def since(self, round_: int, exclude: str) -> list[Message]:
        return [m for m in self.messages if m.round >= round_ and m.sender != exclude]


# --------------------------------------------------------------------------- opencode transport

class OpencodeClient:
    def __init__(self, url: str, provider: str, model: str):
        self.url, self.provider, self.model = url.rstrip("/"), provider, model

    def _req(self, path: str, body: dict | None = None, timeout: float = 900):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def new_session(self, title: str) -> str:
        return self._req("/session", {"title": title})["id"]

    def send(self, session_id: str, text: str, agent: str, label: str, think: bool) -> tuple[str, list[str]]:
        """One turn (may span several LLM/tool steps). Prints tool calls; returns (reply text, tools used)."""
        # thinking is toggled by model alias: "<model>-nothink" sets enable_thinking=false (opencode.json)
        model = {"providerID": self.provider, "modelID": self.model if think else self.model + "-nothink"}
        resp = self._req(f"/session/{session_id}/message",
                         {"parts": [{"type": "text", "text": text}], "model": model, "agent": agent})
        # each LLM step of the turn is a separate assistant message: collect all after our user message
        msgs = self._req(f"/session/{session_id}/message")
        ids = [m["info"]["id"] for m in msgs]
        user_id = resp["info"].get("parentID")
        turn = msgs[ids.index(user_id) + 1:] if user_id in ids else [resp]
        text_out, tools = [], []
        for m in turn:
            for p in m.get("parts", []):
                if p.get("type") == "tool":
                    st = p.get("state", {})
                    tools.append(p.get("tool"))
                    print(f"  ({label} -> {p.get('tool')} {json.dumps(st.get('input', {}))[:140]} "
                          f"[{st.get('status')}])", flush=True)
                elif p.get("type") == "text":
                    text_out.append(p.get("text", ""))
        return "\n".join(text_out), tools


def parse_json(text: str, key: str) -> dict | None:
    """Last top-level JSON object in `text` that contains `key` (handles nesting)."""
    dec, found, i = json.JSONDecoder(), None, 0
    while (i := text.find("{", i)) != -1:
        try:
            obj, end = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        if isinstance(obj, dict) and key in obj:
            found = obj
        i = end
    return found


# --------------------------------------------------------------------------- agents

class LLMAgent:
    """An agent = persistent opencode session (its memory) + opencode profile (its tools)."""

    def __init__(self, name: str, role: str, profile: str, client: OpencodeClient):
        self.name, self.role, self.profile, self.client = name, role, profile, client
        self.session = client.new_session(f"mas-{name}")

    def ask(self, prompt: str, key: str, fmt: str, think: bool, must_use: set[str] = frozenset(),
            must_use_msg: str = "") -> dict | None:
        """LLM turn -> parsed JSON. One repair attempt on malformed output, and (protocol enforcement)
        one re-ask if the turn did not call any of the `must_use` tools."""
        data, nudged, self.last_tools = None, False, set()
        for _ in range(3):
            text, tools = self.client.send(self.session, prompt, self.profile, self.name, think)
            self.last_tools |= set(tools)   # tools used during this whole exchange
            data = parse_json(text, key)
            if data is None:
                prompt = "Your previous reply was not a valid JSON object in the required format. " + fmt
            elif must_use and not must_use & self.last_tools and not nudged:
                print(f"  ({self.name}: no {'/'.join(sorted(must_use))} call - sent back to verify)", flush=True)
                prompt, nudged = must_use_msg + "\n\n" + fmt, True
            else:
                return data
        return data


# ---- symmetric debate

DEBATE_FORMAT = (
    "Use your tools first if they help. Then END your turn with ONLY one JSON object, no other text:\n"
    '{"performative": "PROPOSE" | "ACCEPT" | "REJECT", '
    '"answer": "<your current final answer, as short as possible>", '
    '"confidence": <0.0-1.0>, "rationale": "<brief justification, max 3 sentences>"}\n'
    "PROPOSE = you put forward an answer. ACCEPT = you adopt the other agent's answer "
    "(copy it into \"answer\"). REJECT = you disagree with the other agent; give your answer and why.")


class Debater(LLMAgent):
    def __init__(self, name: str, peer: str, client: OpencodeClient, think_rounds: int):
        super().__init__(name, "debater", "debater", client)
        self.peer, self.think_rounds = peer, think_rounds
        self.answer, self.confidence, self.seen_round = None, 0.0, 0   # beliefs

    def act(self, board: Blackboard, task: str, round_: int) -> Message:
        if round_ == 0:
            prompt = (f"You are agent {self.name} in a multi-agent system with one other agent, {self.peer}. "
                      "Both of you solve the same task independently, then exchange messages on a shared "
                      "blackboard until you agree on one answer. Only agree if you are actually convinced. "
                      "You may use websearch/webfetch to verify facts; cite URLs in your rationale.\n\n"
                      f"TASK:\n{task}\n\n{DEBATE_FORMAT}")
        else:
            new = board.since(self.seen_round, exclude=self.name)
            prompt = ("New messages on the blackboard:\n\n" + "\n\n".join(m.render() for m in new) +
                      f"\n\nYour current answer: {self.answer}\nRe-examine the task and the other agent's "
                      f"reasoning, then update your position.\n\n{DEBATE_FORMAT}")
        d = self.ask(prompt, "answer", DEBATE_FORMAT, think=round_ < self.think_rounds) or {}
        perf = str(d.get("performative", "PROPOSE")).upper()
        self.answer = str(d.get("answer", self.answer or "")).strip()
        self.confidence = float(d.get("confidence", self.confidence))
        self.seen_round = round_
        return Message(self.name, self.role, round_, {
            "performative": perf if perf in {"PROPOSE", "ACCEPT", "REJECT"} else "PROPOSE",
            "answer": self.answer, "confidence": self.confidence,
            "rationale": str(d.get("rationale", "(unparseable reply)"))})


# ---- proposer / critics

PROPOSER_FORMAT = (
    "Use your tools first if they help. Then END your turn with ONLY one JSON object, no other text:\n"
    '{"answer": "<final answer, as short as possible>",\n'
    ' "steps": [{"id": "s1", "type": "fact", "claim": "...", "source": "<URL or \'common knowledge\'>"},\n'
    '           {"id": "s2", "type": "inference", "claim": "...", "from": ["s1"]}],\n'
    ' "responses": [{"objection": "<objection id>", "action": "fixed" | "rebutted", '
    '"note": "<what you changed, or why the objection is wrong>"}]}\n'
    "Every factual premise is a 'fact' step; every derived conclusion is an 'inference' step listing the "
    "steps it uses. The last step must state the answer. 'responses' is empty in your first reply.")

CRITIC_FORMAT = (
    "Use your tools first if they help. Then END your turn with ONLY one JSON object, no other text:\n"
    '{"objections": [{"id": "<PREFIX><n>", "step": "<step id>", "severity": "blocking" | "minor", '
    '"issue": "<what is wrong>", "evidence": "<URL or reasoning>"}]}\n'
    "blocking = because of this the answer may be wrong or is unsupported. minor = worth fixing but cannot "
    "change the answer. An empty list means you accept the argument. Only raise objections you can justify; "
    "do not nitpick wording.")

CRITIC_ROLES = {
    "critic-logic": ("L", "You are the LOGIC CRITIC. Check only the 'inference' steps: does each claim follow "
                          "from the steps it cites? Look for non-sequiturs, unstated assumptions, missing cases, "
                          "calculation errors, and whether the last step really yields the answer. Treat 'fact' "
                          "steps as given - another critic checks them. Do not solve the task yourself."),
    "critic-facts": ("F", "You are the FACT CRITIC. Check only the 'fact' steps: is each claim true and "
                          "supported by its source? Verify every claim that is not common knowledge YOURSELF with "
                          "websearch/webfetch before replying, using a source other than the one cited when "
                          "possible. Never raise 'needs verification' as an objection - do the verification. "
                          "Ignore whether the reasoning between steps is valid - another critic checks that."),
}

FACT_CHECK_FORMAT = (
    'Also include "checked": [{"step": "<fact step id>", "status": "verified" | "refuted" | "unverifiable", '
    '"source": "<URL you used>"}] with one entry per fact step. A refuted claim is a blocking objection.')


class Proposer(LLMAgent):
    def __init__(self, client: OpencodeClient, think_rounds: int):
        super().__init__("P", "proposer", "proposer", client)
        self.think_rounds, self.argument = think_rounds, None   # belief: current argument

    def act(self, task: str, critiques: list[Message], round_: int) -> Message:
        if round_ == 0:
            prompt = ("You are the PROPOSER in a multi-agent system. Solve the task and justify the answer with "
                      "an explicit argument. Two critics will review it: a LOGIC critic (checks that every "
                      "inference follows) and a FACT critic (checks every factual claim, possibly online). Use "
                      "websearch/webfetch to establish facts and cite URLs.\n\n"
                      f"TASK:\n{task}\n\n{PROPOSER_FORMAT}")
        else:
            prompt = ("The critics reviewed your argument:\n\n" + "\n\n".join(m.render() for m in critiques) +
                      "\n\nRespond to EVERY objection: fix the step (and the answer, if needed) or rebut it with a "
                      "reason. Do not concede an objection you can show is wrong. Output the complete revised "
                      f"argument.\n\n{PROPOSER_FORMAT}")
        d = self.ask(prompt, "steps", PROPOSER_FORMAT, think=round_ < self.think_rounds)
        if d is None:  # keep the previous argument rather than crash
            d = self.argument or {"answer": "", "steps": [], "responses": []}
        self.argument = {"answer": str(d.get("answer", "")).strip(), "steps": list(d.get("steps") or []),
                         "responses": list(d.get("responses") or []) if round_ else []}
        return Message(self.name, self.role, round_, self.argument)


class Critic(LLMAgent):
    def __init__(self, role: str, client: OpencodeClient, think: bool):
        self.prefix, self.instructions = CRITIC_ROLES[role]
        super().__init__(self.prefix, role, role, client)
        self.think, self.fmt = think, CRITIC_FORMAT.replace("<PREFIX>", self.prefix)
        if role == "critic-facts":
            self.fmt += "\n" + FACT_CHECK_FORMAT

    def act(self, task: str, proposal: Message, round_: int) -> Message:
        if round_ == 1:
            prompt = (f"{self.instructions}\n\nTASK:\n{task}\n\nPROPOSER'S ARGUMENT:\n{proposal.render()}"
                      f"\n\n{self.fmt}")
        else:
            prompt = ("The proposer revised the argument and responded to the objections:\n\n"
                      f"{proposal.render()}\n\nFor each of your previous objections decide whether it is resolved "
                      "(fixed, or validly rebutted) and drop it if so. Then check the revised steps for new "
                      f"problems in your area.\n\n{self.fmt}")
        enforce = {}
        if self.role == "critic-facts" and any(s.get("type") == "fact" for s in proposal.content["steps"]):
            enforce = {"must_use": {"websearch", "webfetch"},
                       "must_use_msg": "You did not call websearch or webfetch, so your checks are unverified. "
                                       "Verify each fact step now with websearch/webfetch, then reply again."}
        d = self.ask(prompt, "objections", self.fmt, think=self.think, **enforce)
        objections = [o for o in (d or {}).get("objections", []) if isinstance(o, dict)]
        if d is None:
            objections = [{"id": f"{self.prefix}?", "step": "-", "severity": "blocking",
                           "issue": "critic reply unparseable", "evidence": ""}]
        # verdict is derived, not trusted: accept iff no blocking objection
        verdict = "REJECT" if any(o.get("severity") == "blocking" for o in objections) else "ACCEPT"
        content = {"verdict": verdict, "objections": objections}
        if self.role == "critic-facts":
            content["checked"] = [c for c in (d or {}).get("checked", []) if isinstance(c, dict)]
            if enforce and not self.last_tools & enforce["must_use"]:  # never present unchecked claims as verified
                for c in content["checked"]:
                    c["status"] = "unverified (no tool call)"
        return Message(self.name, self.role, round_, content)


# --------------------------------------------------------------------------- environments

def parallel(fns):
    """Run agent actions concurrently (vLLM serves 2 sequences); return results in completion order."""
    with ThreadPoolExecutor(len(fns)) as ex:
        return [f.result() for f in as_completed([ex.submit(fn) for fn in fns])]


class DebateEnv:
    def __init__(self, client, task, max_rounds, think_rounds, board):
        self.agents = [Debater("A", "B", client, think_rounds), Debater("B", "A", client, think_rounds)]
        self.task, self.max_rounds, self.board = task, max_rounds, board

    def run(self) -> dict:
        for r in range(self.max_rounds):
            print(f"===== round {r}: A, B thinking... =====", flush=True)
            # synchronous round: both act on the same blackboard state, posted after the round closes
            msgs = parallel([lambda a=a: a.act(self.board, self.task, r) for a in self.agents])
            for m in sorted(msgs, key=lambda m: m.sender):
                self.board.post(m)
            answers = {re.sub(r"[^a-z0-9.\-]+", " ", a.answer.lower()).strip().rstrip(".") for a in self.agents}
            if len(answers) == 1 and "" not in answers:
                return {"consensus": True, "answer": self.agents[0].answer, "rounds": r + 1}
        return {"consensus": False, "rounds": self.max_rounds, "positions": {a.name: a.answer for a in self.agents}}


class CritiqueEnv:
    def __init__(self, client, task, max_rounds, think_rounds, board):
        self.proposer = Proposer(client, think_rounds)
        self.critics = [Critic("critic-logic", client, think=True), Critic("critic-facts", client, think=False)]
        self.task, self.max_rounds, self.board = task, max_rounds, board

    def run(self) -> dict:
        print("===== round 0: proposer arguing... =====", flush=True)
        proposal = self.proposer.act(self.task, [], 0)
        self.board.post(proposal)
        for r in range(1, self.max_rounds + 1):
            print(f"===== round {r}: critics reviewing... =====", flush=True)
            reviews = sorted(parallel([lambda c=c: c.act(self.task, proposal, r) for c in self.critics]),
                             key=lambda m: m.role)
            for m in reviews:
                self.board.post(m)
            blocking = [o for m in reviews for o in m.content["objections"] if o.get("severity") == "blocking"]
            if not blocking:
                return {"accepted": True, "answer": proposal.content["answer"], "rounds": r,
                        "argument": [s.get("claim") for s in proposal.content["steps"]]}
            if r == self.max_rounds:
                return {"accepted": False, "answer": proposal.content["answer"], "rounds": r,
                        "unresolved": [f"{o.get('id')} ({o.get('step')}): {o.get('issue')}" for o in blocking]}
            print(f"===== round {r}: proposer revising ({len(blocking)} blocking) =====", flush=True)
            proposal = self.proposer.act(self.task, reviews, r)
            self.board.post(proposal)


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--protocol", choices=["critique", "debate"], default="critique")
    ap.add_argument("--url", default="http://127.0.0.1:4096")
    ap.add_argument("--provider", default="vllm")
    ap.add_argument("--model", default="qwen3.6-35b-a3b")
    ap.add_argument("--max-rounds", type=int, default=4, help="critique: review rounds; debate: debate rounds")
    ap.add_argument("--think-rounds", type=int, default=1,
                    help="proposer/debater rounds that use thinking mode (0 = never)")
    ap.add_argument("--log", default=f"logs/chat_{time.strftime('%Y%m%d_%H%M%S')}.jsonl")
    args = ap.parse_args()

    client = OpencodeClient(args.url, args.provider, args.model)
    env_cls = CritiqueEnv if args.protocol == "critique" else DebateEnv
    print(f"TASK: {args.task}\nprotocol: {args.protocol}\n", flush=True)
    result = env_cls(client, args.task, args.max_rounds, args.think_rounds, Blackboard(Path(args.log))).run()
    print("=== RESULT ===\n" + json.dumps(result, indent=2))
    print(f"log: {args.log}")


if __name__ == "__main__":
    main()
