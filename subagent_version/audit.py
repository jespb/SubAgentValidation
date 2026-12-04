#!/usr/bin/env python3
"""Audit a subagent-version run and print its reviewed answer.

Reads opencode's session DB (read-only): the proposer session, its task-tool calls and the critics'
child sessions. Checks the run followed the protocol, prints the FINAL ANSWER = the argument the
critics last reviewed (the proposer never restates it), appends a JSON record to logs/audit.jsonl,
and exits 1 if any check FAILs.
Usage: python3 audit.py [session title | session id]   (default: latest sav-* run)
"""
import json
import re
import sqlite3
import sys
from pathlib import Path

DB = Path.home() / ".local/share/opencode/opencode.db"
CRITICS = ("critic-logic", "critic-facts")
MAX_ROUNDS = 4


def parse_json(text: str, key: str) -> dict | None:
    """Last top-level JSON object in `text` that contains `key`."""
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


def norm(s) -> str:
    return re.sub(r"\W+", " ", str(s).lower()).strip()


def load(db, session_id):
    """[(message_info, [parts], message_id)] in order."""
    msgs = [(mid, json.loads(d)) for mid, d in
            db.execute("select id, data from message where session_id=? order by time_created", (session_id,))]
    parts = {}
    for mid, d in db.execute("select message_id, data from part where session_id=? order by time_created",
                             (session_id,)):
        parts.setdefault(mid, []).append(json.loads(d))
    return [(m, parts.get(mid, []), mid) for mid, m in msgs]


def session_tools(db, session_id) -> list[str]:
    return [p["tool"] for m, parts, _ in load(db, session_id) if m["role"] == "assistant"
            for p in parts if p.get("type") == "tool"]


def session_cost(db, session_id) -> dict:
    steps = out = 0
    t0 = t1 = None
    for m, _, _ in load(db, session_id):
        t = m.get("time", {})
        t0 = t["created"] if t0 is None else min(t0, t["created"])
        t1 = max(t1 or 0, t.get("completed", t["created"]))
        if m["role"] == "assistant":
            steps += 1
            out += m.get("tokens", {}).get("output", 0)
    return {"wall_s": round((t1 - t0) / 1000, 1) if t0 else 0, "llm_steps": steps, "out_tokens": out}


def find_session(db, arg):
    if arg and arg.startswith("ses_"):
        return db.execute("select id, title from session where id=?", (arg,)).fetchone()
    if arg:
        return db.execute("select id, title from session where title=? and parent_id is null", (arg,)).fetchone()
    return db.execute("select id, title from session where title like 'sav-%' and parent_id is null "
                      "order by time_created desc limit 1").fetchone()


def main():
    db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    row = find_session(db, arg)
    if not row:
        sys.exit(f"no session found for {arg or 'latest sav-* run'}")
    sid, title = row
    checks = []   # (status, name, detail)

    def check(ok, name, detail="", warn=False):
        checks.append(("OK" if ok else "WARN" if warn else "FAIL", name, detail))

    # ---- the proposer's task calls (one per critic per round) and its final message
    calls, final_text = [], ""
    for m, parts, mid in load(db, sid):
        if m["role"] != "assistant":
            continue
        for p in parts:
            if p.get("type") == "tool" and p.get("tool") == "task":
                st = p.get("state", {})
                inp, meta = st.get("input", {}), st.get("metadata", {}) or {}
                out = str(st.get("output", ""))
                calls.append({"msg": mid, "critic": inp.get("subagent_type"), "prompt": inp.get("prompt", ""),
                              "child": meta.get("sessionId"), "status": st.get("status"),
                              "argument": parse_json(inp.get("prompt", ""), "steps"),
                              "reply": parse_json(out, "objections")})
        text = "".join(p.get("text", "") for p in parts if p.get("type") == "text")
        if text.strip():
            final_text = text

    # ---- group reviews into rounds: a round = consecutive critic calls carrying the same argument
    key = lambda a: norm(json.dumps(a, sort_keys=True))
    others = [x["critic"] for x in calls if x["critic"] not in CRITICS]
    stray = [f"{x['critic']} ({x['prompt'][:40]!r})" for x in calls if x["critic"] in CRITICS and not x["argument"]]
    rounds, dupes = [], []   # rounds: [{"argument": ..., "critic-logic": call, "critic-facts": call}]
    for x in calls:
        if x["critic"] not in CRITICS or not x["argument"]:
            continue
        if not rounds or key(rounds[-1]["argument"]) != key(x["argument"]):
            rounds.append({"argument": x["argument"]})
        if x["critic"] in rounds[-1]:
            dupes.append(f"round {len(rounds)}: {x['critic']}")
        else:
            rounds[-1][x["critic"]] = x
    n_rounds = len(rounds)
    blocking = lambda reply: [o for o in (reply or {}).get("objections", [])
                              if isinstance(o, dict) and o.get("severity") == "blocking"]

    check(n_rounds >= 1, "critics called", f"{n_rounds} review round(s)")
    check(not others, "only critics delegated to", f"other subagents: {others}" if others else "")
    check(not stray and not dupes, "no task calls besides one review per critic per round",
          "; ".join(filter(None, [f"stray: {stray}" if stray else "", f"repeated: {dupes}" if dupes else ""])),
          warn=True)
    check(n_rounds <= MAX_ROUNDS, f"at most {MAX_ROUNDS} rounds", f"{n_rounds}")
    check(all(x["status"] == "completed" for x in calls), "all critic calls completed",
          ", ".join(f"{x['critic']}:{x['status']}" for x in calls if x["status"] != "completed"))

    for r, rd in enumerate(rounds):
        tag = f"round {r + 1}:"
        missing = [c for c in CRITICS if c not in rd]
        check(not missing, f"{tag} both critics reviewed this argument", f"not reviewed by {missing}" if missing else "")
        pair = [rd[c] for c in CRITICS if c in rd]
        if len(pair) == 2:
            check(pair[0]["msg"] == pair[1]["msg"], f"{tag} critics run in parallel",
                  "" if pair[0]["msg"] == pair[1]["msg"] else "called in separate messages", warn=True)
        for x in pair:
            if x["reply"] is None:
                check(False, f"{tag} {x['critic']} reply in protocol format", "no JSON with 'objections'", warn=True)
        if r > 0:   # fresh critics: each must be given its own previous blocking objections
            for c in CRITICS:
                prev, cur = rounds[r - 1].get(c), rd.get(c)
                if not prev or not cur:
                    continue
                prev_ids = [str(o.get("id")) for o in blocking(prev["reply"])]
                lost = [i for i in prev_ids if i not in cur["prompt"]]
                check(not lost, f"{tag} {c} got its previous blocking objections",
                      f"missing {lost}" if lost else (", ".join(prev_ids) or "none to pass"))
                judged = {str(p.get("id")) for p in (cur["reply"] or {}).get("previous", []) if isinstance(p, dict)}
                unjudged = [i for i in prev_ids if i not in judged]
                check(not unjudged, f"{tag} {c} judged previous objections",
                      f"no verdict on {unjudged}" if unjudged else "", warn=True)
        if "critic-facts" in rd:
            x = rd["critic-facts"]
            tools = session_tools(db, x["child"]) if x["child"] else []
            check(bool({"websearch", "webfetch"} & set(tools)), f"{tag} critic-facts used the web",
                  ",".join(tools) or "no tool calls", warn=r > 0)   # later rounds may have nothing new to check

    # ---- final message: status only, consistent with the critics' last reviews of the last argument
    last_rd = rounds[-1] if rounds else {}
    reviewed = last_rd.get("argument")
    last_blocking = [f"{o.get('id')}: {o.get('issue')}" for c in CRITICS if c in last_rd
                     for o in blocking(last_rd[c]["reply"])]
    fully_reviewed = bool(rounds) and all(c in last_rd for c in CRITICS)
    final = parse_json(final_text, "status")
    check(final is not None, "final message in protocol format", "" if final else final_text[-200:])
    if final:
        expected = "unresolved" if last_blocking or not fully_reviewed else "accepted"
        check(final.get("status") == expected, "reported status matches critics",
              f"reported {final.get('status')!r}, critics' last reviews imply {expected!r}")
        check(final.get("rounds") == n_rounds, "reported rounds match",
              f"reported {final.get('rounds')}, actual {n_rounds}", warn=True)
        if reviewed and ("answer" in final or "steps" in final):  # proposer restated it: must be unchanged
            same = norm(final.get("answer", reviewed.get("answer"))) == norm(reviewed.get("answer")) and \
                [norm(s.get("claim")) for s in final.get("steps", reviewed["steps"])] == \
                [norm(s.get("claim")) for s in reviewed["steps"]]
            check(same, "no modification after last review", "" if same else "final restates a changed argument")

    # ---- report: the reviewed argument is the answer
    costs = {"proposer": session_cost(db, sid)}
    for c in CRITICS:
        per = [session_cost(db, s) for s in dict.fromkeys(x["child"] for x in calls if x["critic"] == c and x["child"])]
        if per:
            costs[c] = {k: round(sum(p[k] for p in per), 1) for k in per[0]}
    status = "accepted" if fully_reviewed and not last_blocking else "unresolved"
    fails = [x for x in checks if x[0] == "FAIL"]

    print(f"\n=== FINAL ANSWER ({status} after {n_rounds} review round(s); as last reviewed) ===")
    if reviewed:
        print(reviewed.get("answer"))
        for s in reviewed.get("steps", []):
            ref = f"(source: {s.get('source')})" if s.get("type") == "fact" else f"(from: {s.get('from')})"
            print(f"  {s.get('id')} [{s.get('type')}] {s.get('claim')} {ref}")
        for o in last_blocking:
            print(f"  UNRESOLVED {o}")
    else:
        print("(no reviewed argument)")
    print(f"\n=== AUDIT {title} ({sid}) ===")
    for st, name, detail in checks:
        print(f"[{st:4s}] {name}" + (f"  - {detail}" if detail else ""))
    print("cost: " + "  ".join(f"{k}: {v['wall_s']}s, {v['llm_steps']} steps, {v['out_tokens']} out-tok"
                               for k, v in costs.items()))
    print("PROTOCOL OK" if not fails else f"PROTOCOL VIOLATIONS: {len(fails)}")
    validated = status == "accepted" and not fails
    print("\nRESULT: " + ("VALIDATED (both critics accepted, protocol followed)" if validated else
          "NOT VALIDATED (" + ("protocol violated" if fails else "critics did not accept") + ")"))

    Path("logs").mkdir(exist_ok=True)
    with open("logs/audit.jsonl", "a") as f:
        f.write(json.dumps({"title": title, "session": sid, "ok": not fails, "rounds": n_rounds,
                            "status": status, "answer": (reviewed or {}).get("answer"),
                            "unresolved": last_blocking, "checks": checks, "cost": costs}) + "\n")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
