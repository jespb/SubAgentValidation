#!/usr/bin/env python3
"""Post-hoc profile of MAS runs from opencode's session DB (read-only).

Per agent turn: wall time, LLM time vs tool time, #LLM steps, prompt/output tokens, decode tok/s.
Usage: python3 profile_runs.py [--since HH:MM] [--db PATH]
"""
import argparse
import json
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--db", default=str(Path.home() / ".local/share/opencode/opencode.db"))
ap.add_argument("--since", default="00:00", help="only sessions created after this time today")
args = ap.parse_args()

since = time.mktime(time.strptime(time.strftime("%Y-%m-%d ") + args.since, "%Y-%m-%d %H:%M")) * 1000
db = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)

sessions = db.execute("select id, title, time_created from session where time_created > ? order by time_created",
                      (since,)).fetchall()
titles = defaultdict(int)
for sid, title, t0 in sessions:
    titles["mas" if title.startswith("mas-") else "other(title-gen etc.)"] += 1
    if not title.startswith("mas-"):
        continue
    msgs = [json.loads(d) for (d,) in db.execute(
        "select data from message where session_id=? order by time_created", (sid,))]
    mids = [m for (m,) in db.execute("select id from message where session_id=? order by time_created", (sid,))]
    parts = defaultdict(list)
    for mid, d in db.execute("select message_id, data from part where session_id=? order by time_created", (sid,)):
        parts[mid].append(json.loads(d))

    print(f"\n### {title}  {sid}  created {time.strftime('%H:%M:%S', time.localtime(t0 / 1000))}")
    print(f"{'turn':>4} {'wall_s':>7} {'llm_s':>6} {'tool_s':>6} {'steps':>5} {'in_tok':>7} {'out_tok':>7} "
          f"{'reas_tok':>8} {'tok/s':>6}  tools")
    turn, cur = -1, None
    rows = []
    for mid, m in zip(mids, msgs):
        if m["role"] == "user":
            turn += 1
            cur = {"t0": m["time"]["created"], "t1": m["time"]["created"], "llm": 0, "tool": 0, "steps": 0,
                   "in": 0, "out": 0, "reas": 0, "tools": []}
            rows.append(cur)
            continue
        if cur is None:
            continue
        t = m.get("time", {})
        if t.get("completed"):
            cur["t1"] = max(cur["t1"], t["completed"])
        tok = m.get("tokens", {})
        cur["steps"] += 1
        cur["in"] = max(cur["in"], tok.get("input", 0) + tok.get("cache", {}).get("read", 0))  # largest prompt
        cur["out"] += tok.get("output", 0)
        cur["reas"] += tok.get("reasoning", 0)
        step_tool = 0
        for p in parts[mid]:
            if p.get("type") == "tool":
                st = p.get("state", {}).get("time", {})
                if st.get("end") and st.get("start"):
                    step_tool += (st["end"] - st["start"]) / 1000
                cur["tools"].append(p.get("tool"))
        cur["tool"] += step_tool
        if t.get("completed"):
            cur["llm"] += (t["completed"] - t["created"]) / 1000 - step_tool
    for i, r in enumerate(rows):
        wall = (r["t1"] - r["t0"]) / 1000
        tps = (r["out"] + r["reas"]) / r["llm"] if r["llm"] > 0 else 0
        print(f"{i:>4} {wall:>7.1f} {r['llm']:>6.1f} {r['tool']:>6.1f} {r['steps']:>5} {r['in']:>7} {r['out']:>7} "
              f"{r['reas']:>8} {tps:>6.1f}  {','.join(r['tools'])}")
print("\nsessions:", dict(titles))
