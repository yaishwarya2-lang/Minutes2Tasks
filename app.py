"""Meeting-to-Action Agent.

Reads a meeting transcript, decides which tools to call, and produces
evidence-backed tasks plus a follow-up message. It never invents owners or
dates: unclear items are flagged for a human instead.

Usage:  python meeting_agent.py sample_meeting.txt 2026-12-01
Needs:  pip install anthropic     and     export ANTHROPIC_API_KEY=...
"""
import datetime as dt
import json
import re
import sys
from pathlib import Path

MODEL = "claude-sonnet-4-6"
STORE = Path("tasks.json")
MAX_TURNS = 12

STATE = {"transcript": "", "meeting_date": dt.date.today(), "flags": [], "final": None}
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


# ---------- helpers ----------
def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", s.lower())).strip()


def load():
    return json.loads(STORE.read_text()) if STORE.exists() else []


def save(tasks):
    STORE.write_text(json.dumps(tasks, indent=2))


# ---------- tools (the agent chooses when to call these) ----------
def resolve_date(phrase):
    """Turn 'Friday', 'tomorrow', 'next week' or an ISO date into YYYY-MM-DD."""
    p, base = phrase.strip().lower(), STATE["meeting_date"]
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", p):
        return {"date": p}
    if p in ("today", "eod"):
        return {"date": base.isoformat()}
    if p == "tomorrow":
        return {"date": (base + dt.timedelta(days=1)).isoformat()}
    if p == "next week":
        return {"date": (base + dt.timedelta(days=7)).isoformat()}
    for i, d in enumerate(DAYS):
        if d in p:
            ahead = (i - base.weekday()) % 7 or 7
            return {"date": (base + dt.timedelta(days=ahead)).isoformat()}
    return {"error": f"Could not resolve '{phrase}'. Flag it instead of guessing."}


def search_tasks(keyword):
    """Find open tasks that already mention these words (duplicate check)."""
    words = set(norm(keyword).split())
    hits = [t for t in load() if t["status"] == "open" and words & set(norm(t["title"]).split())]
    return {"matches": hits}


def create_task(title, owner, due, quote):
    """Create a task. Rejected unless the quote really appears in the transcript."""
    if norm(quote) not in norm(STATE["transcript"]):
        return {"error": "Quote not found in transcript. Use an exact quote or flag_unclear."}
    tasks = load()
    for t in tasks:
        if t["status"] == "open" and t["owner"] == owner and norm(t["title"]) == norm(title):
            return {"error": f"Duplicate of task #{t['id']}."}
    task = {"id": len(tasks) + 1, "title": title, "owner": owner, "due": due,
            "evidence": quote, "status": "open", "created": STATE["meeting_date"].isoformat()}
    tasks.append(task)
    save(tasks)
    return {"created": task}


def flag_unclear(item, question):
    """Park anything with a missing owner, vague deadline or unclear decision."""
    STATE["flags"].append({"item": item, "question": question})
    return {"flagged": True}


def finish(summary, followup_message):
    """End the run with a summary and a ready-to-send follow-up message."""
    STATE["final"] = {"summary": summary, "followup": followup_message}
    return {"done": True}


TOOLS_IMPL = {f.__name__: f for f in (resolve_date, search_tasks, create_task, flag_unclear, finish)}

TOOLS = [
    {"name": "resolve_date", "description": "Convert a spoken deadline into an ISO date, relative to the meeting date.",
     "input_schema": {"type": "object", "properties": {"phrase": {"type": "string"}}, "required": ["phrase"]}},
    {"name": "search_tasks", "description": "Check whether similar open tasks already exist before creating one.",
     "input_schema": {"type": "object", "properties": {"keyword": {"type": "string"}}, "required": ["keyword"]}},
    {"name": "create_task", "description": "Create one task. owner and due must be explicit in the transcript. quote must be copied exactly from it.",
     "input_schema": {"type": "object", "properties": {"title": {"type": "string"}, "owner": {"type": "string"},
                      "due": {"type": "string", "description": "YYYY-MM-DD"}, "quote": {"type": "string"}},
                      "required": ["title", "owner", "due", "quote"]}},
    {"name": "flag_unclear", "description": "Use when the owner or deadline is missing or ambiguous. Never guess.",
     "input_schema": {"type": "object", "properties": {"item": {"type": "string"}, "question": {"type": "string"}},
                      "required": ["item", "question"]}},
    {"name": "finish", "description": "Call last, once every action item is handled.",
     "input_schema": {"type": "object", "properties": {"summary": {"type": "string"},
                      "followup_message": {"type": "string"}}, "required": ["summary", "followup_message"]}},
]

SYSTEM = """You are a meeting follow-through agent. Read the transcript, then for each action item:
1. resolve the deadline with resolve_date, 2. check duplicates with search_tasks,
3. create_task only if an owner AND a deadline are explicit, with an exact supporting quote,
4. otherwise call flag_unclear. Never invent owners or dates. Ignore small talk and ideas nobody committed to.
Finish with finish(): a 3-line summary and a short follow-up message listing tasks per person and any open questions."""


# ---------- the agent loop ----------
def run(transcript_path, meeting_date):
    import anthropic  # imported here so the tools above can be tested without the SDK

    STATE["transcript"] = Path(transcript_path).read_text()
    STATE["meeting_date"] = dt.date.fromisoformat(meeting_date)
    client = anthropic.Anthropic()
    messages = [{"role": "user", "content": f"Meeting date: {meeting_date}\n\nTranscript:\n{STATE['transcript']}"}]

    for turn in range(MAX_TURNS):
        resp = client.messages.create(model=MODEL, max_tokens=2000, system=SYSTEM, tools=TOOLS, messages=messages)
        messages.append({"role": "assistant", "content": resp.content})
        calls = [b for b in resp.content if b.type == "tool_use"]
        if not calls:
            break
        results = []
        for c in calls:
            out = TOOLS_IMPL[c.name](**c.input)
            print(f"[turn {turn + 1}] {c.name}({json.dumps(c.input)[:90]}) -> {json.dumps(out)[:90]}")
            results.append({"type": "tool_result", "tool_use_id": c.id, "content": json.dumps(out)})
        messages.append({"role": "user", "content": results})
        if STATE["final"]:
            break

    print("\n=== TASKS ===")
    for t in load():
        print(f"#{t['id']} {t['title']} | {t['owner']} | due {t['due']}")
    print("\n=== NEEDS A HUMAN ===")
    for f in STATE["flags"]:
        print(f"- {f['item']}: {f['question']}")
    if STATE["final"]:
        print("\n=== FOLLOW-UP ===\n" + STATE["final"]["followup"])


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "sample_meeting.txt",
        sys.argv[2] if len(sys.argv) > 2 else dt.date.today().isoformat())
