"""Checks likes, restrictions, questions, meal reminders and the app page with made-up people
and a stand-in for the model (no key, no spend).

  docker compose -f docker-compose.yml -f compose.extra.yml exec memory python scripts/check_tastes.py

WARNING: it wipes the stored memory.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so `import memory` works

import memory  # noqa: E402
import ui  # noqa: E402

EXTRACTS: list[dict] = []
GATE: dict = {}
CALLS: list[str] = []
FAILED: list[str] = []


def fake_llm(messages, **kwargs) -> str:
    system, body = messages[0]["content"], messages[1]["content"]
    if system.startswith("You file one message"):
        CALLS.append("extract")
        return json.dumps(EXTRACTS.pop(0) if EXTRACTS else {})
    if system.startswith("You maintain"):
        import re
        facts = dict(re.findall(r"^([on]\d+) \[.*?\] (.*)$", body, re.M))
        decisions = []
        for alias, text in facts.items():
            for fragment, (op, old) in GATE.items():
                if alias.startswith("n") and fragment in text:
                    decisions.append({"new": alias, "op": op, "targets": [
                        a for a, t in facts.items() if a.startswith("o") and old in t]})
        return json.dumps({"decisions": decisions})
    CALLS.append("answer")
    return "Stand-in answer."


memory.llm = fake_llm


def check(name: str, ok: bool) -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not ok:
        FAILED.append(name)


def main() -> int:
    system = memory.MemorySystem()
    system.reset()
    asha = {"ref": "a", "name": "Asha", "slack": "@asha"}

    def send(day: str, said: str, records=(), people=(), forgets=()):
        EXTRACTS.append({"records": list(records), "people": list(people), "forgets": list(forgets)})
        system.add_message({"id": f"s{day}-{len(said)}", "ts": f"2026-{day}T10:00:00+05:30", "type": "chat",
                            "turns": [{"role": "user", "content": said}]})

    def taste(text, kind, item, people=("me",), **more):
        return {"people": list(people), "section": "preference", "text": text, "taste": kind, "item": item,
                "food": True, **more}

    def rec(fragment: str) -> dict:
        found = [r for r in system.store.all("record") if fragment.lower() in r["text"].lower()]
        return found[0] if found else {}

    def questions(kind: str = "") -> list[dict]:
        return [q for q in system.store.all("question") if not kind or q["qtype"] == kind]

    def app(path: str, **body) -> dict:
        code, _, data = ui.handle(system, "POST" if body else "GET", path, body)
        return json.loads(data)

    # a doctor's restriction: default 30 days and a question, even if the model misses it
    send("03-01", "My doctor asked me to avoid dairy.")
    r = rec("avoid dairy")
    check("a restriction the model missed is stored", r.get("taste") == "avoid" and r.get("item") == "dairy")
    check("it lasts 30 days by default", r.get("expires", "").startswith("2026-03-31"))
    check("the user is asked how long", len(questions("duration")) == 1)
    reply = app("/app/answer", id=questions("duration")[0]["id"], text="two weeks", ts="2026-03-02T10:00:00+05:30")
    check("a typed answer sets the period", rec("avoid dairy")["expires"].startswith("2026-03-16")
          and not questions() and "14 days" in reply["reply"])
    send("03-20", "Back at work")
    r = rec("avoid dairy")
    check("after the period it is kept, unconfirmed", r["status"] == "current" and r["needs_confirmation"])
    check("the user is asked whether it still applies", len(questions("still_avoiding")) == 1)
    app("/app/answer", id=questions()[0]["id"], text="yes for 10 more days", ts="2026-03-20T11:00:00+05:30")
    check("'yes, 10 more days' extends it", rec("avoid dairy")["expires"].startswith("2026-03-30")
          and not rec("avoid dairy")["needs_confirmation"])

    # likes: adding is silent, contradiction asks, allergies are never questioned
    send("03-21", "Asha likes badam", [taste("Asha likes badam.", "like", "badam", ("a",))], [asha])
    send("03-22", "Asha likes chocolate", [taste("Asha likes chocolate.", "like", "chocolate", ("a",))], [asha])
    check("a second like asks nothing", not questions() and rec("likes badam")["status"] == "current")
    GATE["now prefers cashew"] = ("UPDATE", "likes badam")
    send("03-23", "Asha now prefers cashew over badam",
         [taste("Asha now prefers cashew.", "like", "cashew", ("a",))], [asha])
    check("a hinted change asks instead of replacing",
          rec("likes badam")["status"] == "current" and [q["text"] for q in questions("still_likes")]
          == ["Does Asha still like badam?"])
    app("/app/answer", id=questions()[0]["id"], text="No", ts="2026-03-23T12:00:00+05:30")
    check("answering No retires the old like", rec("likes badam")["status"] == "replaced" and not questions())
    GATE.clear()
    send("03-24", "Asha no longer likes chocolate",
         [taste("Asha no longer likes chocolate.", "dislike", "chocolate", ("a",))], [asha])
    check("a plain ending applies at once",
          rec("Asha likes chocolate")["status"] == "replaced" and not questions())
    send("03-25", "I'm allergic to peanuts.", [], [])
    GATE["lactose"] = ("UPDATE", "allergic to peanuts")
    send("03-26", "Asha is lactose intolerant",
         [taste("Asha is lactose intolerant.", "intolerance", "lactose", ("a",))], [asha])
    check("allergies are added, never replaced or questioned",
          rec("allergic to peanuts")["status"] == "current" and not questions())
    GATE.clear()

    # meal reminders
    send("03-27", "Dinner with Asha on Saturday",
         [{"people": ["me", "a"], "section": "meetup", "text": "The user has dinner with Asha on Saturday.",
           "time": "2026-03-28T20:00"}], [asha])
    send("03-27", "Asha likes chess films", [taste("Asha likes chess films.", "like", "chess films", ("a",),
                                                     food=False)], [asha])
    out = system.answer("What about my dinner with Asha?")["answer"]
    check("a liked film is not part of a food reminder", "chess" not in out)
    check("a dinner question reminds both people's health and likes",
          all(w in out for w in ("peanuts", "lactose", "cashew", "dairy")) and "badam" not in out)
    system.store.set_fields([rec("dinner with Asha")["id"]], {"status": "cancelled"})
    out = system.answer("What is the plan for dinner with Asha?")["answer"]
    check("a cancelled dinner gets no reminder", "Food reminder" not in out)

    # messages are listed when asked
    send("03-28", "Asha sent a note", [{"people": ["me", "a"], "section": "message",
                                        "text": "Asha asked the user to bring the tickets."}], [asha])
    CALLS.clear()
    out = system.answer("Show my messages from Asha")
    check("messages are listed without a model call",
          "bring the tickets" in out["answer"] and not CALLS and out["evidence"])

    CALLS.clear()
    system.answer("What did Asha say in her message about tickets?")
    check("a question about a message is answered, not listed", "answer" in CALLS)

    # app page and forgetting
    data = app("/app/data")
    check("the page gets profiles with their records", {"me", "asha"} <= {p["id"] for p in data["people"]})
    code, kind, page = ui.handle(system, "GET", "/app", {})
    check("the page itself is served", code == 200 and "text/html" in kind and b"Pending Questions" in page)
    send("04-01", "My doctor told me to avoid sugar.")
    check("a question is waiting", any("sugar" in q["text"] for q in questions()))
    send("04-02", "Forget the sugar advice",
         forgets=[{"quote": "forget the sugar advice", "keywords": ["sugar"]}])
    left = json.dumps(system.store.all("record") + system.store.all("question")).lower()
    check("forgetting removes the record and its question", "sugar" not in left)

    system.reset()
    print(f"\n{'ALL PASSED' if not FAILED else str(len(FAILED)) + ' FAILED'}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
