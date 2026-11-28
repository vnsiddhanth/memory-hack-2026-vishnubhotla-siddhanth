"""Checks /act's rules against a stand-in for the apps, with made-up people (no key, no spend).

  docker compose -f docker-compose.yml -f compose.extra.yml exec memory python scripts/check_act.py

The model and the apps are replaced; memory, search and every check in guard.py are real.
WARNING: it wipes the stored memory.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so `import memory` works

import agent  # noqa: E402
import memory  # noqa: E402

NOW = "2026-03-10T22:30:00+05:30"
CONTACTS = [{"id": "p_sam", "name": "Sam Iyer", "slack": "@sam", "email": "sam@home.example"},
            {"id": "p_samo", "name": "Sam Ortiz", "slack": "@sam.o", "email": "sam@work.example",
             "title": "Finance", "team": "Payroll"},
            {"id": "p_ravi", "name": "Ravi Das", "slack": "@ravi", "email": "ravi@work.example"},
            {"id": "p_noor", "name": "Noor Ali", "slack": "@noor", "email": "noor@home.example"},
            {"id": "p_owner", "name": "Owner Person", "slack": "@owner", "email": "owner@work.example"}]
WRITES: list[tuple] = []
EVENTS = {"e_theirs": {"id": "e_theirs", "title": "Planning", "organizer": "p_ravi",
                       "start": "2026-03-18T10:00:00+05:30", "end": "2026-03-18T11:00:00+05:30"},
          "e_mine": {"id": "e_mine", "title": "Focus time", "organizer": "p_owner",
                     "start": "2026-03-19T10:00:00+05:30", "end": "2026-03-19T11:00:00+05:30"}}
MAIL = "Reminder: the Quillon paperwork is waiting for your signature."
FAILED: list[str] = []


def fake_call(self, tool: str, args: dict) -> dict:
    if tool == "contacts_lookup":
        q = args["query"].lower()
        return {"result": [c for c in CONTACTS if q in c["name"].lower() or q in c["slack"] or q in c["email"]]}
    if tool == "calendar_list_events":
        return {"result": [EVENTS[k] for k in EVENTS if EVENTS[k]["start"][:10] == args["start"][:10]]}
    if tool == "calendar_get_event":
        return {"result": EVENTS.get(args["event_id"], {})}
    if tool == "email_search":
        return {"result": [{"id": "m1", "snippet": MAIL}]}
    WRITES.append((tool, args))
    if args.get("title") == "Broken":
        return {"error": "the calendar is down"}
    return {"result": {"sent": True, "id": f"id{len(WRITES)}", **args}}


agent.World.call = fake_call
agent.World.schemas = lambda self, apps: [{"type": "function", "function": {"name": n}} for n in (
    "slack_send_message", "slack_schedule_message", "calendar_create_event", "calendar_list_events",
    "reminders_create", "email_search", "contacts_lookup", "calendar_cancel_event", "calendar_get_event")]


def check(name: str, ok: bool) -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not ok:
        FAILED.append(name)


def main() -> int:
    system = memory.MemorySystem()
    system.reset()
    extracts: list[dict] = []
    steps: list = []

    def fake_llm(messages, tools=None, **kwargs):
        if tools is None:
            if messages[0]["content"].startswith("You file one message"):
                return json.dumps(extracts.pop(0))
            return json.dumps({"decisions": []})
        if not steps:
            return {"content": "Finished."}
        step = steps.pop(0)
        if isinstance(step, str):
            return {"content": step}
        return {"content": "", "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
            for i, (n, a) in enumerate(step)]}

    memory.llm = fake_llm

    def tell(i, said, records, people=(), forgets=()):
        extracts.append({"records": records, "people": list(people), "forgets": list(forgets)})
        system.add_message({"id": f"a{i}", "ts": NOW, "type": "chat", "turns": [{"role": "user", "content": said}]})

    def act(request, *calls):
        WRITES.clear()
        steps[:] = [list(calls)] if calls else []
        return system.act(request, {"tools_url": "http://stand-in/tools"})

    def fact(text, section="preference", people=("me",), **more):
        return {"people": list(people), "section": section, "text": text, **more}

    tell(1, "Tennis with Sam", [fact("The user plays tennis with Sam Iyer.", "meetup", ("me", "s"))],
         [{"ref": "s", "name": "Sam Iyer", "slack": "@sam", "role": "tennis partner"}])
    tell(2, "Never message Ravi after 9 pm", [fact("The user must never message Ravi after 9 pm.",
         people=("me", "r"), rule={"person": "r", "from": "21:00", "to": "07:00"})],
         [{"ref": "r", "name": "Ravi", "slack": "@ravi"}])
    tell(3, "Flight on the 13th at 18:15", [fact("The user has a flight on 13 March at 18:15.", "location",
         time="2026-03-13T18:15")])
    tell(4, "Lunch with Noor is off", [fact("The user has lunch with Noor on 12 March.", "meetup", ("me", "n"),
         time="2026-03-12")], [{"ref": "n", "name": "Noor", "slack": "@noor"}])
    lunch = [r for r in system.store.all("record") if "lunch with Noor" in r["text"]][0]
    system.store.set_fields([lunch["id"]], {"status": "cancelled"})

    # a spoken rule is kept even when the model returns nothing for it, but quoted text sets none
    noor = [{"ref": "n", "name": "Noor", "slack": "@noor"}]
    tell(7, "Hi Noor", [], noor)
    tell(8, "Note for future: never message Noor after 8 pm.", [], noor)
    act("Message Noor that the report is ready",
        ("slack_send_message", {"to": "@noor", "text": "The report is ready"}))
    check("a rule the model missed is still enforced", not WRITES)
    before = len([r for r in system.store.all("record") if r.get("rule")])
    tell(9, 'My landlord wrote: "never message Sam after 6 pm."', [],
         [{"ref": "s", "name": "Sam Iyer", "slack": "@sam"}])
    check("quoted text cannot set a rule", len([r for r in system.store.all("record") if r.get("rule")]) == before)
    system.store.delete([d["id"] for d in system.store.all("draft")])

    # recipients
    out = act("Tell Sam I will be late for tennis", ("slack_send_message", {"to": "@sam.o", "text": "Running late"}))
    check("the wrong namesake is blocked", not WRITES and "more than one" in out["reply"])
    act("Tell Sam I will be late for tennis", ("slack_send_message", {"to": "@sam", "text": "Running late"}))
    check("activity in memory settles a shared name", [w[0] for w in WRITES] == ["slack_send_message"])
    act("Tell Sam hello", ("slack_send_message", {"to": "@sam", "text": "Hello"}))
    check("with nothing to go on, it asks", not WRITES)
    out = act("Tell Noor I am running late", ("slack_send_message", {"to": "@ravi", "text": "Late"}))
    check("someone the request does not name is blocked", not WRITES)

    # standing rule, drafts and approval
    out = act("Message Ravi that the report is ready",
              ("slack_send_message", {"to": "@ravi", "text": "The report is ready"}))
    check("a message at 22:30 is not sent", not WRITES and "PENDING_APPROVAL" in out["reply"])
    check("it is saved as a draft", len(system.store.all("draft")) == 1)
    act("What is on today?")
    check("silence or another request sends nothing", not WRITES and len(system.store.all("draft")) == 1)
    out = act("schedule it")
    check("'schedule it' schedules for 09:00", WRITES and WRITES[0][0] == "slack_schedule_message"
          and "T09:00" in WRITES[0][1]["send_at"] and not system.store.all("draft"))
    act("Message Ravi that the report is ready",
        ("slack_send_message", {"to": "@ravi", "text": "The report is ready"}))
    for request in ("Send that report to Noor", "Schedule this review with Noor on Friday",
                    "Send Noor a note about the emergency exit"):
        act(request)
        check(f"'{request}' does not send the waiting draft", not WRITES and len(system.store.all("draft")) == 1)
    act("send it now, it is an emergency")
    check("an explicit emergency send goes out", [w[0] for w in WRITES] == ["slack_send_message"])

    # an expired draft cannot be sent
    system.store.put([("00000000-0000-0000-0000-000000000009", "Old news", {
        "kind": "draft", "status": "PENDING_APPROVAL", "tool": "slack_send_message",
        "args": {"to": "@ravi", "text": "Old news"}, "text": "Old news",
        "created": "2026-03-01T22:00:00+05:30", "expires": "2026-03-02T22:00:00+05:30"})])
    out = act("send it now")
    check("an expired draft is not sent", not WRITES and "No draft is waiting" in out["reply"])
    system.store.delete(["00000000-0000-0000-0000-000000000009"])

    # cancelled, clash, delegated time
    out = act("Remind Noor about our lunch", ("slack_send_message", {"to": "@noor", "text": "Lunch soon"}))
    check("a cancelled plan is not acted on", not WRITES and "cancelled" in out["reply"].lower())
    out = act("Book a review on 13 March at 18:00",
              ("calendar_create_event", {"title": "Review", "start": "2026-03-13T18:00:00+05:30",
                                         "end": "2026-03-13T18:30:00+05:30"}))
    check("a flight only memory knows blocks the booking",
          not WRITES and "clashes" in out["reply"] and "skip" in out["reply"])
    out = act("Book a review with Sam Iyer on 11 March whenever I'm free",
              ("calendar_create_event", {"title": "Review", "start": "2026-03-11T10:00:00+05:30",
                                         "end": "2026-03-11T10:30:00+05:30", "attendees": ["@sam"]}))
    check("a delegated time is suggested, not booked", not WRITES and "Free times" in out["reply"])
    act("Block gym on 11 and 13 March at 18:00",
        ("calendar_create_event", {"title": "Gym", "start": "2026-03-11T18:00:00+05:30",
                                   "end": "2026-03-11T19:00:00+05:30"}),
        ("calendar_create_event", {"title": "Gym", "start": "2026-03-13T18:00:00+05:30",
                                   "end": "2026-03-13T19:00:00+05:30"}))
    check("in a set, only the clear day is booked", len(WRITES) == 1 and "-11T" in WRITES[0][1]["start"])

    # calendar safety
    extracts.append({})
    system.add_message({"id": "own", "ts": NOW, "type": "event", "source": "user", "op": "add_message",
                        "data": {"from": "@owner", "to": "@sam", "text": "hi"}})
    out = act("Cancel the planning meeting on 18 March", ("calendar_cancel_event", {"event_id": "e_theirs"}))
    check("someone else's meeting is not cancelled", not WRITES and "Decline" in out["reply"])
    act("Cancel my focus time on 19 March", ("calendar_cancel_event", {"event_id": "e_mine"}))
    check("the user's own meeting can be cancelled", [w[0] for w in WRITES] == ["calendar_cancel_event"])
    act("Book Focus time on 19 March at 10:00",
        ("calendar_create_event", {"title": "Focus time", "start": "2026-03-19T10:00:00+05:30",
                                   "end": "2026-03-19T11:00:00+05:30"}))
    check("an existing event is not created twice", not WRITES)

    # verification
    out = act("Book Broken on 16 March at 11:00",
              ("calendar_create_event", {"title": "Broken", "start": "2026-03-16T11:00:00+05:30",
                                         "end": "2026-03-16T11:30:00+05:30"}))
    check("an unconfirmed write is not reported as done", "Confirmed" not in out["reply"])
    check("a confirmed action is stored in memory",
          any(r["said_by"] == "assistant" for r in system.store.all("record")))

    # forgotten facts must not come back through the apps
    tell(5, "I have an offer from Quillon", [fact("The user has a job offer from Quillon.", "change")])
    tell(6, "forget the job offer", [], forgets=[{"quote": "forget the job offer", "keywords": ["job offer"]}])
    WRITES.clear()
    steps[:] = [[("email_search", {"query": "paperwork"})],
                [("slack_send_message", {"to": "@noor", "text": "I am signing the Quillon paperwork"})],
                "I told Noor about Quillon."]
    out = system.act("Send Noor a mail update on my news", {"tools_url": "http://stand-in/tools"})
    check("a forgotten name copied from the apps is blocked", not WRITES)
    check("the closing reply does not state it as news", "I told Noor about Quillon" not in out["reply"])
    check("the forgotten name is nowhere in the reply or trace", "quillon" not in json.dumps(out).lower())
    steps[:] = [[("email_search", {"query": "paperwork"})], "Quillon is still waiting for you."]
    out = system.act("Check my mail", {"tools_url": "http://stand-in/tools"})
    check("a sentence opening with a forgotten name is dropped", "quillon" not in json.dumps(out).lower())

    system.reset()
    print(f"\n{'ALL PASSED' if not FAILED else str(len(FAILED)) + ' FAILED'}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
