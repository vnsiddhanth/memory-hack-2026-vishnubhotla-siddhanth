"""Likes, dislikes, diets and health restrictions; the questions the assistant has for the
user; the meal reminder; and lists of messages. Everything here is plain code, no model calls.

Questions are stored as points of kind "question" until answered.
"""
from __future__ import annotations

import datetime as dt
import re
import uuid

import guard
from extract import words

TASTES = ("allergy", "intolerance", "avoid", "like", "dislike", "diet")
HEALTH = ("allergy", "intolerance", "avoid")
LIKES = ("like", "dislike")
DEFAULT_DAYS = 30
OPTIONS = {"duration": ["7 days", "30 days", "90 days"],
           "still_avoiding": ["Yes, 30 more days", "No, I stopped"],
           "still_likes": ["Yes", "No"]}

# the user plainly ending something
ENDED = re.compile(r"\b(no longer|not any ?more|anymore|stopp?(?:ed|ing)|quit|gone off|dropp?(?:ed|ing)|giv(?:en|ing) up|"
                   r"don'?t (?:like|eat|enjoy)|doesn'?t (?:like|eat|enjoy)|can now (?:eat|have))\b", re.I)
SPOKEN_AVOID = re.compile(
    r"\b(?:doctor|physician|dietician|nutritionist|dentist|dr\.? \w+)\s+(?:has\s+)?(?:asked|told|advised|wants)\s+"
    r"me\s+(?:to\s+)?(?:avoid(?:ing)?|stop (?:eating|having|drinking))\s+([a-z][a-z '-]{1,40}?)"
    r"(?:\s+for\s+(\d+|a|an|one|two|three|four|six)\s+(day|week|month)s?)?(?=[.,;!?]|\s+(?:and|so|but|because)\b|$)",
    re.I)
SPOKEN_ALLERGY = re.compile(r"\bI(?:'m| am)\s+allergic\s+to\s+([a-z][a-z '-]{1,40}?)(?=[.,;!?]|\s+(?:and|so|but)\b|$)", re.I)

MEAL = re.compile(r"\b(breakfast|brunch|lunch|dinner|supper|meal|restaurant|cafe|picnic|party|outing|treat|"
                  r"eat(?:ing)? out|cook(?:ing)?)\b", re.I)
PLANNING = re.compile(r"\b(plan|book|host|hosting|invite|reserve|organi[sz]e|set up|cook|going|take|order|menu)\w*", re.I)
LIST_ASK = re.compile(
    r"^\s*(?:(?:please|can you|could you)\s+)?(?:show|list|display)\b.{0,40}\b(?:messages?|slack|drafts?|scheduled)\b|"
    r"^\s*what(?:\s+(?:slack|scheduled|unsent))?\s+(?:messages?|drafts?)\b.{0,40}\b(?:do i have|have i|"
    r"did i (?:send|schedule)|are (?:there|scheduled|waiting))|^\s*what(?:'s| is| have i)\s+scheduled\b", re.I)

CLINICIAN = re.compile(r"\b(doctor|dr|physician|dietician|nutritionist|dentist)\b", re.I)
# wording that says the user is the one it applies to
ABOUT_USER = re.compile(r"\b(?:told|asked|advised) (?:me|the user)\b|^the user (?:is|was|must|should|has|likes|"
                        r"dislikes|loves|hates|avoids|prefers|said: (?:i\b|my\b))|^the user said: .*\b(?:i am|i'm|me to)\b",
                        re.I)

AMOUNTS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
UNITS = {"day": 1, "week": 7, "month": 30}


def days_of(number: str, unit: str) -> int:
    return (AMOUNTS.get(number.lower()) or int(number)) * UNITS[unit.lower()]


def add_days(stamp: str, days: int) -> str:
    return (dt.datetime.fromisoformat(stamp) + dt.timedelta(days=days)).isoformat()


def spoken_health(user_text: str) -> list[tuple[str, str, int | None, str]]:
    """(taste, item, days, sentence) for health statements the user typed. Quoted or forwarded
    text is skipped."""
    if guard.QUOTING.search(user_text):
        return []
    out = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", user_text):
        for m in SPOKEN_AVOID.finditer(sentence):
            out.append(("avoid", m[1].strip(), days_of(m[2], m[3]) if m[2] else None, sentence.strip()))
        for m in SPOKEN_ALLERGY.finditer(sentence):
            out.append(("allergy", m[1].strip(), None, sentence.strip()))
    return out


def same_item(a: dict, b: dict) -> bool:
    x, y = words(a.get("item") or ""), words(b.get("item") or "")
    return bool(x and y) and (x <= y or y <= x)


# ---------------------------------------------------------------- questions ----
def owner(record: dict, people: dict) -> str:
    """Whose preference or restriction is this: a person id, or "me". The clinician who gave
    the advice is not the one it applies to."""
    others = [p for p in record["person_ids"] if p in people and p != "me" and not CLINICIAN.search(
        f"{people[p]['name']} {people[p].get('role', '')}")]
    if not others or ("me" in record["person_ids"] and ABOUT_USER.search(record["text"])):
        return "me"
    return others[0]


def _who(record: dict, people: dict) -> str:
    pid = owner(record, people)
    return "you" if pid == "me" else people[pid]["name"]


def ask(store, qtype: str, record: dict, people: dict, now: str) -> None:
    """Put a question on the pending list, once per record and kind."""
    if any(q["record_id"] == record["id"] and q["qtype"] == qtype for q in store.all("question")):
        return
    who, item = _who(record, people), record.get("item") or "that"
    do = "Do you" if who == "you" else f"Does {who}"
    text = {
        "duration": f"How long should {who} avoid {item}? I have set {DEFAULT_DAYS} days for now.",
        "still_avoiding": f"{'Are you' if who == 'you' else f'Is {who}'} still avoiding {item}? "
                          f"If so, for how much longer?",
        "still_likes": f"{do} still {record.get('taste') or 'like'} {item}?"}[qtype]
    store.put([(str(uuid.uuid4()), text, {"kind": "question", "qtype": qtype, "text": text,
                                          "record_id": record["id"], "created": now})])


def check_expiry(store, records: list[dict], people: dict, now: str) -> None:
    """A restriction past its period stays, marked unconfirmed, and the user is asked."""
    for r in records:
        if r.get("taste") == "avoid" and r["status"] == "current" and r.get("expires") \
                and r["expires"][:10] < now[:10] and not r["needs_confirmation"]:
            r["needs_confirmation"] = True
            store.set_fields([r["id"]], {"needs_confirmation": True})
            store.delete([q["id"] for q in store.all("question") if q["record_id"] == r["id"]])
            ask(store, "still_avoiding", r, people, now)


def read_answer(text: str) -> tuple[str, int | None] | None:
    """Understand a typed reply: ("yes", days), ("no", None) or ("days", n). None if unclear."""
    t = text.strip().lower()
    span = re.search(r"\b(\d+|a|an|one|two|three|four|five|six)\s+(?:more\s+)?(day|week|month)s?\b", t)
    days = days_of(span[1], span[2]) if span else None
    if re.search(r"\b(forever|permanently|always)\b", t):
        days = 3650
    if re.match(r"(no\b|nope|not any ?more|i stopped|stopped)", t) or re.search(r"\bno longer\b", t):
        return "no", None
    if re.match(r"(yes\b|yeah|yep|still|i do\b|i am\b|she does|he does|they do)", t):
        return "yes", days
    return ("days", days) if days else None


def apply_answer(store, question: dict, text: str, records: list[dict], now: str) -> str:
    record = next((r for r in records if r["id"] == question["record_id"]), None)
    if not record:
        store.delete([question["id"]])
        return "That is no longer stored."
    answer = read_answer(text)
    qtype = question["qtype"]
    if not answer or (qtype == "duration" and answer[0] == "yes" and not answer[1]) \
            or (qtype == "still_likes" and answer[0] == "days"):
        return f"I did not catch that. {question['text']}"
    kind, days = answer
    if kind == "no" and qtype == "duration":
        return f"I did not catch that. {question['text']}"
    item = record.get("item") or "that"
    if kind == "no":
        status = "cancelled" if qtype == "still_avoiding" else "replaced"
        store.set_fields([record["id"]], {"status": status, "changed_on": now, "needs_confirmation": False})
        reply = f"Noted: {item} is no longer " + ("being avoided." if qtype == "still_avoiding" else "current.")
    elif qtype == "still_likes":
        store.set_fields([record["id"]], {"needs_confirmation": False})
        reply = f"Noted: still {record.get('taste') or 'like'}s {item}."
    else:
        days = days or DEFAULT_DAYS
        expires = add_days(now, days)
        store.set_fields([record["id"]], {"expires": expires, "needs_confirmation": False})
        reply = f"Noted: avoiding {item} for {days} days, until {expires[:10]}."
    store.delete([question["id"]])
    return reply


# ------------------------------------------------------------ meal reminder ----
def meal_reminder(text: str, used: list[dict], people: dict, records: list[dict]) -> tuple[str, list[dict]]:
    """For a meal or outing plan: what the user and the people involved can't, shouldn't, like
    and dislike. Returns ("", []) when there is no live plan, e.g. it was cancelled."""
    plans = [r for r in used if r["section"] == "meetup" and r["status"] in ("current", "proposed")
             and MEAL.search(r["text"])]
    if not plans:
        called_off = any(r["status"] == "cancelled" and MEAL.search(r["text"]) for r in used)
        if called_off or not (MEAL.search(text) and PLANNING.search(text)):
            return "", []
    named = words(text)
    involved = {"me"} | {pid for r in plans for pid in r["person_ids"]} \
        | {pid for pid, p in people.items() if pid != "me" and words(p["name"].split()[0]) <= named}
    lines, sources = [], []
    labels = {"allergy": "allergic to", "intolerance": "intolerant to", "avoid": "avoiding",
              "like": "likes", "dislike": "dislikes", "diet": "diet:"}
    for pid in sorted(involved, key=lambda x: (x != "me", x)):
        if pid != "me" and pid not in people:
            continue
        facts = []
        for r in records:
            wanted = r.get("taste") in HEALTH or r.get("food")  # a liked TV show is no food reminder
            if r["status"] == "current" and wanted and r.get("taste") in labels and r.get("item") \
                    and owner(r, people) == pid:
                unsure = " (unconfirmed)" if r.get("needs_confirmation") else ""
                facts.append(f"{labels[r['taste']]} {r['item']}{unsure}")
                sources.append(r)
        if facts:
            name = "you" if pid == "me" else people[pid]["name"]
            lines.append(f"{name}: {', '.join(dict.fromkeys(facts))}")
    return (f"Food reminder - {'; '.join(lines)}." if lines else ""), sources


# ------------------------------------------------------------ message lists ----
def message_list(question: str, people: dict, records: list[dict], drafts: list[dict]) -> tuple[str, list[dict]]:
    """"Show my messages / scheduled messages": list what memory holds, newest first."""
    if not LIST_ASK.search(question):
        return "", []
    scheduled = bool(re.search(r"schedul|draft", question, re.I))
    named = {pid for pid, p in people.items()
             if pid != "me" and words(p["name"].split()[0]) <= words(question)}
    rows = [r for r in records if r["section"] == "message" and r["status"] in ("current", "proposed")
            and (not named or named & set(r["person_ids"]))
            and (not scheduled or "Scheduled to" in r["text"])]
    rows = sorted(rows, key=lambda r: r["message_time"], reverse=True)[:12]
    lines = [f"- {r['message_time'][:10]}, {r['said_by']}: {r['text']}" for r in rows]
    if scheduled:
        lines += [f"- waiting for your approval (not sent): {d['text']}" for d in drafts]
    if not lines:
        return "", []
    title = "Scheduled messages and drafts I know of:" if scheduled else "Messages I know of, newest first:"
    return title + "\n" + "\n".join(lines), rows
