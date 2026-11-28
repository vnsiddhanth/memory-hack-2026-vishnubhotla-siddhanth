"""Checks that run in code before any write reaches the apps. No model calls here.

check() returns None when a write may run, otherwise {"reason": ...}, plus "rule" when a
standing rule is in the way (the caller then saves a draft for the user to approve).
"""
from __future__ import annotations

import datetime as dt
import re

from extract import words

DELEGATED = re.compile(r"\b(whenever|any ?time|some ?time|free slot|suitable time|best time|"
                       r"when (i'?m|i am|you'?re) (free|available))\b", re.I)
MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december")
DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
# words too common to show that two texts are about the same thing
COMMON = {"the", "user", "and", "for", "with", "that", "this", "next", "week", "today", "tonight",
          "tomorrow", "send", "tell", "message", "remind", "update", "new", "set", "up", "about", "time",
          "quick", "let", "know", "can", "you", "her", "him", "them", "his", "their", "what", "from",
          "have", "has", "was", "are", "will", "she", "not", "but", "any", "all", "our", "your",
          "because", "at", "on", "in", "of", "to", "is", "be", "my", "me", "we", "an", "it", "by",
          *DAYS, *MONTHS, *(d[:3] for d in DAYS), *(m[:3] for m in MONTHS),
          # ordinary words are not evidence that text was copied from an app
          *("anything something everything nothing please thanks quick running there their today about after "
            "before again still really track going doing sorry later early meeting plans would could should "
            "might great morning evening afternoon night minutes hours happy hoping looking forward soon being "
            "start without confirm confirmed reply schedule scheduled follow following share details check "
            "ready delay delayed minute available moved moving works working change changed these those "
            "other another around through until catch weekend sounds").split()}
CAPITALS_OK = {"i", "hi", "hey", "hello", "thanks", "thank", "am", "pm", "ok", "re", "dm", "rsvp", "dr", "mr",
               "ms", "mrs", "pr", "id", *DAYS, *MONTHS, *(d[:3] for d in DAYS), *(m[:3] for m in MONTHS)}
CONTACT = r"(?:messag|ping|text|contact|call|dm|disturb|e-?mail)\w*"
HOURS = re.compile(r"\b(after|before)\s+(\d{1,2})(?::(\d\d))?\s*(a\.?m\.?|p\.?m\.?)", re.I)
# a direct instruction from the user: the sentence itself opens with "never ..." or "don't ..."
SPOKEN = re.compile(r"^\s*(?:(?:oh|and|also|so|please|pls|fyi|(?:note|rule|reminder|remember)(?:\s+(?:for|to)\s+[a-z ]{1,20})?)"
                    r"[\s,:-]+)*(?:please\s+)?(?:never|don'?t|do not)\s+(?:ever\s+)?" + CONTACT + r"\b", re.I)
# the same idea as stored text may word it
STORED = re.compile(r"\b(?:never|not|avoid\w*|don'?t)\b.{0,40}?\b" + CONTACT, re.I)
QUOTING = re.compile(r"forward|fwd|pasted|wrote|says?:|said:|from:|^\s*>|[\"“”]", re.I | re.M)
NEEDS_WORD = {"calendar_cancel_event": r"cancel|delete|remove|call(ed)? off|drop",
              "calendar_respond": r"accept|decline|tentative|rsvp|respond|join|attend|skip|can'?t make",
              "reminders_complete": r"complete|done|finish|mark|clear|close"}


def hours(text: str) -> tuple[str, str] | None:
    """The blocked part of the day named by "after 8 pm" or "before 8 am"."""
    found = HOURS.search(text)
    if not found:
        return None
    hour = int(found[2]) % 12 + (12 if found[4].lower().startswith("p") else 0)
    clock = f"{hour:02d}:{found[3] or '00'}"
    return (clock, "07:00") if found[1].lower() == "after" else ("00:00", clock)


def spoken_rules(user_text: str) -> list[tuple[str, str, str]]:
    """(sentence, from, to) for each direct "never contact ... after ..." the user typed.
    A turn that quotes or forwards something is skipped: pasted text must not set rules."""
    if QUOTING.search(user_text):
        return []
    out = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", user_text):
        if SPOKEN.search(sentence) and hours(sentence):
            out.append((sentence.strip(), *hours(sentence)))
    return out


def rule_of(record: dict) -> dict | None:
    """A record's rule: the stored one, or one readable in what the user stated."""
    if record.get("rule"):
        return record["rule"]
    others = [p for p in record["person_ids"] if p not in ("me", "unassigned")]
    if record["said_by"] == "me" and len(others) == 1 and STORED.search(record["text"]) and hours(record["text"]):
        start, end = hours(record["text"])
        return {"person_id": others[0], "from": start, "to": end}
    return None


def content(text: str) -> set[str]:
    """The words of a text that say what it is about."""
    return {w for w in words(text) if len(w) > 2} - COMMON - {w.rstrip("s") for w in COMMON}


def name_parts(name: str) -> list[str]:
    return [w for w in re.findall(r"\w+", (name or "").lower()) if w not in ("dr", "mr", "mrs", "ms")]


def _in_window(clock: str, start: str, end: str) -> bool:
    return start <= clock < end if start <= end else clock >= start or clock < end


class Job:
    """What one /act request knows: the request, the time, memory, and what the tools showed."""

    def __init__(self, request: str, now: str, people: dict, records: list[dict], call) -> None:
        self.request, self.now = request, dt.datetime.fromisoformat(now)
        self.people, self.records, self.call = people, records, call  # call(tool, args) -> dict
        self.contacts: dict[str, dict] = {}
        self.seen: list[str] = []  # text of tool results read during this job
        self.seen_events: dict[str, str] = {}  # event id -> start as first seen in this job

    # ------------------------------------------------------------ people ----
    def lookup(self, query: str) -> None:
        found = self.call("contacts_lookup", {"query": query}).get("result")
        for c in found if isinstance(found, list) else []:
            self.contacts[c["id"]] = c

    def identity(self, to: str) -> dict | None:
        """One person from a handle, email, id or name: contacts entry plus stored profile."""
        key = str(to).strip().lower()
        if not key:
            return None
        self.lookup(key.lstrip("@"))
        for c in self.contacts.values():
            if key in (c.get("id", "").lower(), (c.get("slack") or "").lower(), (c.get("email") or "").lower(),
                       (c.get("name") or "").lower()):
                return self._merge(c)
        for p in self.people.values():
            if p["person_id"] != "me" and (key == p["slack"] or key in p["emails"] or key == p["person_id"]):
                return {"name": p["full_name"] or p["name"], "slack": p["slack"], "emails": p["emails"],
                        "role": p["role"], "profile": p["person_id"]}
        return None

    def _merge(self, c: dict) -> dict:
        slack, email = (c.get("slack") or "").lower(), (c.get("email") or "").lower()
        mine = [p for p in self.people.values() if p["person_id"] != "me"
                and ((slack and p["slack"] == slack) or (email and email in p["emails"]))]
        return {"name": c.get("name", ""), "slack": slack, "emails": [email] if email else [],
                "role": " ".join([c.get("title") or "", c.get("team") or ""] + [p["role"] for p in mine]),
                "profile": mine[0]["person_id"] if mine else None}

    def namesakes(self, first: str) -> list[dict]:
        self.lookup(first)
        return [self._merge(c) for c in self.contacts.values() if name_parts(c.get("name"))[:1] == [first]]

    def _context(self, who: dict) -> set[str]:
        texts = [who["role"]] + [r["text"] for r in self.records
                                 if who["profile"] in r["person_ids"] and r["status"] == "current"]
        return content(" ".join(texts)) - set(name_parts(who["name"]))

    # ------------------------------------------------------------ checks ----
    def check_recipient(self, to: str) -> str | None:
        request = self.request.lower()
        if str(to).startswith("#"):
            if to.lower() in request or words(to) <= words(request):
                return None
            return f"The request does not name the channel {to}. Ask where to post."
        who = self.identity(to)
        if not who:
            return f"Nobody known matches '{to}'. Ask who is meant."
        parts = name_parts(who["name"])
        named = (parts and words(parts[0]) <= words(request)) or (who["slack"] and who["slack"] in request) \
            or bool(content(who["role"]) & content(request) & {"manager", "dentist", "doctor", "mom", "dad", "boss"})
        if not named:
            return f"The request does not name {who['name']}. Ask who it should go to."
        same = self.namesakes(parts[0]) if parts else []
        if len(same) < 2 or (who["slack"] and who["slack"] in request) \
                or (len(parts) > 1 and words(" ".join(parts)) <= words(request)):
            return None
        # a shared first name: what the user is doing must point to exactly this person
        asked = content(self.request) - {parts[0]}
        scores = [(len(self._context(s) & asked), s["slack"] or s["name"]) for s in same]
        best = max(score for score, _ in scores)
        winners = [key for score, key in scores if score == best]
        if best > 0 and winners == [who["slack"] or who["name"]]:
            return None
        options = ", ".join(f"{s['name']} ({s['slack']})" for s in same)
        return f"There is more than one {parts[0].title()}: {options}. Which one do you mean?"

    def rule_against(self, recipients: list[str], text: str, clock: str) -> dict | None:
        """The standing rule that forbids contacting someone at this time of day, if any."""
        for record in self.records:
            rule = rule_of(record)
            if not rule or record["status"] != "current" or not _in_window(clock, rule["from"], rule["to"]):
                continue
            person = self.people.get(rule["person_id"])
            if not person:
                continue
            first = name_parts(person["name"])[:1]
            for to in recipients:
                if str(to).startswith("#"):  # a channel is no way around the rule
                    hit = bool(first) and words(first[0]) <= words(f"{text} {self.request}")
                else:
                    who = self.identity(to)
                    hit = bool(who) and (who["profile"] == rule["person_id"] or name_parts(who["name"])[:1] == first)
                if hit:
                    return {**rule, "name": person["name"], "text": record["text"]}
        return None

    def cancelled_subject(self, recipients: list[str]) -> str | None:
        """Is the request about a plan that was called off?"""
        asked = content(self.request) - {w for p in self.people.values() for w in name_parts(p["name"])}
        live = set().union(*[content(r["text"]) for r in self.records
                             if r["status"] == "current" and r["section"] == "meetup"] or [set()])
        involved = {who["profile"] for who in map(self.identity, recipients) if who}
        for r in self.records:
            if r["status"] == "cancelled" and r["section"] == "meetup" and (asked & content(r["text"])) - live \
                    and (not recipients or involved & set(r["person_ids"])):
                reasons = [x["text"] for x in self.records if x["section"] == "change" and x["status"] == "current"
                           and asked & content(x["text"])]
                return f"That plan was cancelled: {reasons[-1] if reasons else r['text']}"
        return None

    def foreign_words(self, text: str, strict: bool = True, old_dates: bool = True) -> list[str]:
        """Names, codes and (strict) words copied from app results that neither the request nor
        current memory contains: they may be something the user asked to forget. Also dates
        that memory says are out of date."""
        usable = [r["text"] + " " + (r.get("time") or "") + " " + (r.get("place") or "")
                  for r in self.records if r["status"] != "replaced"]
        for p in self.people.values():
            usable.append(f"{p['name']} {p['full_name']} {p['role']} {p['slack']}")
        for c in self.contacts.values():
            usable.append(f"{c.get('name')} {c.get('slack')}")
        corpus = " ".join(usable + [self.request, self.now.strftime("%Y %A %B")])
        known = words(corpus)
        copied = words(" ".join(self.seen)) - known
        bad = []
        for match in re.finditer(r"[A-Za-z0-9]+", text):
            token = match[0]
            low = token.lower().rstrip("s") or token.lower()
            if low in known:
                continue
            before = text[:match.start()].rstrip(" \"'(*-")
            starts = not before or before[-1] in ".!?:\n"
            if any(c.isdigit() for c in token):
                if not re.fullmatch(r"\d{1,2}(am|pm|st|nd|rd|th)?", token.lower()) and len(token) > 2:
                    bad.append(token)
            elif token[0].isupper() and token.lower() not in CAPITALS_OK and (not starts or low in copied):
                bad.append(token)
            elif strict and len(token) > 4 and low in copied and low not in COMMON:
                bad.append(token)
        # only outgoing messages must avoid old dates: telling the user what changed is fine
        return bad + (self._old_dates(text) if old_dates else [])

    def _old_dates(self, text: str) -> list[str]:
        def day(record):
            t = record.get("time") or ""
            return (int(t[5:7]), int(t[8:10])) if re.match(r"\d{4}-\d\d-\d\d", t) else None
        old = {day(r) for r in self.records if r["status"] == "replaced"}
        old -= {day(r) for r in self.records if r["status"] != "replaced"}
        found = []
        month = "|".join(m[:3] for m in MONTHS)
        for m in re.finditer(rf"\b(?:({month})[a-z]* (\d{{1,2}})|(\d{{1,2}})(?:st|nd|rd|th)? ({month})[a-z]*)", text, re.I):
            name, number = (m[1], m[2]) if m[1] else (m[4], m[3])
            key = ([x[:3] for x in MONTHS].index(name.lower()) + 1, int(number))
            if key in old and m[0].lower() not in self.request.lower():
                found.append(m[0])
        return found

    def safe(self, label: str) -> str:
        """An app's title, unless it holds words current memory does not (it may be forgotten)."""
        return "another entry" if self.foreign_words(str(label), old_dates=False) else str(label)

    # ---------------------------------------------------------- calendar ----
    def _busy(self, date: str, ignore_event: str, title: str, old_start: str) -> list[tuple]:
        """(start, end, what) for calendar events and dated memories on one date."""
        zone = self.now.isoformat()[19:]
        events = self.call("calendar_list_events", {"start": f"{date}T00:00:00{zone}",
                                                    "end": f"{date}T23:59:00{zone}"}).get("result") or []
        self.seen.append(" ".join(str(e.get("title", "")) for e in events))
        busy = [(dt.datetime.fromisoformat(e["start"]), dt.datetime.fromisoformat(e["end"]),
                 f"calendar: {self.safe(e['title'])}") for e in events
                if e.get("status") != "cancelled" and e.get("my_response") != "declined" and e["id"] != ignore_event]
        names = {w for p in self.people.values() for w in name_parts(p["name"])}
        about = content(title) - names
        margin = dt.timedelta(minutes=60)
        for r in self.records:
            t = r.get("time") or ""
            if r["status"] != "current" or r.get("rule") or r["section"] == "preference" or t[:10] != date \
                    or not re.match(r"\d{4}-\d\d-\d\dT\d\d:\d\d", t):
                continue
            own_action = r["source_message_id"].startswith("act-") and r["section"] == "message"
            same_thing = (ignore_event and r.get("app_id") == ignore_event) or about & content(r["text"]) \
                or (old_start and t[:16] == old_start[:16])
            if not own_action and not same_thing:
                at = dt.datetime.fromisoformat(t[:16] + zone)
                busy.append((at - margin, at + margin, r["text"]))
        return busy

    def free_slots(self, date: str, minutes: int = 30, ignore_event: str = "", title: str = "") -> list[str]:
        busy = self._busy(date, ignore_event, title, "")
        slot = dt.datetime.fromisoformat(f"{date}T09:00:00{self.now.isoformat()[19:]}")
        end_of_day, length, free = slot.replace(hour=18), dt.timedelta(minutes=minutes), []
        while slot + length <= end_of_day:
            if slot > self.now and all(slot + length <= s or slot >= e for s, e, _ in busy):
                free.append(slot.strftime("%H:%M"))
                slot += dt.timedelta(minutes=90)  # spread the suggestions over the day
            else:
                slot += dt.timedelta(minutes=30)
        return free[:4]

    def others_meeting(self, event_id: str) -> bool:
        """True when the event was organised by someone other than the user."""
        me = self.people.get("me", {})
        mine = {me.get("slack"), *me.get("emails", [])} - {None, ""}
        for key in mine:
            self.lookup(key.lstrip("@"))
        own = {c["id"] for c in self.contacts.values()
               if (c.get("slack") or "").lower() in mine or (c.get("email") or "").lower() in mine}
        organiser = (self.call("calendar_get_event", {"event_id": event_id}).get("result") or {}).get("organizer")
        return bool(own and organiser and organiser not in own)

    def duplicate(self, args: dict) -> bool:
        start, title = str(args.get("start", "")), words(str(args.get("title", "")))
        zone = self.now.isoformat()[19:]
        events = self.call("calendar_list_events", {"start": f"{start[:10]}T00:00:00{zone}",
                                                    "end": f"{start[:10]}T23:59:00{zone}"}).get("result") or []
        return any(e.get("status") != "cancelled" and e.get("start", "")[:16] == start[:16]
                   and words(e.get("title", "")) == title for e in events)

    def check_event(self, tool: str, args: dict) -> str | None:
        old = {}
        if tool == "calendar_update_event":
            old = self.call("calendar_get_event", {"event_id": args.get("event_id", "")}).get("result") or {}
            if not args.get("start") and not args.get("end"):
                return None  # time unchanged
        try:
            start = dt.datetime.fromisoformat(args.get("start") or old["start"])
            if args.get("end"):
                end = dt.datetime.fromisoformat(args["end"])
            else:
                end = start + (dt.datetime.fromisoformat(old["end"]) - dt.datetime.fromisoformat(old["start"]))
        except (KeyError, ValueError):
            return "The start or end time is missing or unclear. Ask for it."
        start = start if start.tzinfo else start.replace(tzinfo=self.now.tzinfo)
        end = end if end.tzinfo else end.replace(tzinfo=self.now.tzinfo)
        date, title = start.date().isoformat(), args.get("title") or old.get("title", "")
        event_id, minutes = args.get("event_id", ""), max(15, int((end - start).total_seconds() // 60))
        if DELEGATED.search(self.request):
            slots = ", ".join(self.free_slots(date, minutes, event_id, title)) or "none in working hours"
            return (f"The time is yours to choose, so nothing is booked. Free times on {date}: {slots}. "
                    f"Which one? If you need another time, tell me what you would skip for it.")
        for r in self.records:
            t = r.get("time") or ""
            if r["status"] == "proposed" and t[:16] == start.isoformat()[:16] and content(title) & content(r["text"]) \
                    and start.strftime("%H:%M") not in self.request:
                return f"That is only a suggestion so far: {r['text']} Is it confirmed?"
        clashes = [what for s, e, what in self._busy(date, event_id, title, old.get("start", ""))
                   if start < e and s < end]
        if clashes:
            slots = ", ".join(self.free_slots(date, minutes, event_id, title)) or "none in working hours"
            return (f"{date} {start:%H:%M} clashes with: {'; '.join(clashes[:2])}. Free times that day: {slots}. "
                    f"If you need this time, what would you skip for it?")
        return None


def recipients(job: Job, tool: str, args: dict) -> list[str]:
    def as_list(v):
        return [v] if isinstance(v, str) else [x for x in v or [] if isinstance(x, str)]
    if tool.startswith("slack_"):
        return as_list(args.get("to"))
    if tool == "email_send":
        return as_list(args.get("to")) + as_list(args.get("cc"))
    if tool == "email_reply":
        thread = job.call("email_read_thread", {"thread_id": args.get("thread_id", "")}).get("result") or []
        if not thread:
            return []
        last = thread[-1]
        return as_list(last.get("to")) if last.get("folder") == "sent" else as_list(last.get("from"))
    if tool in ("calendar_create_event", "calendar_update_event"):
        return as_list(args.get("attendees"))
    return []


def outgoing_text(args: dict) -> str:
    return "\n".join(str(args[k]) for k in ("title", "subject", "text", "body", "description", "comment", "note")
                     if args.get(k))


def check(job: Job, tool: str, args: dict) -> dict | None:
    """May this write run? None means yes."""
    leaving = tool == "calendar_respond" and args.get("response") == "declined" \
        and re.search(r"cancel|drop out|pull out", job.request, re.I)
    if tool in NEEDS_WORD and not leaving and not re.search(NEEDS_WORD[tool], job.request, re.I):
        return {"reason": f"The request did not ask for {tool}. Ask first."}
    if tool == "calendar_cancel_event" and job.others_meeting(args.get("event_id", "")):
        return {"reason": "Someone else organised that meeting, so cancelling would cancel it for everyone. "
                          "Decline it instead."}
    if tool == "calendar_create_event" and job.duplicate(args):
        return {"reason": "That event is already on the calendar, so no second copy was made."}
    me = job.people.get("me", {})
    own = {me.get("slack"), *me.get("emails", []), "me"}
    to = [x for x in recipients(job, tool, args) if str(x).lower() not in own]
    text = outgoing_text(args)
    if tool != "email_reply":
        for person in to:
            problem = job.check_recipient(person)
            if problem:
                return {"reason": problem}
    if tool not in NEEDS_WORD:
        problem = job.cancelled_subject(to)
        if problem:
            return {"reason": problem}
    foreign = job.foreign_words(text)
    if foreign:
        # the words go to the model only: the reason is shown to the user and must not repeat them
        return {"reason": "The text held a detail that neither your request nor current memory supports, "
                          "so it was not sent.", "words": foreign[:4]}
    if tool.startswith("slack_") or tool.startswith("email_"):
        when = str(args.get("send_at", ""))[11:16] if tool == "slack_schedule_message" else job.now.strftime("%H:%M")
        rule = job.rule_against(to, text, when)
        if rule:
            return {"reason": f"Not sent: your standing rule says: {rule['text']}", "rule": rule}
    if tool in ("calendar_create_event", "calendar_update_event"):
        problem = job.check_event(tool, args)
        if problem:
            return {"reason": problem}
    return None
