"""The app at /app: chat, today, people, activity and search.

It uses the same memory as the evaluation endpoints; the harness never calls anything here.
This file only presents memory and passes the user's words to it: what is stored, changed or
forgotten is decided in memory.py and tastes.py.
"""
from __future__ import annotations

import datetime as dt
import hmac
import json
import os
import re
import threading
import traceback
import uuid
from pathlib import Path

import tastes

ROOT = Path(__file__).resolve().parent
PAGES = {"/app": ("app.html", "text/html; charset=utf-8"),
         "/app/app.css": ("app.css", "text/css; charset=utf-8"),
         "/app/app.js": ("app.js", "text/javascript; charset=utf-8")}
MAX_BODY = 64 * 1024   # bytes accepted by any /app request
MAX_TEXT = 4000        # characters of one chat message or search
HEADERS = {  # sent with every /app response
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; "
                               "base-uri 'none'; form-action 'self'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",  # personal data must not linger in a browser cache
}
LOCK = threading.Lock()  # one change at a time: two browser tabs must not interleave writes

QUESTION = re.compile(
    r"^(?:what|when|who|whom|where|which|why|how|show|list|display|any(?:thing|one))\b|"
    r"^(?:do|did|does|is|are|am|was|were|can|could|will|would|should|have|has)\s+"
    r"(?:i|my|we|you|he|she|they|there|the|anyone|any|it)\b", re.I)


class BadRequest(Exception):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def refuse(path: str, headers) -> tuple[int, str] | None:
    """Why this request may not reach the app, if it may not.

    Host check: stops another website reaching the app by pointing its own domain at this
    machine. Origin check: stops cross-site posts. APP_TOKEN, if set, protects the data."""
    allowed = os.environ.get("APP_ALLOWED_HOSTS") or "localhost,127.0.0.1,[::1]"
    host = (headers.get("Host") or "").lower()
    name = host.rsplit(":", 1)[0] if re.search(r":\d+$", host) else host
    if allowed != "*" and name not in [h.strip().lower() for h in allowed.split(",")]:
        return 403, "This address is not allowed to open the app."
    origin = (headers.get("Origin") or "").lower()
    if origin and origin.split("://", 1)[-1] != host:
        return 403, "Requests from other sites are not allowed."
    token = os.environ.get("APP_TOKEN", "")
    if token and path.split("?")[0].rstrip("/") not in PAGES \
            and not hmac.compare_digest((headers.get("X-App-Token") or "").encode(), token.encode()):
        return 401, "An access code is needed."
    return None


# ------------------------------------------------------------------- reading ----
def _now(people: list[dict]) -> str | None:
    return next((p.get("now") for p in people if p["person_id"] == "me"), None)


def _record(r: dict) -> dict:
    keys = ("id", "section", "text", "status", "said_by", "needs_confirmation", "time", "place", "taste", "item",
            "expires", "source_message_id", "message_time", "changed_on", "person_ids")
    out = {k: r.get(k) for k in keys}
    out["from_assistant"] = str(r.get("source_message_id", "")).startswith("act-")
    return out


def _questions(questions: list[dict]) -> list[dict]:
    return [{"id": q["id"], "text": q["text"], "options": tastes.OPTIONS[q["qtype"]], "record_id": q["record_id"]}
            for q in sorted(questions, key=lambda q: q["created"])]


def _data(system) -> dict:
    snap = system.store.snapshot()
    people = sorted(snap["person"], key=lambda p: (p["person_id"] != "me", p["name"].lower()))
    records = sorted(snap["record"], key=lambda r: r["message_time"], reverse=True)
    now = _now(people)
    upcoming = sorted((r for r in records if now and r["status"] in ("current", "proposed") and r.get("time")
                       and r["section"] in ("meetup", "location", "change", "money") and r["time"][:10] >= now[:10]),
                      key=lambda r: r["time"])
    return {
        "now": now,
        "people": [{"id": p["person_id"], "name": "You" if p["person_id"] == "me" else (p["full_name"] or p["name"]),
                    "slack": p["slack"], "emails": p["emails"], "role": p["role"]} for p in people],
        "records": [_record(r) for r in records],
        "upcoming": [r["id"] for r in upcoming[:10]],
        "questions": _questions(snap["question"]),
        "drafts": [{"id": d["id"], "text": d["text"], "to": d["args"].get("to"), "expires": d["expires"]}
                   for d in snap["draft"]
                   if not now or dt.datetime.fromisoformat(d["expires"]) > dt.datetime.fromisoformat(now)]}


def _search(system, query: str) -> dict:
    """The same hybrid search and reranking that /answer uses, shown as results."""
    found = system.store.hybrid_search(query, ("current", "proposed", "replaced", "cancelled"))
    ranked = system.store.rerank(query, found, 12)
    return {"results": [_record(r) for score, r in ranked if score >= -11.0]}


# ------------------------------------------------------------------ chatting ----
def split_message(text: str) -> tuple[str, str]:
    """(things to remember, things asked). Sentences are judged one by one."""
    told, asked = [], []
    for sentence in filter(None, (s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text))):
        asks = (sentence.endswith("?") or QUESTION.match(sentence)) and not re.search(r"\bforget\b", sentence, re.I)
        (asked if asks else told).append(sentence)
    return " ".join(told), " ".join(asked)


def _changes(before: dict, after: dict) -> dict:
    """What one message did to memory, so the user can see it."""
    added = [_record(r) for i, r in after.items() if i not in before]
    updated = [_record(r) for i, r in after.items() if i in before
               and (r["status"], r.get("needs_confirmation")) != (before[i]["status"], before[i].get("needs_confirmation"))]
    return {"added": added, "updated": updated, "removed": len([i for i in before if i not in after])}


def _chat(system, text: str, ts: str, reply_to: str) -> dict:
    store = system.store
    waiting = {q["id"]: q for q in store.all("question")}
    question = waiting.get(reply_to)
    # a typed answer counts only when it replies to the question just shown
    if question and len(text.split()) <= 12 and not text.endswith("?") and tastes.read_answer(text):
        reply = tastes.apply_answer(store, question, text, store.all("record"), ts)
        return {"reply": reply, "evidence": [], "questions": [], "changes": None}
    told, asked = split_message(text)
    lines, evidence, changes, new_questions, reminder = [], [], None, [], ""
    if told:
        before = {r["id"]: r for r in store.all("record")}
        system.add_message({"id": f"app-{uuid.uuid4().hex[:8]}", "ts": ts, "type": "chat",
                            "turns": [{"role": "user", "content": told}]})
        snap = store.snapshot()
        after = {r["id"]: r for r in snap["record"]}
        changes = _changes(before, after)
        new_questions = [q for q in _questions(snap["question"]) if q["id"] not in waiting]
        if not any((changes["added"], changes["updated"], changes["removed"])):
            lines.append("Noted. Nothing new to remember.")
        people = {p["person_id"]: p for p in snap["person"]}
        new = [r for i, r in after.items() if i not in before]
        reminder, _ = tastes.meal_reminder(told, new, people, snap["record"])
    if asked:
        out = system.answer(asked)
        lines.append(out["answer"])
        evidence = out["evidence"]
    if reminder and not any(reminder in line for line in lines):
        lines.append(reminder)
    return {"reply": "\n".join(lines), "evidence": evidence, "questions": new_questions, "changes": changes}


def _answer_question(system, question_id: str, text: str, ts: str) -> dict:
    question = next((q for q in system.store.all("question") if q["id"] == question_id), None)
    if not question:
        return {"reply": "That question is already closed."}
    return {"reply": tastes.apply_answer(system.store, question, text, system.store.all("record"), ts)}


def _discard_draft(system, draft_id: str) -> dict:
    if draft_id not in {d["id"] for d in system.store.all("draft")}:
        raise BadRequest("That draft no longer exists.", 404)
    system.store.delete([draft_id])
    return {"reply": "Draft discarded. Nothing was sent."}


# ------------------------------------------------------------------- routing ----
def _timestamp(system, body: dict) -> str:
    """The time of a message from the app. "latest" continues from the newest stored message,
    which keeps loaded practice data in its own time."""
    if body.get("clock") == "latest":
        latest = _now(system.store.all("person"))
        if latest:
            return (dt.datetime.fromisoformat(latest) + dt.timedelta(minutes=1)).isoformat()
    ts = str(body.get("ts") or dt.datetime.now().astimezone().isoformat(timespec="seconds"))
    try:
        if not dt.datetime.fromisoformat(ts).tzinfo:
            raise ValueError
    except ValueError:
        raise BadRequest("The time is not a valid timestamp with a zone.") from None
    return ts


def _text(body: dict) -> str:
    value = body.get("text")
    if not isinstance(value, str) or not value.strip():
        raise BadRequest("Write something first.")
    if len(value) > MAX_TEXT:
        raise BadRequest(f"That is too long: {MAX_TEXT} characters at most.", 413)
    return value.strip()


def _route(system, method: str, path: str, body: dict) -> dict:
    if method == "GET" and path == "/app/data":
        return _data(system)
    if method != "POST":
        raise BadRequest("Not found.", 404)
    if not isinstance(body, dict):
        raise BadRequest("The request is not valid.")
    if path == "/app/search":
        return _search(system, _text(body))
    with LOCK:
        if path == "/app/chat":
            return _chat(system, _text(body), _timestamp(system, body), str(body.get("reply_to") or ""))
        if path == "/app/answer":
            return _answer_question(system, str(body.get("id", "")), _text(body), _timestamp(system, body))
        if path == "/app/draft/discard":
            return _discard_draft(system, str(body.get("id", "")))
    raise BadRequest("Not found.", 404)


def handle(system, method: str, path: str, body: dict) -> tuple[int, str, bytes]:
    """(status, content type, bytes) for any /app request."""
    path = path.split("?")[0].rstrip("/")
    try:
        if method == "GET" and path in PAGES:
            name, content_type = PAGES[path]
            return 200, content_type, (ROOT / name).read_bytes()
        status, out = 200, _route(system, method, path, body)
    except BadRequest as e:
        status, out = e.status, {"error": str(e)}
    except Exception:
        traceback.print_exc()  # details stay in the server log, not in the browser
        status, out = 500, {"error": "Something went wrong on the server. Nothing was confirmed; please try again."}
    return status, "application/json", json.dumps(out, ensure_ascii=False).encode()
