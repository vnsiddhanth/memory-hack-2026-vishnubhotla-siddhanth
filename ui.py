"""The demo page at /app: chat, profiles, messages and pending questions.

It uses the same memory as the evaluation endpoints. Nothing here is called by the harness.
"""
from __future__ import annotations

import datetime as dt
import json
import uuid
from pathlib import Path

import tastes

PAGE = Path(__file__).resolve().parent / "app.html"
ASKING = ("what", "when", "who", "where", "which", "why", "how", "did", "do ", "does", "is ", "are ", "am ",
          "can ", "should", "show", "list", "display", "any")


def _questions(store) -> list[dict]:
    return [{"id": q["id"], "text": q["text"], "options": tastes.OPTIONS[q["qtype"]]}
            for q in sorted(store.all("question"), key=lambda q: q["created"])]


def _data(system) -> dict:
    store = system.store
    people = sorted(store.all("person"), key=lambda p: (p["person_id"] != "me", p["name"]))
    records = sorted(store.all("record"), key=lambda r: r["message_time"], reverse=True)
    now = next((p.get("now") for p in people if p["person_id"] == "me"), None)
    return {
        "now": now,
        "people": [{
            "id": p["person_id"], "name": "You" if p["person_id"] == "me" else (p["full_name"] or p["name"]),
            "slack": p["slack"], "role": p["role"],
            "records": [{k: r.get(k) for k in ("section", "text", "status", "said_by", "needs_confirmation",
                                               "time", "taste", "item", "expires", "source_message_id",
                                               "person_ids")}
                        for r in records if p["person_id"] in r["person_ids"]]} for p in people],
        "questions": _questions(store),
        "drafts": [d["text"] for d in store.all("draft")]}


def _chat(system, text: str, ts: str) -> dict:
    store = system.store
    # "is this a question?" decides between answering and remembering
    if text.rstrip().endswith("?") or text.lower().startswith(ASKING):
        out = system.answer(text)
        return {"reply": out["answer"], "evidence": out["evidence"], "questions": []}
    waiting = sorted(store.all("question"), key=lambda q: q["created"])
    if waiting and len(text.split()) <= 8 and tastes.read_answer(text):
        # a short reply such as "yes, two weeks" answers the latest question
        reply = tastes.apply_answer(store, waiting[-1], text, store.all("record"), ts)
        return {"reply": reply, "evidence": [], "questions": []}
    before_records = {r["id"] for r in store.all("record")}
    before_questions = {q["id"] for q in waiting}
    system.add_message({"id": f"app-{uuid.uuid4().hex[:8]}", "ts": ts, "type": "chat",
                        "turns": [{"role": "user", "content": text}]})
    records = store.all("record")
    new = [r for r in records if r["id"] not in before_records]
    lines = ["Saved: " + " ".join(r["text"] for r in new)] if new else ["Noted. Nothing new to remember."]
    people = {p["person_id"]: p for p in store.all("person")}
    reminder, _ = tastes.meal_reminder(text, new, people, records)
    if reminder:
        lines.append(reminder)
    return {"reply": "\n".join(lines), "evidence": [],
            "questions": [q for q in _questions(store) if q["id"] not in before_questions]}


def _answer_question(system, question_id: str, text: str, ts: str) -> dict:
    question = next((q for q in system.store.all("question") if q["id"] == question_id), None)
    if not question:
        return {"reply": "That question is already closed."}
    return {"reply": tastes.apply_answer(system.store, question, text, system.store.all("record"), ts)}


def handle(system, method: str, path: str, body: dict) -> tuple[int, str, bytes]:
    """(status, content type, bytes) for any /app request."""
    path = path.split("?")[0].rstrip("/")
    try:
        if method == "GET" and path == "/app":
            return 200, "text/html; charset=utf-8", PAGE.read_bytes()
        ts = str(body.get("ts") or dt.datetime.now().astimezone().isoformat(timespec="seconds"))
        dt.datetime.fromisoformat(ts)
        text = str(body.get("text", "")).strip()[:4000]
        if method == "GET" and path == "/app/data":
            out = _data(system)
        elif method == "POST" and path == "/app/chat" and text:
            out = _chat(system, text, ts)
        elif method == "POST" and path == "/app/answer" and text:
            out = _answer_question(system, str(body.get("id", "")), text, ts)
        else:
            return 404, "application/json", b'{"error": "not found"}'
        return 200, "application/json", json.dumps(out, ensure_ascii=False).encode()
    except Exception as e:
        return 500, "application/json", json.dumps({"error": f"{type(e).__name__}: {e}"}).encode()
