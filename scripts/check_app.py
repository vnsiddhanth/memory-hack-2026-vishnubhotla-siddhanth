"""Checks the app's server side: protections, validation and chat routing, over real HTTP.

  docker compose -f docker-compose.yml -f compose.extra.yml exec memory python scripts/check_app.py

It starts its own copy of the server on a spare port with a stand-in for the model (no key,
no spend). WARNING: it wipes the stored memory.
"""
import json
import os
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so `import server` works

import memory  # noqa: E402
import server  # noqa: E402

EXTRACTS: list[dict] = []
ASKED: list[str] = []
FAILED: list[str] = []


def fake_llm(messages, **kwargs) -> str:
    system = messages[0]["content"]
    if system.startswith("You file one message"):
        return json.dumps(EXTRACTS.pop(0) if EXTRACTS else {})
    if system.startswith("You maintain"):
        return json.dumps({"decisions": []})
    ASKED.append(messages[1]["content"])
    return "Stand-in answer."


memory.llm = fake_llm


def check(name: str, ok: bool) -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not ok:
        FAILED.append(name)


def main() -> int:
    for name in ("APP_TOKEN", "APP_ALLOWED_HOSTS"):
        os.environ.pop(name, None)
    server.SYSTEM.reset()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def http(path, body=None, headers=None, raw=None):
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        send = {"Content-Type": "application/json", **(headers or {})}
        request = urllib.request.Request(base + path, data=data, headers=send,
                                         method="POST" if data is not None else "GET")
        try:
            with urllib.request.urlopen(request, timeout=30) as r:
                text, status, got = r.read().decode(), r.status, dict(r.headers)
        except urllib.error.HTTPError as e:
            text, status, got = e.read().decode(), e.code, dict(e.headers)
        return status, (json.loads(text) if text.startswith("{") else text), got

    def chat(text, extract=None, **more):
        if extract is not None:
            EXTRACTS.append(extract)
        return http("/app/chat", {"text": text, "ts": "2026-03-10T10:00:00+05:30", **more})

    def stored() -> list[dict]:
        return server.SYSTEM.store.all("record")

    # pages and protections
    for path in ("/app", "/app/app.css", "/app/app.js"):
        status, _, headers = http(path)
        check(f"{path} is served with a content security policy",
              status == 200 and "default-src 'self'" in headers.get("Content-Security-Policy", ""))
    _, _, headers = http("/app/data")
    check("personal data is never cached", headers.get("Cache-Control") == "no-store")
    check("a foreign host name is refused", http("/app/data", headers={"Host": "attacker.example"})[0] == 403)
    check("a cross-site post is refused",
          http("/app/chat", {"text": "hi"}, headers={"Origin": "https://attacker.example"})[0] == 403)
    check("a form-style post is refused",
          http("/app/chat", raw=b'{"text":"hi"}', headers={"Content-Type": "text/plain"})[0] == 415)
    check("an oversized request is refused", http("/app/chat", {"text": "x" * 70000})[0] == 413)
    os.environ["APP_TOKEN"] = "test-code"
    check("with an access code set, data needs it", http("/app/data")[0] == 401
          and http("/app/data", headers={"X-App-Token": "wrong"})[0] == 401
          and http("/app/data", headers={"X-App-Token": "test-code"})[0] == 200)
    check("the evaluation endpoints need no code",
          http("/health")[0] == 200 and http("/answer", {"question": "anything"})[0] == 200)
    del os.environ["APP_TOKEN"]

    # validation
    check("an empty message is refused", chat("   ")[0] == 400)
    check("a too long message is refused", chat("y" * 5000)[0] == 413)
    check("a bad time is refused", chat("hello", ts="yesterday")[0] == 400)
    check("broken JSON is refused", http("/app/chat", raw=b"{oops")[0] == 400)
    check("an unknown path is not found", http("/app/nothing", {"text": "x"})[0] == 404)

    # chat routing
    ravi = [{"ref": "r", "name": "Ravi", "slack": "@ravi"}]
    chat("Hi Ravi here", {"people": ravi})
    status, out, _ = chat("Don't message Ravi after 9 pm.", {"people": ravi})
    check("'Don't ...' is remembered, not treated as a question",
          any(r.get("rule") for r in stored()) and out["changes"]["added"])
    ASKED.clear()
    status, out, _ = chat("My locker number is 88. What is my locker number?",
                          {"records": [{"people": ["me"], "section": "preference",
                                        "text": "The user's locker number is 88."}]})
    check("a statement followed by a question is both remembered and answered",
          any("locker number is 88" in r["text"] for r in stored()) and "Stand-in answer" in out["reply"]
          and out["evidence"])
    status, out, _ = chat("My doctor asked me to avoid dairy.", {})
    question = out["questions"][0]
    chat("Still need to buy a gift", {})
    check("an unrelated reply does not answer a pending question", len(server.SYSTEM.store.all("question")) == 1)
    chat("two weeks", reply_to=question["id"])
    check("a typed reply to the shown question answers it", not server.SYSTEM.store.all("question"))
    status, out, _ = chat("Carry on from the data", {}, clock="latest", ts="2030-01-01T00:00:00+00:00")
    check("'continue from latest' keeps the memory's own time",
          http("/app/data")[1]["now"].startswith("2026-03-10T10:0"))

    # reading, searching, forgetting, drafts
    status, data, _ = http("/app/data")
    check("the page gets people, records and questions in one reply",
          status == 200 and {"people", "records", "upcoming", "questions", "drafts"} <= set(data))
    status, out, _ = http("/app/search", {"text": "locker number"})
    check("search finds a stored fact", status == 200 and any("locker" in r["text"] for r in out["results"]))
    status, out, _ = chat("Forget my locker number.",
                          {"forgets": [{"quote": "forget my locker number", "keywords": ["locker number"]}]})
    check("a forget request reports what it removed", out["changes"]["removed"] >= 1)
    check("forgotten text is in no later reply",
          "locker" not in json.dumps(http("/app/data")[1]).lower()
          and "locker" not in json.dumps(http("/app/search", {"text": "locker number"})[1]).lower())
    server.SYSTEM.store.put([("00000000-0000-0000-0000-000000000001", "Running late",
                              {"kind": "draft", "status": "PENDING_APPROVAL", "tool": "slack_send_message",
                               "args": {"to": "@ravi", "text": "Running late"}, "text": "Running late",
                               "created": "2026-03-10T22:00:00+05:30", "expires": "2026-03-11T22:00:00+05:30"})])
    check("a draft is listed", [d["text"] for d in http("/app/data")[1]["drafts"]] == ["Running late"])
    status, _, _ = http("/app/draft/discard", {"id": "00000000-0000-0000-0000-000000000001"})
    check("a draft can be discarded, once", status == 200 and not server.SYSTEM.store.all("draft")
          and http("/app/draft/discard", {"id": "00000000-0000-0000-0000-000000000001"})[0] == 404)

    # errors do not leak internals
    original, server.SYSTEM.answer = server.SYSTEM.answer, lambda q: (_ for _ in ()).throw(RuntimeError("secret-path"))
    status, out, _ = chat("What now?")
    server.SYSTEM.answer = original
    check("a server error is explained without internal details",
          status == 500 and "secret-path" not in json.dumps(out))

    httpd.shutdown()
    server.SYSTEM.reset()
    print(f"\n{'ALL PASSED' if not FAILED else str(len(FAILED)) + ' FAILED'}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
