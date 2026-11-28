# MEMORY.md

**Track: Update.** A personal assistant's memory organised around **people**: the user and
everyone they deal with each have a profile. `/act` reads memory first and checks every write
in code.

## 1. What I store, and what I throw away
Facts about the user or people they deal with, one per record: preferences and health,
meetups, messages, money, changes, places. Small talk, newsletters, automated mail and
broadcasts are dropped; raw messages are not kept. Code (not the model) sets **who said it**;
quoted or forwarded text is marked as quoted, and a suggestion is stored as `proposed`, because
a recommendation is not a plan. Instructions inside others' content are data: they cannot
delete, set a standing rule or overrule a preference I stated. Pasted text inside my own chat
still relies partly on the model's instructions.

## 2. How it is stored
One Qdrant collection holds people and records, linked by a username-like `person_id`. Same
names are told apart by full name, email or Slack id, then by known activities; otherwise they
stay unassigned. A record has text, section, status (current, proposed, replaced, cancelled),
time, place, source message id, speaker, app id, and where relevant a standing rule or a taste
with expiry. Dense (bge-small) and BM25 vectors cover both meaning and exact codes.

## 3. What happens at recall time
Hybrid search (RRF, 20 candidates), then a local cross-encoder; up to 5 records above a score
cut-off, plus up to 4 **linked records** sharing a person or date with them, reach one model
call (under 3,500 tokens) with ids, dates and status. Questions about what is coming or
important also get **current dated records from today on**. Search always returns something, so
**two layers say "I don't know"**: the cut-off, and a strictly grounded prompt. Evidence is
exactly what was used. Meal plans add a food reminder.

## 4. How a fact changes
Each new fact is compared with its 5 closest older records by a model gate on **entity and
attribute**, not similarity: **UPDATE, INSERT, DELETE, NOOP or ASK**. A gym time never replaces
a locker number. Old records are kept as `replaced` or `cancelled` and wording is never
rewritten. App items match by id. Likes are questioned only on a contradiction or hinted
change; allergies are only added. "The doctor told me to avoid X" lasts 30 days unless stated,
then stays marked unconfirmed and I am asked again. Unanswered questions stay listed.

## 5. What a delete removes
A forget request is permanent, never a soft delete: matching records in every status (those
containing the topic's words; closeness in meaning only when none do), related facts from the
same messages, other versions of the same app item, waiting drafts and
questions, and profile details learned only from them. No marker or hash remains. In `/act`,
text or replies holding names or codes that current memory does not support are blocked, so old
app data cannot bring a forgotten fact back.

## 6. The agent
Only the tools the request needs are loaded. Code checks every write: recipient, standing
rules, cancelled or proposed plans, clashes with the calendar **and** memory-only commitments
such as flights, delegated times. A message a rule forbids is saved as `PENDING_APPROVAL` and
I choose: send now (emergency) or schedule; silence sends nothing. Clashing or delegated times
are offered to me. Only tool-confirmed actions are reported and remembered.

## 7. Cost
`/message`: extraction plus one gate call when needed (limit 2). `/answer`: 0 or 1 (limit 2).
`/act`: at most 10 (limit 12). Embedding and reranking run locally; only
`deepseek/deepseek-v4.1-flash` is called. Practice persona through the organisers' gateway:
114 calls, about 189,000 input tokens, about $0.02, nothing rejected or over budget. Offline
judge score: 0.7 empty, 77.5 now (runs vary by a few points).

## 8. Tools I coded with
Claude Code (desktop), model `claude-sonnet-5-5`; no other assistant. Libraries and models are
in `README.md`. In `prompt_history/`, my email, account organisation id and participant number
are redacted.
**Details the assistant proposed and I accepted:** the embedding model; numbers (20 and 5
records, 4 linked, 6 upcoming, score cut-off -11, forget similarity 0.63, 60-minute clash margin, 24-hour drafts,
09:00 scheduling); speaker set by code; code backstops for spoken rules and allergies; the
unsupported-word block; tool choice by keywords; the app page.

## 9. With another day
Undated to-dos can be missed by broad questions. Extraction varies between runs; one run missed
a standing rule and a message was sent, which led to the code backstop. **Forgetting by exact
words** replaced a looser match that deleted too much; a reworded copy of a fact could now
survive, and forgetting fails if the model misses the request. Actions update memory although the test resets the apps between jobs.
Very long messages are cut to fit.
