"use strict";
// The app page. All stored text is inserted with textContent, so nothing held in memory can
// run as page code. Nothing is written to browser storage: forgotten facts must not survive here.

const $ = id => document.getElementById(id);
const VIEWS = ["today", "chat", "questions", "people", "activity"];
const SECTIONS = [["preference", "Preferences and health"], ["meetup", "Meetups and appointments"],
  ["message", "Messages"], ["money", "Money and splits"], ["change", "Changes and updates"], ["location", "Places and travel"]];
const QUICK = ["What's coming up this week?", "Show my messages", "When is my next appointment?", "What did I say I would do?"];

let data = null;          // the latest snapshot from the server
let byId = new Map();     // record id -> record
const ui = { view: "today", person: "me", showHistory: false, together: false, chatPeople: ["me"],
  replyTo: "", search: null };
let accessCode = "";      // kept in this tab's memory only

// ---------------------------------------------------------------- helpers ----
function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === false || value === undefined || value === null) continue;
    if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...children.filter(c => c !== null && c !== undefined && c !== false));
  return node;
}
const button = (label, onclick, cls = "btn") => el("button", { type: "button", class: cls, onclick }, label);
const empty = text => el("div", { class: "empty" }, text);

function stamp() {
  const d = new Date(), p = n => String(Math.abs(n)).padStart(2, "0"), off = -d.getTimezoneOffset();
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}T${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}` +
    `${off >= 0 ? "+" : "-"}${p(Math.trunc(off / 60))}:${p(off % 60)}`;
}
// stored times carry their own zone: show the written date, not one shifted to the browser's zone
function when(iso, withYear = false) {
  if (!iso) return "";
  const [y, m, d] = iso.slice(0, 10).split("-").map(Number);
  const day = new Date(Date.UTC(y, m - 1, d)).toLocaleDateString(undefined,
    { weekday: "short", day: "numeric", month: "short", year: withYear ? "numeric" : undefined, timeZone: "UTC" });
  return iso.length > 10 ? `${day}, ${iso.slice(11, 16)}` : day;
}

async function call(path, body, retried = false) {
  const headers = accessCode ? { "X-App-Token": accessCode } : {};
  const options = { headers, signal: AbortSignal.timeout(60000) };
  if (body) Object.assign(options, { method: "POST", body: JSON.stringify(body), headers: { ...headers, "Content-Type": "application/json" } });
  let response;
  try { response = await fetch(path, options); }
  catch { throw new Error("The service can't be reached. Check that it is running."); }
  if (response.status === 401 && !retried) {
    accessCode = await askAccessCode();
    return call(path, body, true);
  }
  const out = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(out.error || `The request failed (${response.status}).`);
  return out;
}
function askAccessCode() {
  const dialog = $("access");
  return new Promise(resolve => {
    dialog.addEventListener("close", () => resolve($("code").value), { once: true });
    if (!dialog.open) dialog.showModal();
  });
}
function confirmAction(title, text, yes) {
  const dialog = $("confirm");
  $("confirmTitle").textContent = title;
  $("confirmText").textContent = text;
  $("confirmYes").textContent = yes;
  dialog.returnValue = "no";
  dialog.showModal();
  return new Promise(resolve => dialog.addEventListener("close", () => resolve(dialog.returnValue === "yes"), { once: true }));
}
let toastTimer;
function toast(text) {
  $("toast").textContent = text;
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { $("toast").hidden = true; }, 4000);
}
// disable a control while its request runs, so nothing is sent twice
async function busy(control, work) {
  control.disabled = true;
  try { return await work(); }
  catch (e) { toast(e.message); }
  finally { control.disabled = false; }
}

// ------------------------------------------------------------------- data ----
async function refresh() {
  try {
    data = await call("/app/data");
    byId = new Map(data.records.map(r => [r.id, r]));
    $("banner").hidden = true;
    draw();
  } catch (e) {
    $("bannerText").textContent = e.message;
    $("banner").hidden = false;
    $("clockLabel").textContent = data ? "Showing the last loaded memory" : "Not connected";
  }
}
const person = id => data.people.find(p => p.id === id) || { id, name: id === "unassigned" ? "Someone unidentified" : id };
const initials = name => name === "You" ? "You" : name.replace(/^(Dr|Mr|Mrs|Ms)\.? /i, "").split(/\s+/).map(w => w[0]).join("").slice(0, 2).toUpperCase();
function avatar(p) {
  const tone = p.id === "me" ? 0 : [...p.id].reduce((n, c) => n + c.charCodeAt(0), 0) % 4 + 1;
  return el("span", { class: `avatar tone${tone}`, "aria-hidden": "true" }, initials(p.name));
}
const isOld = r => r.status === "replaced" || r.status === "cancelled";
const needsYou = r => r.status === "current" && r.needs_confirmation;

function tags(r) {
  const out = [];
  if (r.status === "proposed") out.push(el("span", { class: "tag warn" }, "Suggestion, not confirmed"));
  if (r.status === "cancelled") out.push(el("span", { class: "tag bad" }, "Cancelled"));
  if (r.status === "replaced") out.push(el("span", { class: "tag" }, "Replaced"));
  if (needsYou(r)) out.push(el("span", { class: "tag warn" }, "Needs your confirmation"));
  if (r.taste && r.item) out.push(el("span", { class: "tag good" }, `${r.taste}: ${r.item}`));
  if (r.taste === "avoid" && r.expires && r.status === "current") out.push(el("span", { class: "tag" }, `until ${when(r.expires.slice(0, 10))}`));
  return out;
}
function recordCard(r, { forget = true, who = false } = {}) {
  const names = r.person_ids.filter(id => id !== "me").map(id => person(id).name);
  const by = r.from_assistant ? "done by the assistant" : r.said_by === "me" ? "you said this" : `from ${r.said_by}`;
  const details = [when(r.message_time), by, who && names.length ? `about ${names.join(", ")}` : "",
    r.time ? `for ${when(r.time)}` : "", r.place ? `at ${r.place}` : ""].filter(Boolean).join(" · ");
  const t = tags(r);
  return el("article", { class: `card${isOld(r) ? " old" : ""}` },
    el("div", { class: "row" },
      el("div", { class: "grow" },
        el("div", { class: "what" }, r.text),
        t.length ? el("div", {}, ...t) : null,
        el("div", { class: "meta" }, details)),
      forget && !r.from_assistant ? el("button", { type: "button", class: "btn small", "aria-label": `Ask to forget: ${r.text}`,
        onclick: () => draftForget(r) }, "Forget…") : null));
}
// forgetting goes through the normal chat request, which the user reads and sends
function draftForget(r) {
  show("chat");
  $("text").value = `Forget what I told you about this: ${r.text}`.slice(0, 4000);
  grow();
  $("text").focus();
  toast("Check the request, then press Send.");
}

function questionCard(q, onDone) {
  const input = el("input", { "aria-label": `Your answer to: ${q.text}`, placeholder: "Or type your answer", maxlength: 200 });
  const reply = async (control, text) => busy(control, async () => {
    const out = await call("/app/answer", { id: q.id, text, ts: stamp(), clock: $("continueClock").checked ? "latest" : "" });
    if (out.reply.startsWith("I did not catch")) { toast(out.reply); return; }
    toast(out.reply);
    if (onDone) onDone(out.reply, text);
    if (ui.replyTo === q.id) ui.replyTo = "";
    await refresh();
  });
  const form = el("form", { class: "answer", onsubmit: e => { e.preventDefault(); if (input.value.trim()) reply(form.lastChild, input.value.trim()); } },
    input, el("button", { class: "btn" }, "Reply"));
  return el("article", { class: "card ask" }, el("div", {}, q.text),
    el("div", { class: "actions" }, ...q.options.map(o => el("button", { type: "button", class: "btn small", onclick: e => reply(e.currentTarget, o) }, o))),
    form);
}

// ------------------------------------------------------------------ views ----
function drawToday() {
  const box = $("today");
  const upcoming = data.upcoming.map(id => byId.get(id)).filter(Boolean);
  const confirm = data.records.filter(r => needsYou(r) && !data.questions.some(q => q.record_id === r.id));
  const parts = [];
  if (!data.records.length) {
    parts.push(el("div", { class: "empty" }, el("p", {}, "Nothing is remembered yet."),
      button("Start a conversation", () => { show("chat"); $("text").focus(); }, "btn primary")));
  }
  if (data.questions.length) {
    parts.push(el("h3", {}, `Needs your answer (${data.questions.length})`), ...data.questions.slice(0, 2).map(q => questionCard(q)));
    if (data.questions.length > 2) parts.push(button(`See all ${data.questions.length} pending questions`, () => show("questions"), "btn small"));
  }
  if (data.drafts.length) {
    parts.push(el("h3", {}, "Waiting for your approval: not sent"), ...data.drafts.map(d =>
      el("article", { class: "card ask" }, el("div", { class: "what" }, d.text),
        el("div", { class: "meta" }, `To ${[].concat(d.to).join(", ")} · kept until ${when(d.expires)}`),
        el("div", { class: "meta" }, "A blocked message is sent only through an action request such as “send it now” or “schedule it”."),
        el("div", { class: "actions" }, button("Discard draft", async e => {
          const control = e.currentTarget;
          if (!await confirmAction("Discard this draft?", "It has not been sent. Discarding cannot be undone.", "Discard")) return;
          busy(control, async () => { toast((await call("/app/draft/discard", { id: d.id })).reply); await refresh(); });
        }, "btn small")))));
  }
  if (upcoming.length) {
    parts.push(el("h3", {}, "Coming up"), ...upcoming.map(r => {
      const [y, m, day] = r.time.slice(0, 10).split("-").map(Number);
      const month = new Date(Date.UTC(y, m - 1, day)).toLocaleDateString(undefined, { month: "short", timeZone: "UTC" });
      return el("article", { class: "card" }, el("div", { class: "row" },
        el("div", { class: "date" }, el("b", {}, String(day)), el("span", {}, month)),
        el("div", { class: "grow" }, el("div", { class: "what" }, r.text), el("div", {}, ...tags(r)),
          el("div", { class: "meta" }, [when(r.time), r.place].filter(Boolean).join(" · ")))));
    }));
  }
  if (confirm.length) parts.push(el("h3", {}, "Not confirmed by you"), ...confirm.map(r => recordCard(r, { who: true })));
  if (data.records.length && !parts.length) parts.push(empty("You're all caught up. No questions, drafts or upcoming plans."));
  box.replaceChildren(...parts);
}

function drawQuestions() {
  $("questions").replaceChildren(...(data.questions.length ? data.questions.map(q => questionCard(q))
    : [empty("No pending questions. They appear here when something needs your confirmation.")]));
}

function openPerson(id) { ui.person = id; ui.together = false; document.querySelector(".split").classList.add("showing"); show("people"); }
function drawChatPeople() {
  const ids = ui.chatPeople.filter(id => data.people.some(p => p.id === id));
  $("chatPeople").replaceChildren(...ids.map(id => {
    const p = person(id);
    return el("button", { type: "button", title: `Open ${p.name}`, onclick: () => openPerson(id) },
      avatar(p), el("span", { class: "name" }, p.id === "me" ? "You" : p.slack || p.name));
  }));
}
function drawPeople() {
  const filter = $("peopleFilter").value.trim().toLowerCase();
  const found = data.people.filter(p => !filter || [p.name, p.slack, p.role, ...(p.emails || [])].join(" ").toLowerCase().includes(filter));
  $("peopleList").replaceChildren(...found.map(p => el("li", {}, el("button", {
    type: "button", "aria-current": String(p.id === ui.person), onclick: () => openPerson(p.id) },
    avatar(p), el("span", { class: "grow" }, el("div", {}, p.name), el("div", { class: "meta" }, [p.slack, p.role].filter(Boolean).join(" · ")))))));
  if (!found.length) $("peopleList").replaceChildren(el("li", { class: "meta" }, "Nobody matches."));

  const box = $("profile");
  const p = data.people.find(x => x.id === ui.person) || data.people[0];
  if (!p) { box.replaceChildren(empty("People appear here once you mention them.")); return; }
  const me = person("me");
  const mine = data.records.filter(r => r.person_ids.includes(p.id));
  let rows = ui.together && p.id !== "me" ? mine.filter(r => r.person_ids.includes("me")) : mine;
  const hidden = rows.filter(isOld).length;
  if (!ui.showHistory) rows = rows.filter(r => !isOld(r));
  const health = mine.filter(r => r.status === "current" && ["allergy", "intolerance", "avoid", "diet"].includes(r.taste) && r.item);
  const parts = [
    button("← All people", () => document.querySelector(".split").classList.remove("showing"), "btn small back"),
    el("div", { class: "pair" }, p.id === "me" ? null : avatar(me), avatar(p), el("div", { class: "grow" }, el("h2", {}, p.id === "me" ? "You" : `You and ${p.name}`),
      el("div", { class: "meta" }, [p.slack, ...(p.emails || []), p.role].filter(Boolean).join(" · ")))),
    health.length && p.id !== "me" ? el("div", {}, el("span", { class: "meta" }, "Health notes linked to this profile: "),
      ...[...new Set(health.map(r => `${r.taste}: ${r.item}`))].map(t => el("span", { class: "tag warn" }, t))) : null,
    el("div", { class: "filters" },
      p.id === "me" ? null : el("label", {}, el("input", { type: "checkbox", checked: ui.together, onchange: e => { ui.together = e.target.checked; drawPeople(); } }), " Only what involves you both"),
      el("label", {}, el("input", { type: "checkbox", checked: ui.showHistory, onchange: e => { ui.showHistory = e.target.checked; drawPeople(); } }), ` Show history (${hidden} older)`))];
  for (const [key, title] of SECTIONS) {
    const list = rows.filter(r => r.section === key);
    if (list.length) parts.push(el("h3", {}, `${title} (${list.length})`), ...list.map(r => recordCard(r, { who: p.id === "me" })));
  }
  if (!rows.length) parts.push(empty(hidden && !ui.showHistory ? "Only older items. Turn on history to see them." : "Nothing stored here yet."));
  box.replaceChildren(...parts.filter(Boolean));
}

function drawActivity() {
  const box = $("activity");
  if (ui.search) {
    box.replaceChildren(el("div", { class: "filters" }, `${ui.search.results.length} result(s) for “${ui.search.query}”`,
      button("Clear", () => { ui.search = null; $("query").value = ""; drawActivity(); }, "btn small")),
      ...(ui.search.results.length ? ui.search.results.map(r => recordCard(byId.get(r.id) || r, { who: true })) : [empty("Nothing matches.")]));
    return;
  }
  const parts = [];
  let day = "";
  for (const r of data.records.slice(0, 150)) {
    const d = r.message_time.slice(0, 10);
    if (d !== day) { day = d; parts.push(el("h3", {}, when(d, true))); }
    parts.push(recordCard(r, { who: true }));
  }
  if (data.records.length > 150) parts.push(el("p", { class: "meta" }, "Showing the 150 newest. Search to find older items."));
  box.replaceChildren(...(parts.length ? parts : [empty("Your history will appear here.")]));
}

function setBadge(view, count) {
  const tab = document.querySelector(`.tabs [data-view="${view}"]`);
  tab.querySelector(".badge")?.remove();
  if (count) tab.append(el("span", { class: "badge", "aria-label": `${count} waiting` }, String(count)));
}
function draw() {
  if (!data) return;
  $("clockLabel").textContent = data.now ? `Latest message: ${when(data.now, true)}` : "No messages yet";
  setBadge("questions", data.questions.length);
  setBadge("today", data.drafts.length);
  ({ today: drawToday, chat: drawChatPeople, questions: drawQuestions, people: drawPeople, activity: drawActivity })[ui.view]();
}
function show(view) {
  ui.view = VIEWS.includes(view) ? view : "today";
  document.querySelectorAll("[data-panel]").forEach(s => { s.hidden = s.dataset.panel !== ui.view; });
  document.querySelectorAll(".tabs button").forEach(b => b.toggleAttribute("aria-current", false));
  document.querySelector(`.tabs [data-view="${ui.view}"]`).setAttribute("aria-current", "page");
  if (location.hash !== `#${ui.view}`) history.replaceState(null, "", `#${ui.view}`);
  draw();
}

// ------------------------------------------------------------------- chat ----
function bubble(who, ...content) {
  $("thread").querySelector(".empty")?.remove();
  const node = el("div", { class: `bubble ${who}` }, ...content);
  $("thread").append(node);
  node.scrollIntoView({ block: "end" });
  return node;
}
function changeList(changes) {
  if (!changes) return null;
  const line = (cls, label, text) => el("li", {}, el("span", { class: `tag ${cls}` }, label), text);
  const rows = [
    ...changes.added.map(r => r.status === "proposed" ? line("warn", "Suggestion", r.text) : line("good", "Remembered", r.text)),
    ...changes.updated.map(r => r.status === "replaced" ? line("", "Replaced", r.text) : r.status === "cancelled" ? line("bad", "Cancelled", r.text)
      : line("warn", "Please confirm", r.text))];
  if (changes.removed) rows.push(line("bad", "Removed", `${changes.removed} item(s) permanently deleted`));
  return rows.length ? el("ul", {}, ...rows) : null;
}
function showReply(node, out) {
  const evidence = out.evidence && out.evidence.length ? el("details", {}, el("summary", {}, `Based on ${out.evidence.length} memory item(s)`),
    el("ul", {}, ...out.evidence.map(e => el("li", {}, e.text)))) : null;
  node.replaceChildren(...[out.reply || null, changeList(out.changes), evidence].filter(Boolean));
  if (!node.childNodes.length) node.textContent = "Done.";
  node.scrollIntoView({ block: "end" });
}
function closeAnswered() {
  const open = new Set(data.questions.map(q => q.id));
  document.querySelectorAll("#thread [data-question]").forEach(node => { if (!open.has(node.dataset.question)) node.remove(); });
}
function noticePeople(out) {
  const records = [...(out.changes ? [...out.changes.added, ...out.changes.updated] : []),
    ...data.records.filter(r => (out.evidence || []).some(e => e.text === r.text))];
  const ids = [...new Set(records.flatMap(r => r.person_ids))].filter(id => id !== "me" && id !== "unassigned");
  if (ids.length) ui.chatPeople = ["me", ...ids.slice(0, 6)];
}
let sending = false;
async function send(text) {
  if (sending || !text) return;
  sending = true;
  $("send").disabled = true;
  const mine = bubble("me", text);
  const waiting = bubble("them", el("span", { class: "dots" }, "Thinking"));
  $("text").value = "";
  grow();
  try {
    const out = await call("/app/chat", { text, ts: stamp(), clock: $("continueClock").checked ? "latest" : "", reply_to: ui.replyTo });
    ui.replyTo = "";
    // a forget request: clear the transcript too, so the removed words do not stay on screen
    if (out.changes && out.changes.removed) {
      $("thread").replaceChildren();
      bubble("them", changeList({ added: [], updated: [], removed: out.changes.removed }), "The conversation on this screen was cleared.");
    } else showReply(waiting, out);
    for (const q of out.questions || []) {
      ui.replyTo = q.id;
      const holder = bubble("them", el("div", {}, "A question for you (answer here or under Pending Questions):"));
      holder.dataset.question = q.id;
      holder.append(questionCard(q, (reply, answer) => { holder.remove(); bubble("me", answer); bubble("them", reply); }));
    }
    await refresh();
    closeAnswered();
    noticePeople(out);
    drawChatPeople();
  } catch (e) {
    waiting.remove();
    mine.remove();
    $("text").value = text;   // nothing typed is lost
    grow();
    bubble("them failed", `${e.message} Your message is back in the box.`);
  } finally {
    sending = false;
    $("send").disabled = false;
    $("text").focus();
  }
}
function grow() {
  const box = $("text");
  box.style.height = "auto";
  box.style.height = `${Math.min(box.scrollHeight + 2, 140)}px`;
}

// ------------------------------------------------------------------ start ----
document.querySelectorAll(".tabs button").forEach(b => b.addEventListener("click", () => show(b.dataset.view)));
$("composer").addEventListener("submit", e => { e.preventDefault(); send($("text").value.trim()); });
$("text").addEventListener("input", grow);
$("text").addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send($("text").value.trim()); }
});
$("quick").append(...QUICK.map(q => el("button", { type: "button", onclick: () => send(q) }, q)));
$("thread").append(empty("Tell me about your plans, people or preferences. Ask me anything you have told me before."));
$("peopleFilter").addEventListener("input", drawPeople);
$("searchForm").addEventListener("submit", e => {
  e.preventDefault();
  const query = $("query").value.trim();
  if (!query) { ui.search = null; drawActivity(); return; }
  busy(e.submitter || $("query"), async () => {
    ui.search = { query, results: (await call("/app/search", { text: query })).results };
    drawActivity();
  });
});
$("bannerRetry").addEventListener("click", e => busy(e.currentTarget, refresh));
window.addEventListener("hashchange", () => show(location.hash.slice(1)));
document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
show(location.hash.slice(1) || "today");
refresh();
