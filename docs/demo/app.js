"use strict";
// Draws what Python computed. No scores, thresholds or costs are worked out here.

const $ = (id) => document.getElementById(id);
const REPLAY = document.querySelector('meta[name="app-mode"]').content === "replay";
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const USUAL = 10; // slider position of 20 reviews a day
const state = { scenario: "late", capacity: USUAL, day: 113, view: "morning" };
const answers = {}; // scenario -> what the server sent
let options, evidence, result, latestRequest = 0, step = 0;

// ---------- data ----------
async function get(name) {
  const response = await fetch(`api/${name}.json`);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || `The server answered ${response.status}.`);
  return body;
}

/** Show the chosen scenario. `look` is the part of the page to scroll to afterwards. */
async function load(look) {
  const request = ++latestRequest;
  document.body.dataset.state = "loading";
  $("problem").hidden = true;
  $("guide-next").disabled = true;
  try {
    options ??= await get("options");
    evidence ??= await get("evidence");
    const wanted = state.scenario;
    answers.late ??= await get("late"); // the guide compares with it
    answers[wanted] ??= await get(wanted);
    if (request !== latestRequest) return; // a newer choice replaced this one
    result = answers[wanted];
    if (!$("scenario").options.length) fillControls();
    render();
    if (look) bringIntoView(look);
    document.body.dataset.state = "ready";
    $("guide-start").disabled = false;
  } catch (problem) {
    if (request !== latestRequest) return;
    document.body.dataset.state = "error";
    const advice = REPLAY ? "Reload the page." : 'Choose again, or restart with "make demo" if this continues.';
    $("problem").textContent = `${problem.message} ${advice}`;
    $("problem").hidden = false;
  }
  $("guide-next").disabled = false;
}

function fillControls() {
  $("scenario").replaceChildren(...options.scenarios.map((s) => new Option(s.title, s.id)));
  for (const id of ["capacity", "capacity-again"]) $(id).max = options.capacities.length - 1;
}

// ---------- text ----------
const dollars = (value) => (value < 0 ? "−" : "") + "$" + Math.abs(value).toLocaleString("en-US", { maximumFractionDigits: 0 });
const percent = (part, whole) => (whole ? `${Math.round((100 * part) / whole)}%` : "–");
const many = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const clock = (minute) => `${String(Math.floor(minute / 60)).padStart(2, "0")}:${String(minute % 60).padStart(2, "0")}`;
const today = () => result.days[state.day - options.first_day];
const known = (counts) => (state.view === "truth" ? counts.frauds
  : counts[state.view === "later" ? "known_later" : "known_morning"][state.capacity]);
const WHEN = { morning: "Known the next morning", later: "Known 30 days later", truth: "In truth" };

function element(tag, text, className) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

function render() {
  $("scenario").value = state.scenario;
  for (const id of ["capacity", "capacity-again"]) {
    $(id).value = state.capacity;
    $(id).setAttribute("aria-valuetext", `${options.capacities[state.capacity]} reviews a day`);
  }
  $("capacity-text").textContent = options.capacities[state.capacity];
  $("day").value = state.day;
  $("day-text").textContent = state.day;
  document.querySelector(`input[name=view][value=${state.view}]`).checked = true;
  renderHeadline();
  drawQueue();
  drawWeeks();
  drawCost();
  renderFacts();
  renderEvidence();
  renderList();
}

function renderHeadline() {
  const day = today(), seen = known(day), caught = day.caught[state.capacity], missed = seen - caught;
  const parts = [`${WHEN[state.view]}: ${many(seen, "fraud")}, `, element("b", `${caught} caught`, "yes")];
  if (missed) parts.push(" and ", element("b", `${missed} missed`, "no"));
  parts.push(".");
  if (state.view === "morning" && day.frauds > seen) parts.push(" Nobody knows yet what was missed.");
  $("headline").replaceChildren(...parts);
}

function renderFacts() {
  const k = state.capacity, whole = result.whole, days = result.days.length;
  const rows = [
    ["Total cost per day", dollars(result.cost.total[k])],
    ["Places used per day", `${(whole.reviews[k] / days).toFixed(1)} of ${options.capacities[k]}`],
    ["Frauds caught, as it looks the next morning", percent(whole.caught[k], whole.known_morning[k])],
    ["Frauds caught, in truth", percent(whole.caught[k], whole.frauds)],
  ];
  $("facts").replaceChildren(...rows.map(([term, value]) => {
    const row = document.createElement("div");
    row.append(element("dt", term), element("dd", value));
    return row;
  }));
}

function renderEvidence() {
  const head = element("tr", "");
  head.append(...["", "Cost per 1,000 payments", "Fraud value stopped", "Expected ÷ actual fraud"].map((t) => element("th", t)));
  const rows = options.scenarios.map(({ id, title }) => {
    const row = element("tr", ""), r = evidence.rows[id];
    if (id === state.scenario) row.dataset.now = "";
    row.append(element("td", title),
      element("td", `${dollars(r.cost.mean)} ± ${r.cost.half_width.toFixed(0)}`),
      element("td", `${(100 * r.value_caught.mean).toFixed(0)}%`),
      element("td", r.expected_over_actual.mean.toFixed(2)));
    return row;
  });
  $("evidence-table").replaceChildren(head, ...rows);
  $("nothing").textContent = dollars(evidence.nothing.mean);
}

/** What the chosen view says about one payment. */
function status(day, i) {
  const fraud = day.pattern[i] > 0;
  if (day.reviewed[i] & (1 << state.capacity)) return fraud ? "caught" : "honest";
  if (!fraud) return state.view === "truth" ? "fine" : "unknown";
  const wait = day.report[i];
  if (state.view === "truth") return wait < 0 ? "never" : "missed";
  return wait >= 0 && wait <= (state.view === "later" ? options.later : 1) ? "missed" : "unknown";
}

function outcome(day, i, what) {
  if (what === "caught") return ["✓ Reviewed: fraud", "yes"];
  if (what === "honest") return ["Reviewed: honest", ""];
  if (what === "missed") return [`✕ Missed, reported after ${many(Math.max(day.report[i], 1), "day")}`, "no"];
  if (what === "never") return ["✕ Missed, never reported", "no"];
  return what === "fine" ? ["Not reviewed: honest", "soft"] : ["Not reviewed: unknown", "soft"];
}

function reasons(day, i) {
  const list = [];
  if (day.new_device[i]) list.push("new device");
  if (day.device_cards[i]) list.push(`device used by ${many(day.device_cards[i], "other card")}`);
  if (day.abroad[i]) list.push("abroad");
  if (day.card_last_day[i] > 2) list.push(`${day.card_last_day[i]} payments in 24 h before`);
  return list.join(", ") || "–";
}

function renderList() {
  const day = today();
  const highest = new Set(day.saving.map((s, i) => [s, i]).sort((a, b) => b[0] - a[0]).slice(0, 12).map((pair) => pair[1]));
  const rows = [];
  day.minute.forEach((minute, i) => {
    const what = status(day, i);
    if (!highest.has(i) && (what === "unknown" || what === "fine")) return;
    const row = element("tr", ""), [text, colour] = outcome(day, i, what);
    row.append(element("td", clock(minute)), element("td", options.categories[day.category[i]], "text"),
      element("td", `$${day.amount[i].toFixed(2)}`), element("td", reasons(day, i), "text"),
      element("td", `${(100 * day.chance[i]).toFixed(1)}%`), element("td", `$${day.saving[i].toFixed(2)}`),
      element("td", text, `text ${colour}`));
    if (state.view === "truth") row.append(element("td", options.patterns[day.pattern[i]], "text"));
    rows.push(row);
  });
  const head = element("tr", "");
  const names = [["Time"], ["Bought", "text"], ["Amount"], ["What stands out", "text"], ["Believed chance of fraud"],
    ["Expected saving"], [WHEN[state.view], "text"]];
  if (state.view === "truth") names.push(["Pattern", "text"]);
  head.append(...names.map(([text, kind]) => element("th", text, kind)));
  $("list-table").replaceChildren(head, ...rows);
  $("list-title").textContent = `Payments of day ${state.day}`;
}

// ---------- drawing ----------
const SVG = "http://www.w3.org/2000/svg";
function draw(parent, tag, attributes, text) {
  const node = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  parent.append(node);
  return node;
}

/** An SVG as wide as its container, so that text keeps its size on a phone. */
function canvas(id, height, description) {
  const width = Math.max(280, $(id).clientWidth);
  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", description);
  $(id).replaceChildren(svg);
  return [svg, width];
}

function mark(svg, what, x, y) {
  if (what === "unknown" || what === "fine") draw(svg, "circle", { cx: x, cy: y, r: 3, class: "mark-unknown" });
  if (what === "honest") draw(svg, "circle", { cx: x, cy: y, r: 5, class: "mark-honest" });
  if (what === "caught") {
    draw(svg, "circle", { cx: x, cy: y, r: 7, class: "mark-caught" });
    draw(svg, "path", { d: `M${x - 3.2} ${y}l2.3 2.6l4.2 -5`, class: "mark-caught-tick" });
  }
  if (what === "missed" || what === "never") draw(svg, "path", { d: `M${x - 5} ${y - 5}l10 10m0 -10l-10 10`, class: "mark-missed" });
  if (what === "never") draw(svg, "circle", { cx: x, cy: y, r: 10, class: "mark-never" });
}

function legend(id, items) {
  $(id).replaceChildren(...items.map(([what, text]) => {
    const item = element("span", "");
    if (what.startsWith("week-")) item.append(element("i", "", `key ${what}`));
    else {
      const svg = document.createElementNS(SVG, "svg");
      svg.setAttribute("viewBox", "0 0 22 22");
      mark(svg, what, 11, 11);
      item.append(svg);
    }
    item.append(text);
    return item;
  }));
}

function drawQueue() {
  const day = today(), line = day.lines[state.capacity];
  const items = [["caught", "Reviewed: fraud"], ["honest", "Reviewed: honest"],
    ["unknown", state.view === "truth" ? "Not reviewed: honest" : "Not reviewed: unknown"]];
  if (state.view !== "morning") items.push(["missed", state.view === "later" ? "Missed, reported since" : "Missed, reported later"]);
  if (state.view === "truth") items.push(["never", "Missed, never reported"]);
  legend("queue-legend", items);
  const height = 276, left = 48, right = 8, top = 12, bottom = height - 32;
  const [svg, width] = canvas("queue-plot", height, `Payments of day ${state.day}. ${$("headline").textContent}`);
  const x = (minute) => left + (minute / 1440) * (width - left - right);
  const lowest = -1, highest = 3.4; // powers of ten
  const y = (saving) => bottom - ((Math.min(highest, Math.max(lowest, Math.log10(saving || 1e-9))) - lowest) / (highest - lowest)) * (bottom - top);
  for (const value of [0.1, 1, 10, 100, 1000]) {
    draw(svg, "line", { x1: left, x2: width - right, y1: y(value), y2: y(value), class: "grid" });
    draw(svg, "text", { x: left - 6, y: y(value) + 4, "text-anchor": "end" }, value === 0.1 ? "≤ 0.1" : `$${value.toLocaleString("en-US")}`);
  }
  for (const hour of [0, 6, 12, 18, 24]) {
    draw(svg, "text", { x: x(hour * 60), y: height - 6, "text-anchor": hour === 24 ? "end" : hour ? "middle" : "start" }, `${hour}:00`);
  }
  if (line !== null) {
    draw(svg, "rect", { x: left, y: top - 6, width: width - left - right, height: y(line) - top + 6, class: "shade" });
    draw(svg, "line", { x1: left, x2: width - right, y1: y(line), y2: y(line), class: "line-belief" });
  }
  const order = ["unknown", "fine", "honest", "missed", "never", "caught"]; // what matters most is drawn last
  const marks = day.minute.map((minute, i) => [status(day, i), x(minute), y(day.saving[i])]);
  marks.sort((a, b) => order.indexOf(a[0]) - order.indexOf(b[0])).forEach((m) => mark(svg, ...m));
  const rest = day.payments - day.minute.length;
  $("queue-note").textContent = line === null
    ? "Height is what a review is expected to save. With no reviewers there is no review line."
    : `Height is what a review is expected to save. Above the purple line ($${line.toFixed(0)}) a payment is reviewed, until the day's places are gone. Drawn are all frauds, all payments above $1 and a random 5% of the rest; ${rest} are left out.`;
}

function drawWeeks() {
  const words = { morning: "Missed and already known", later: "Missed, known 30 days later", truth: "Missed" };
  legend("week-legend", [["week-expected", "Expected by the model"], ["week-caught", "Caught"], ["week-missed", words[state.view]]]);
  const height = innerWidth > 900 ? 330 : 210, left = 30, top = 10, bottom = height - 24, k = state.capacity;
  const total = known(result.whole), expected = Math.round(result.whole.expected);
  const [svg, width] = canvas("week-plot", height, `Fraud per week. Expected in total ${expected}, ${WHEN[state.view].toLowerCase()} ${total}.`);
  const most = Math.max(...result.weeks.map((w) => Math.max(w.frauds, w.expected)));
  const y = (n) => bottom - (n / most) * (bottom - top);
  const wide = (width - left) / result.weeks.length;
  for (let n = 0; n <= most; n += 20) {
    draw(svg, "line", { x1: left, x2: width, y1: y(n), y2: y(n), class: "grid" });
    draw(svg, "text", { x: left - 6, y: y(n) + 4, "text-anchor": "end" }, n);
  }
  result.weeks.forEach((week, i) => {
    const x = left + i * wide + wide * 0.18, w = wide * 0.64, caught = week.caught[k], all = known(week);
    if (all > caught) draw(svg, "rect", { x, y: y(all), width: w, height: y(caught) - y(all), class: "bar-missed" });
    draw(svg, "rect", { x, y: y(caught), width: w, height: bottom - y(caught), class: "bar-caught" });
    draw(svg, "line", { x1: x - wide * 0.12, x2: x + w + wide * 0.12, y1: y(week.expected), y2: y(week.expected), class: "tick-expected" });
    const chosen = state.day >= week.first_day && state.day < week.first_day + 7;
    const besideChosen = Math.abs(state.day - week.first_day - 3) < 12;
    if (chosen || (i % 4 === 0 && !besideChosen)) draw(svg, "text", { x: x + w / 2, y: height - 6, "text-anchor": "middle", class: chosen ? "strong" : "" }, chosen ? "this day" : week.first_day);
  });
  $("week-note").textContent = `By first day of the week. In total the model expected ${expected} frauds. ${WHEN[state.view]}: ${total}. From day 90 the fraud changes.`;
}

function drawCost() {
  const { missed, reviews, total, perfect } = result.cost, caps = options.capacities;
  const height = 200, left = 52, right = 10, top = 10, bottom = height - 24, k = state.capacity;
  const [svg, width] = canvas("cost-plot", height, `Cost per day by capacity. With ${caps[k]} reviews: ${dollars(total[k])}.`);
  const most = Math.max(...total);
  const x = (i) => left + (caps[i] / caps.at(-1)) * (width - left - right);
  const y = (value) => bottom - (value / most) * (bottom - top);
  const line = (values, start = "M") => start + values.map((v, i) => `${x(i)} ${y(v)}`).join("L");
  const back = (values) => values.map((v, i) => `L${x(i)} ${y(v)}`).reverse().join("");
  draw(svg, "path", { d: `${line(missed)}L${x(caps.length - 1)} ${bottom}L${left} ${bottom}Z`, class: "area-missed" });
  draw(svg, "path", { d: `${line(total)}${back(missed)}Z`, class: "area-reviews" });
  for (let value = 0; value <= most; value += 500) {
    draw(svg, "line", { x1: left, x2: width - right, y1: y(value), y2: y(value), class: "grid" });
    draw(svg, "text", { x: left - 6, y: y(value) + 4, "text-anchor": "end" }, dollars(value));
  }
  for (const value of [0, 10, 20, 30, 40]) {
    draw(svg, "text", { x: x(caps.indexOf(value)), y: height - 6, "text-anchor": value === 40 ? "end" : "middle" }, value);
  }
  draw(svg, "path", { d: line(perfect), class: "curve-perfect" });
  draw(svg, "path", { d: line(total), class: "curve-total" });
  draw(svg, "line", { x1: x(k), x2: x(k), y1: top, y2: bottom, class: "grid" });
  draw(svg, "circle", { cx: x(k), cy: y(total[k]), r: 6, class: "dot" });
}

// ---------- controls ----------
$("controls").addEventListener("submit", (event) => event.preventDefault());
$("scenario").addEventListener("change", (event) => { state.scenario = event.target.value; load(); });
for (const [id, setting] of [["capacity", "capacity"], ["capacity-again", "capacity"], ["day", "day"]]) {
  $(id).addEventListener("input", (event) => { state[setting] = Number(event.target.value); if (result) render(); });
}
$("views").addEventListener("change", (event) => { state.view = event.target.value; if (result) render(); });
let lastWidth = innerWidth;
addEventListener("resize", () => {
  if (result && innerWidth !== lastWidth) render();
  lastWidth = innerWidth;
});

// ---------- guided demo ----------
const STEPS = [
  { title: "One day at the review desk", look: "queue", show: { scenario: "late", view: "morning" },
    text: () => `Each mark is a payment on day ${state.day}, picked as a clear example. The model found ${today().reviews[USUAL]} worth a review, and ${today().caught[USUAL]} were fraud. The grey ones are unknown. Training counts them as honest.` },
  { title: "Thirty days later", look: "queue", show: { scenario: "late", view: "later" },
    text: () => `Customers have reported ${today().known_later[USUAL] - today().caught[USUAL]} more frauds from that day. It looked perfect, and it was not.` },
  { title: "Some labels never come", look: "queue", show: { scenario: "late", view: "truth" },
    text: () => `${today().frauds - today().known_later[USUAL]} more frauds were still unknown after 30 days, or never reported at all. Only a simulation can show these. A real team would not see them.` },
  { title: "So the model doubts real fraud", look: "weekly", show: { scenario: "late", view: "truth" },
    text: () => `It was taught that many frauds were honest. Over all weeks it expected ${Math.round(result.whole.expected)} frauds, and there were ${result.whole.frauds}.` },
  { title: "How many reviewers?", look: "money", show: { scenario: "late", view: "truth", capacity: 2 },
    text: () => `With ${options.capacities[2]} reviews a day the cost is ${dollars(result.cost.total[2])} a day. Move the slider under the chart. From about 20 the curve is flat: the model sees nothing else worth checking.` },
  { title: "The obvious fix costs more", look: "money", show: { scenario: "fill", view: "truth" },
    text: () => `Force people to use every place. They catch ${result.whole.caught[USUAL]} frauds, not ${answers.late.whole.caught[USUAL]}. But they also check many honest customers, so the cost per day goes from ${dollars(answers.late.cost.total[USUAL])} to ${dollars(result.cost.total[USUAL])}.` },
  { title: "Looks perfect, fails", look: "money", show: { scenario: "reviews", view: "truth" },
    text: () => `Now nobody reports fraud, so the model learns only from its own choices. It seems to catch ${percent(result.whole.caught[USUAL], result.whole.known_morning[USUAL])}, and really catches ${percent(result.whole.caught[USUAL], result.whole.frauds)}. Reviewing some payments at random did not rescue it.` },
  { title: "What late and missing labels cost", look: "evidence", show: { scenario: "prompt", view: "truth" },
    text: () => `If every label came the next morning, the cost per 1,000 payments would be ${dollars(evidence.rows.prompt.cost.mean)}, not ${dollars(evidence.rows.late.cost.mean)}. That is the average of 20 simulated worlds. Real fraud will give other numbers.` },
];

function bringIntoView(id) {
  const notice = REPLAY ? $("replay-notice").offsetHeight : 0;
  const y = $(id).getBoundingClientRect().top + scrollY - notice - 12;
  scrollTo({ top: Math.max(0, y), behavior: calm.matches ? "auto" : "smooth" });
}

async function showStep(number) {
  step = number;
  const now = STEPS[step];
  document.body.dataset.guide = "";
  $("guide").hidden = false;
  $("guide-count").textContent = `Step ${step + 1} of ${STEPS.length}${REPLAY ? " · Recorded replay" : ""}`;
  $("guide-title").textContent = now.title;
  $("guide-text").textContent = "";
  $("guide-next").textContent = step + 1 < STEPS.length ? "Next" : "Finish";
  Object.assign(state, { capacity: USUAL, day: 113 }, now.show);
  await load(now.look);
  if (document.body.dataset.state === "ready" && STEPS[step] === now) $("guide-text").textContent = now.text();
}

function closeGuide() {
  $("guide").hidden = true;
  delete document.body.dataset.guide;
  $("guide-start").focus();
}

$("guide-start").addEventListener("click", async () => {
  await showStep(0);
  $("guide-title").focus({ preventScroll: true });
});
$("guide-next").addEventListener("click", () => (step + 1 < STEPS.length ? showStep(step + 1) : closeGuide()));
$("guide-close").addEventListener("click", closeGuide);
addEventListener("keydown", (event) => { if (event.key === "Escape" && !$("guide").hidden) closeGuide(); });

load();
