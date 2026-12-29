"use strict";
const $ = id => document.getElementById(id);
const NAMES = {dqn:"DQN scheduler", optimal:"Optimal rate (Azar et al.)", uniform:"Uniform revisit",
  proportional:"Proportional to change rate", predictor_only:"Predictor only (no DQN)",
  dqn_no_predictor:"DQN without predictor"};
const COLORS = Object.fromEntries(Object.keys(NAMES).map(k => [k, `var(--c-${k})`]));
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();  // for canvas
const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const pct = (v, d = 1) => (100 * v).toFixed(d) + "%";

async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} :
    {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)});
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `The server answered ${res.status}. Check the terminal running run.py.`);
  return data;
}
function fail(err) {
  const box = $("error");
  box.textContent = err.message === "Failed to fetch"
    ? "Cannot reach CrawlSense. Is run.py still running?" : err.message;
  box.hidden = false;
}
const clearError = () => $("error").hidden = true;

/* ---------- theme ---------- */
function themeLabel() { $("theme").textContent = document.documentElement.dataset.theme === "dark" ? "Light theme" : "Dark theme"; }
$("theme").onclick = () => {
  const t = document.documentElement.dataset.theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  try { localStorage.theme = t; } catch (e) { /* private window: the choice lasts until reload */ }
  themeLabel();
  if (sim && !$("live").hidden) draw();
};
themeLabel();

/* ---------- navigation ---------- */
let resultsLoaded = false;
function show() {
  const want = location.hash.slice(1);
  const id = [...document.querySelectorAll("main > section")].some(s => s.id === want) ? want : "overview";
  document.querySelectorAll("main > section").forEach(s => s.hidden = s.id !== id);
  document.querySelectorAll("nav a").forEach(a =>
    a.hash === "#" + id ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
  clearError();
  scrollTo(0, 0);
  if (id === "results" && !resultsLoaded) loadResults().catch(fail);
  if (id === "pages") loadPages().catch(fail);
  if (id === "results" && R) chart();
  if (id === "live") sim ? draw() : loadSim();
  dispatchEvent(new CustomEvent("section", {detail:id}));
}

/* ---------- live crawl ---------- */
let sim = null, query = "", seed = 11, timer = null, picked = null, ticket = 0;
const LABEL = 118, ROW = 17;

async function loadSim() {
  const mine = ++ticket;
  stop();
  const q = `budget=${$("budget").value}&rival=${$("rival").value}&seed=${seed}`;
  $("tapes").style.opacity = .45;
  try {
    const data = await api("/api/simulate?" + q);
    if (mine !== ticket) return;
    sim = data; query = q; clearError();
    $("tapes").innerHTML = ["dqn","rival"].map(side => `
      <div class="tape"><h3>${esc(sim[side].name)}</h3><div class="scroll">
      <canvas id="c-${side}" ${side === "dqn" ? 'tabindex="0"' : ""} role="img"
        aria-label="One row per page, one column per hour, for ${esc(sim[side].name)}"></canvas></div></div>`).join("");
    const c = $("c-dqn");
    c.onclick = e => {
      const r = c.getBoundingClientRect();
      const hour = Math.floor((e.clientX - r.left - LABEL) / cellWidth(c));
      const row = Math.floor((e.clientY - r.top) / ROW);
      if (hour >= 0 && hour <= +$("hour").value && row >= 0 && row < sim.pages.length) pick(row, hour);
    };
    c.onkeydown = e => {
      const step = {ArrowLeft:[0,-1], ArrowRight:[0,1], ArrowUp:[-1,0], ArrowDown:[1,0]}[e.key];
      if (!step) return;
      e.preventDefault();
      const at = picked || {row:0, hour:+$("hour").value};
      pick(Math.min(sim.pages.length - 1, Math.max(0, at.row + step[0])),
           Math.min(+$("hour").value, Math.max(0, at.hour + step[1])));
    };
    picked = null;
    draw();
    const last = +$("hour").value;                   // open with an example explained
    const row = sim.dqn.cells.findIndex(cells => cells[last][2] > 0);
    pick(Math.max(row, 0), last);
  } catch (err) { fail(err); }
  if (mine === ticket) $("tapes").style.opacity = 1;
}

const cellWidth = c => (c.clientWidth - LABEL) / sim.hours;

function draw() {
  const INK = css("--ink"), SOFT = css("--soft"), TRACK = css("--track"), STALE = css("--stale"),
    FOUND = css("--found"), IDLE = css("--idle");
  const now = +$("hour").value;
  $("hourOut").textContent = `Day ${Math.floor(now / 24) + 1}, hour ${now % 24}`;
  for (const side of ["dqn","rival"]) {
    const c = $("c-" + side);
    if (!c || !c.parentElement.clientWidth) continue;
    const w = Math.max(c.parentElement.clientWidth, 620), h = sim.pages.length * ROW + 18;
    const dpr = window.devicePixelRatio || 1;
    c.width = w * dpr; c.height = h * dpr; c.style.width = w + "px"; c.style.height = h + "px";
    const g = c.getContext("2d");
    g.scale(dpr, dpr);
    const cw = (w - LABEL) / sim.hours;
    g.font = "12px Plex, sans-serif"; g.textBaseline = "middle";
    sim.pages.forEach((p, row) => {
      const y = row * ROW;
      g.fillStyle = INK; g.fillText(`Page ${p.id}`, 0, y + ROW / 2);
      g.fillStyle = SOFT; g.fillText(p.kind, 62, y + ROW / 2);
      g.fillStyle = TRACK; g.fillRect(LABEL, y + 1, w - LABEL, ROW - 3);
      sim[side].cells[row].slice(0, now + 1).forEach(([changed, stale, crawl], t) => {
        const x = LABEL + t * cw;
        if (stale) { g.fillStyle = STALE; g.fillRect(x, y + 1, cw + .5, ROW - 3); }
        if (changed) { g.fillStyle = INK; g.fillRect(x, y + 1, 1.3, ROW - 3); }
        if (crawl) {
          const r = Math.max(2, Math.min(3.4, cw * .8));
          g.beginPath(); g.arc(x + cw / 2, y + ROW / 2 - .5, r, 0, 7);
          if (crawl === 2) { g.fillStyle = FOUND; g.fill(); }
          else { g.strokeStyle = IDLE; g.lineWidth = 1.2; g.stroke(); }
        }
      });
    });
    g.fillStyle = SOFT;
    for (let d = 0; d < 7; d++) g.fillText(`Day ${d + 1}`, LABEL + d * 24 * cw + 2, h - 8);
    if (picked && side === "dqn") {
      g.strokeStyle = INK; g.lineWidth = 2;
      g.strokeRect(LABEL + picked.hour * cw - 1.5, picked.row * ROW, cw + 3, ROW - 1);
    }
  }
  score(now);
}

function score(now) {
  const a = sim.dqn.series[now], b = sim.rival.series[now];
  const rows = [["Up to date, weighted by importance", 0, v => pct(v), true],
    ["Average delay before a change is picked up", 3, v => v.toFixed(1) + " h", false],
    ["Wasted crawls", 2, v => pct(v), false],
    ["Data downloaded", 4, v => v.toFixed(0) + " MB", false]];
  $("score").innerHTML = `<thead><tr><th>Since day 1, all 400 pages</th><th>DQN</th>
    <th>${esc(sim.rival.name)}</th></tr></thead><tbody>` + rows.map(([label, i, f, higher]) => {
    const same = f(a[i]) === f(b[i]), win = higher ? a[i] > b[i] : a[i] < b[i];
    return `<tr><td>${label}</td><td class="${same ? "" : win ? "better" : "worse"}">${f(a[i])}</td><td>${f(b[i])}</td></tr>`;
  }).join("") + "</tbody>";
}

const barList = (items, signed, fmt) => {
  const max = Math.max(...items.map(i => Math.abs(i.value)), 1e-9);
  return items.map(i => {
    const w = Math.abs(i.value) / max * (signed ? 50 : 100);
    const left = signed ? (i.value < 0 ? 50 - w : 50) : 0;
    return `<div class="bar"><span>${esc(i.name)}</span>
      <span class="track ${signed ? "signed" : ""}"><b class="${i.value < 0 ? "neg" : ""}" style="left:${left}%;width:${w}%"></b></span>
      <span>${fmt(i.value)}</span></div>`;
  }).join("");
};
const signed = v => (v > 0 ? "+" : "") + v.toFixed(2);
const explanationBars = d => `
  <p class="note">Blue pushed towards crawling, red towards waiting.</p>
  <div class="bars">${barList(d.decision_bars, true, signed)}</div>
  <h3>Why the predictor said ${pct(d.p_change, 0)}</h3>
  <div class="bars">${barList(d.predictor_bars, true, signed)}</div>`;

let asked = 0;
async function pick(row, hour) {
  picked = {row, hour}; draw();
  const mine = ++asked;
  try {
    const d = await api(`/api/explain?${query}&row=${row}&hour=${hour}`);
    if (mine !== asked) return;
    const p = sim.pages[row], found = sim.dqn.cells[row][hour][2];
    $("why").innerHTML = `<h2>Page ${p.id}, day ${Math.floor(hour / 24) + 1}, hour ${hour % 24}</h2>
      <p><span class="tag ${d.crawl ? "go" : ""}">${d.crawl ? "Crawled" : "Skipped"}</span>
      ${found === 2 ? " and found a change" : found === 1 ? " and found nothing new" : ""}</p>
      <p class="reason">${esc(d.reason)}</p>
      <p class="note">Crawl score ${signed(d.advantage)} (value of crawling minus value of waiting).</p>
      ${explanationBars(d)}`;
  } catch (err) { fail(err); }
}

function stop() { clearInterval(timer); timer = null; $("play").textContent = "Play"; }
$("play").onclick = () => {
  if (timer) return stop();
  if (!sim) return;
  const h = $("hour");
  if (+h.value >= +h.max) { h.value = 0; picked = null; }
  $("play").textContent = "Pause";
  timer = setInterval(() => { h.value = +h.value + 1; draw(); if (+h.value >= +h.max) stop(); }, 90);
};
$("hour").oninput = () => { stop(); if (picked && picked.hour > +$("hour").value) picked = null; if (sim) draw(); };
$("budget").oninput = () => $("budgetOut").textContent = $("budget").value;
$("budget").onchange = loadSim;
$("rival").onchange = loadSim;
$("shuffle").onclick = () => { seed = (seed + 37) % 100000; loadSim(); };

/* ---------- results ---------- */
let R = null, metric = "weighted_freshness";

async function getResults() { return R ??= await api("/api/results"); }

async function loadResults() {
  await getResults();
  resultsLoaded = true;
  const keys = Object.keys(NAMES);
  const saved = k => R.savings.weighted_freshness.find(s => s.policy === k).mean_saved;
  const word = v => v >= 0 ? `${pct(v, 0)} fewer crawls than` : `${pct(-v, 0)} more crawls than`;
  $("headline").textContent = `For the same importance-weighted freshness, the DQN used ${word(saved("uniform"))} uniform revisiting and ${word(saved("optimal"))} the optimal-rate method.`;
  const s = R.setup;
  $("setup").textContent = `Measured on ${s.seeds.length} sets of ${s.pages} simulated pages the models never trained on, ${s.hours} hours each.`;

  $("chartLegend").innerHTML = keys.map(k => `<li><i style="background:${COLORS[k]}"></i>${NAMES[k]}</li>`).join("");
  chart();

  const cell = v => v === null ? "<td>out of range</td>" : `<td class="${v > .005 ? "better" : v < -.005 ? "worse" : ""}">${pct(v)}</td>`;
  $("savings").innerHTML = "<thead><tr><th>Compared with</th><th>Weighted by importance</th><th>Every page equal</th></tr></thead><tbody>" +
    keys.slice(1).map(k => `<tr><td>${NAMES[k]}</td>${cell(saved(k))}${cell(R.savings.freshness.find(x => x.policy === k).mean_saved)}</tr>`).join("") + "</tbody>";

  $("atBudget").innerHTML = s.budgets.map(b => `<option ${b === 32 ? "selected" : ""}>${b}</option>`).join("");
  $("atBudget").onchange = detail; detail();

  const p = R.predictor;
  $("predictor").innerHTML = "<thead><tr><th>Measure</th><th>Our model</th><th>Change rate only</th></tr></thead><tbody>" +
    [["Accuracy","accuracy"],["Precision","precision"],["Recall","recall"],["F1","f1"],["Area under ROC curve","roc_auc"]]
    .map(([n, k]) => `<tr><td>${n}</td><td>${pct(p[k])}</td><td>${pct(p.rate_only[k])}</td></tr>`).join("") +
    `<tr><td>Accuracy of always guessing the common answer</td><td>${pct(p.majority_accuracy)}</td><td></td></tr></tbody>`;

  const e = R.explanations;
  $("dqnImportance").innerHTML = barList(e.importance, false, v => v.toFixed(2));
  $("predImportance").innerHTML = barList(e.predictor_importance.slice(0, 8), false, v => v.toFixed(2));
  $("sanity").innerHTML = `<thead><tr><th>Replace with typical values</th><th>Score moves by</th><th>Decisions that flip</th></tr></thead><tbody>
    <tr><td>Two highest-ranked inputs</td><td>${e.remove_top2.score_shift.toFixed(2)}</td><td>${pct(e.remove_top2.decisions_flipped, 0)}</td></tr>
    <tr><td>Two lowest-ranked inputs</td><td>${e.remove_bottom2.score_shift.toFixed(2)}</td><td>${pct(e.remove_bottom2.decisions_flipped, 0)}</td></tr></tbody>`;
}

function detail() {
  const b = +$("atBudget").value;
  $("detail").innerHTML = "<thead><tr><th>Scheduler</th><th>Up to date, weighted</th><th>Up to date, equal</th><th>Delay (h)</th><th>Wasted crawls</th><th>Crawls</th><th>MB</th></tr></thead><tbody>" +
    Object.keys(NAMES).map(k => {
      const r = R.table[k].find(x => x.budget === b);
      return `<tr><td>${NAMES[k]}</td><td>${pct(r.weighted_freshness)}</td><td>${pct(r.freshness)}</td><td>${r.staleness_delay.toFixed(1)}</td><td>${pct(r.wasted_share)}</td><td>${Math.round(r.crawls).toLocaleString()}</td><td>${Math.round(r.megabytes).toLocaleString()}</td></tr>`;
    }).join("") + "</tbody>";
}

function chart() {
  const box = $("chart"), W = Math.max(box.clientWidth - 16, 320), H = 340, L = 46, Rm = 14, T = 12, B = 40;
  const budgets = R.setup.budgets, all = Object.values(R.table).flat().map(r => r[metric]);
  const lo = Math.floor(Math.min(...all) * 10) / 10, hi = 1;
  const x = v => L + (v - budgets[0]) / (budgets.at(-1) - budgets[0]) * (W - L - Rm);
  const y = v => T + (hi - v) / (hi - lo) * (H - T - B);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Freshness against crawls per hour. The table below lists the values.">`;
  for (let v = lo; v <= hi + 1e-9; v += .1) s += `<line x1="${L}" x2="${W - Rm}" y1="${y(v)}" y2="${y(v)}" stroke="var(--grid)"/><text x="${L - 8}" y="${y(v) + 4}" text-anchor="end">${Math.round(v * 100)}%</text>`;
  budgets.filter(b => b !== 8 || W > 500).forEach(b => s += `<text x="${x(b)}" y="${H - 22}" text-anchor="middle">${b}</text>`);
  s += `<text x="${(L + W) / 2}" y="${H - 4}" text-anchor="middle">Crawls per hour</text><line id="cross" y1="${T}" y2="${H - B}" stroke="var(--ink)" stroke-dasharray="3 3" visibility="hidden"/>`;
  Object.keys(NAMES).reverse().forEach(k => {
    s += `<polyline fill="none" stroke="${COLORS[k]}" stroke-width="${k === "dqn" ? 3.5 : 2}" points="${R.table[k].map(r => x(r.budget) + "," + y(r[metric])).join(" ")}"/>`;
    R.table[k].forEach(r => s += `<circle cx="${x(r.budget)}" cy="${y(r[metric])}" r="${k === "dqn" ? 4.5 : 3}" fill="${COLORS[k]}" stroke="var(--surface)" stroke-width="1.5"/>`);
  });
  box.innerHTML = s + "</svg><div class='tip' hidden></div>";
  const svg = box.firstChild, tip = box.lastChild, cross = box.querySelector("#cross");
  svg.onpointermove = e => {
    const r = svg.getBoundingClientRect(), px = (e.clientX - r.left) * W / r.width;
    const b = budgets.reduce((a, c) => Math.abs(x(c) - px) < Math.abs(x(a) - px) ? c : a);
    cross.setAttribute("x1", x(b)); cross.setAttribute("x2", x(b)); cross.setAttribute("visibility", "visible");
    const i = budgets.indexOf(b);
    tip.innerHTML = `<b>${b} crawls per hour</b><br>` + Object.keys(NAMES).sort((a, c) => R.table[c][i][metric] - R.table[a][i][metric])
      .map(k => `<span style="color:${COLORS[k]}">●</span> ${NAMES[k]} ${pct(R.table[k][i][metric])}`).join("<br>");
    tip.hidden = false;
    tip.style.left = (x(b) > W / 2 ? Math.max(0, x(b) - tip.offsetWidth - 8) : x(b) + 20) + "px";
    tip.style.top = "90px";
  };
  svg.onpointerleave = () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); };
}
$("metric").onclick = e => {
  if (!e.target.dataset.m || !R) return;
  metric = e.target.dataset.m;
  [...$("metric").children].forEach(b => b.setAttribute("aria-pressed", b === e.target));
  chart();
};

/* ---------- my pages ---------- */
async function loadPages() {
  if ((await api("/api/mode")).public) {
    $("tracker").innerHTML = "<h2>Your own pages</h2><p class='lead'>Tracking websites is switched off on this public demo. Run CrawlSense on your own computer to use it. You can still test a recording below.</p>";
    return;
  }
  const d = await api("/api/pages?budget=" + ($("perCheck").value || 3));
  const card = (url, tag, go, body) => `<div class="pagecard"><header><span class="tag ${go ? "go" : ""}">${tag}</span>
    <strong>${esc(url)}</strong><button type="button" data-remove="${esc(url)}">Remove</button></header>${body}</div>`;
  $("pageList").innerHTML =
    d.waiting.map(u => card(u, "Not checked yet", true, "<p>It will be fetched at your next check.</p>")).join("") +
    d.pages.map(p => card(p.url, p.crawl ? "Fetch next" : "Can wait", p.crawl,
      p.snapshots < 2
        ? "<p>Checked once. A second check is needed before changes can be spotted.</p>"
        : `<p>${esc(p.reason)}</p><p class="note">${p.snapshots} checks, ${p.changes_seen} ${p.changes_seen === 1 ? "change" : "changes"} seen, last check ${p.hours_since.toFixed(1)} h ago.</p>
           <details><summary>Show what drove this</summary>${explanationBars(p)}</details>`)).join("")
    || "<p>No pages yet. Add an address above to start tracking it.</p>";
}
async function act(button, work) {
  button.disabled = true; clearError();
  try { await work(); } catch (err) { fail(err); }
  button.disabled = false;
}
$("addForm").onsubmit = e => {
  e.preventDefault();
  act(e.submitter || $("addForm").querySelector("button"), async () => {
    await api("/api/pages", {url:$("url").value, importance:$("importance").value});
    $("url").value = "";
    await loadPages();
  });
};
$("pageList").onclick = e => {
  const url = e.target.dataset.remove;
  if (url) act(e.target, async () => { await api("/api/pages/remove", {url}); await loadPages(); });
};
$("perCheck").onchange = () => loadPages().catch(fail);
$("check").onclick = () => act($("check"), async () => {
  $("checkStatus").textContent = "Checking pages…";
  try {
    const d = await api("/api/pages/check", {budget:$("perCheck").value});
    $("checkStatus").textContent = `Checked ${d.saved} page(s).` + d.errors.map(x => ` Could not fetch ${x.url}: ${x.error}`).join("");
    await loadPages();
  } catch (err) { $("checkStatus").textContent = ""; throw err; }
});

async function replay(body) {
  $("replay").innerHTML = "<tbody><tr><td>Replaying…</td></tr></tbody>";
  try {
    const d = await api("/api/replay", {...body, share:$("share").value});
    $("replay").innerHTML = `<thead><tr><th>${d.pages} pages, ${d.times} recording times, ${d.budget} fetches each time</th>
      <th>Up to date, weighted</th><th>Wasted fetches</th></tr></thead><tbody>` +
      Object.values(d.policies).map(p => `<tr><td>${esc(p.name)}</td><td>${pct(p.weighted_freshness)}</td><td>${pct(p.wasted_share)}</td></tr>`).join("") + "</tbody>";
  } catch (err) { $("replay").innerHTML = ""; throw err; }
}
$("sample").onclick = () => act($("sample"), () => replay({sample:true}));
$("csv").onchange = () => act($("csv"), async () => {
  const file = $("csv").files[0];
  if (!file) return;
  const lines = (await file.text()).replace(/^\uFEFF/, "").trim().split(/\r?\n/).map(splitCsv);
  const head = lines.shift();
  $("csv").value = "";
  await replay({rows: lines.map(v => Object.fromEntries(head.map((h, i) => [h.trim(), v[i] ?? ""])))});
});
function splitCsv(line) {
  const out = [""]; let quoted = false;
  for (let i = 0; i < line.length; i++) {
    const c = line[i];
    if (c === '"') { if (quoted && line[i + 1] === '"') { out[out.length - 1] += c; i++; } else quoted = !quoted; }
    else if (c === "," && !quoted) out.push("");
    else out[out.length - 1] += c;
  }
  return out;
}

let resize;
addEventListener("resize", () => { clearTimeout(resize); resize = setTimeout(() => {
  if (sim && !$("live").hidden) draw();
  if (R && !$("results").hidden) chart();
}, 150); });
addEventListener("hashchange", show);
document.fonts.ready.then(show);
