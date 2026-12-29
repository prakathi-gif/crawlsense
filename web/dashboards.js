"use strict";
/* Overview, Arena, Decision lab and Training. Uses the helpers in app.js. */
const KEYS = Object.keys(NAMES);
const tile = (value, label, note) => `<div class="tile"><span>${label}</span><b>${value}</b><small>${note}</small></div>`;
/* A headline figure with two small bars comparing it with a baseline. */
const versus = (label, a, b, bName, fmt, max, note) => `<div class="tile"><span>${label}</span><b>${fmt(a)}</b><div class="vs">` +
  [["DQN", a, "var(--c-dqn)"], [bName, b, "var(--idle)"]].map(([n, v, c]) =>
    `${n}<i><u style="width:${v / max * 100}%;background:${c}"></u></i><em>${fmt(v)}</em>`).join("") + `</div><small>${note}</small></div>`;
const at32 = k => R.table[k].find(r => r.budget === 32);

/* One line chart for every new dashboard. `mark` = index of a vertical "now" line. */
function lines(box, {series, xs, xName, fmt, ticks, mark, height = 300}) {
  const W = Math.max(box.clientWidth, 280), H = height, L = 56, Rm = 12, T = 10, B = 40;
  const all = series.flatMap(s => s.values).filter(v => v !== null);
  let lo = Math.min(...all), hi = Math.max(...all);
  const pad = (hi - lo || 1) * .06; lo -= pad; hi += pad;
  const n = xs.length, x = i => L + i / (n - 1) * (W - L - Rm), y = v => T + (hi - v) / (hi - lo) * (H - T - B);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(series.map(q => q.name).join(", "))} by ${esc(xName)}">`;
  for (let i = 0; i <= 4; i++) {
    const v = lo + (hi - lo) * i / 4;
    s += `<line x1="${L}" x2="${W - Rm}" y1="${y(v)}" y2="${y(v)}" stroke="var(--grid)"/><text x="${L - 8}" y="${y(v) + 4}" text-anchor="end">${fmt(v)}</text>`;
  }
  ticks.forEach(i => s += `<text x="${x(i)}" y="${H - 22}" text-anchor="middle">${esc(xs[i])}</text>`);
  s += `<text x="${(L + W) / 2}" y="${H - 4}" text-anchor="middle">${esc(xName)}</text>`;
  if (mark !== undefined) s += `<line x1="${x(mark)}" x2="${x(mark)}" y1="${T}" y2="${H - B}" stroke="var(--soft)"/>`;
  s += `<line class="cross" y1="${T}" y2="${H - B}" stroke="var(--ink)" stroke-dasharray="3 3" visibility="hidden"/>`;
  [...series].reverse().forEach(q => {
    const pts = q.values.map((v, i) => v === null || i > (mark ?? n) ? null : `${x(i)},${y(v)}`).filter(Boolean);
    s += `<polyline fill="none" stroke="${q.color}" stroke-width="${q.width || 2}" stroke-linejoin="round" points="${pts.join(" ")}"/>`;
  });
  box.innerHTML = s + "</svg><div class='tip' hidden></div>";
  const svg = box.firstChild, tip = box.lastChild, cross = box.querySelector(".cross");
  svg.onpointermove = e => {
    const r = svg.getBoundingClientRect(), px = (e.clientX - r.left) * W / r.width;
    const i = Math.max(0, Math.min(mark ?? n - 1, Math.round((px - L) / (W - L - Rm) * (n - 1))));
    for (const a of ["x1", "x2"]) cross.setAttribute(a, x(i));
    cross.setAttribute("visibility", "visible");
    tip.innerHTML = `<b>${esc(xName)} ${esc(xs[i])}</b><br>` + series.filter(q => q.values[i] !== null)
      .sort((a, b) => b.values[i] - a.values[i])
      .map(q => `<span style="color:${q.color}">●</span> ${esc(q.name)} ${fmt(q.values[i])}`).join("<br>");
    tip.hidden = false;
    tip.style.left = Math.max(0, x(i) > W / 2 ? x(i) - tip.offsetWidth - 10 : x(i) + 12) + "px";
    tip.style.top = "14px";
  };
  svg.onpointerleave = () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); };
}

/* ---------- the living web ----------
   Angle: one sector per kind of page, one thread per page.
   Distance from the middle: hours since the page was last crawled (log scale). */
const calm = matchMedia("(prefers-reduced-motion:reduce)").matches;
const dayHour = t => `Day ${Math.floor(t / 24) + 1}, hour ${t % 24}`;
const HUB = .25, FAR = 120, RINGS = [[3, "3 h"], [12, "12 h"], [48, "2 days"]];
const reach = age => HUB + (1 - HUB) * Math.min(1, Math.log1p(age) / Math.log1p(FAR));

function fieldCard(key, place) {
  return `<div class="field" id="field-${place}-${key}"><header><h3>${NAMES[key]}</h3></header><small></small>
    <div class="webbox"><canvas role="img" aria-label="Web of 400 pages kept by ${NAMES[key]}. Pages further out were crawled longer ago."></canvas><strong></strong></div>
    <div class="tip" hidden></div></div>`;
}
/* Hours since the last crawl, for every page after every hour. Worked out once per run. */
function agesOf(run) {
  if (run.ages) return run.ages;
  let now = run.age;
  return run.ages = run.crawled.map(idx => { now = now.map(a => a + 1); idx.forEach(i => now[i] = 0); return now; });
}
const lanes = new WeakMap();
function lanesOf(pages) {                            // angle of each page, with a gap between the kinds
  if (lanes.has(pages)) return lanes.get(pages);
  const order = pages.map((_, i) => i).sort((a, b) => pages[a].site - pages[b].site || a - b);
  const names = [...new Set(order.map(i => pages[i].kind))], gap = .09, free = 2 * Math.PI - gap * names.length;
  const angle = [], arcs = names.map(name => ({name, from:9, to:-9}));
  order.forEach((p, n) => {
    const k = names.indexOf(pages[p].kind), a = -Math.PI / 2 + gap * (k + .5) + (n + .5) / order.length * free;
    angle[p] = a; arcs[k].from = Math.min(arcs[k].from, a); arcs[k].to = Math.max(arcs[k].to, a);
  });
  lanes.set(pages, {angle, arcs});
  return lanes.get(pages);
}
/* Draws the moment `time`, e.g. 5.25 is a quarter into hour 5. */
function drawWeb(card, data, key, time) {
  const c = card.querySelector("canvas"), W = c.clientWidth, dpr = window.devicePixelRatio || 1;
  if (!W) return;
  const H = W, px = Math.round(W * dpr);
  if (c.width !== px) { c.width = c.height = px; c.style.height = H + "px"; }
  const t = Math.min(data.hours - 1, Math.floor(time)), f = Math.min(1, time - t);
  const run = data.policies[key], ages = agesOf(run), before = t ? ages[t - 1] : run.age, {angle, arcs} = lanesOf(data.pages);
  const g = c.getContext("2d"), mid = W / 2, small = W < 380, R = mid - (small ? 18 : 26);
  g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
  // threads and sagging rings
  g.lineWidth = 1; g.strokeStyle = "rgba(255,255,255,.22)"; g.beginPath();
  for (const {from, to} of arcs) {
    const n = Math.max(3, Math.round((to - from) / .24)), step = (to - from) / n;
    for (let s = 0; s <= n; s++) {
      const a = from + s * step, x = Math.cos(a), y = Math.sin(a);
      g.moveTo(mid + x * R * HUB, mid + y * R * HUB); g.lineTo(mid + x * R, mid + y * R);
      if (s < n) for (const h of [1, 3, 6, 12, 24, 48, FAR]) {
        const r = R * reach(h), b = a + step, m = a + step / 2, sag = r * .955;
        g.moveTo(mid + x * r, mid + y * r);
        g.quadraticCurveTo(mid + Math.cos(m) * sag, mid + Math.sin(m) * sag, mid + Math.cos(b) * r, mid + Math.sin(b) * r);
      }
    }
  }
  g.stroke();
  // pages; those crawled this hour are pulled in along their thread
  const pull = Math.min(1, f / .6), ease = 1 - (1 - pull) ** 3, crawled = new Set(run.crawled[t]);
  const old = t ? run.stale[t - 1] : run.stale[t], bits = run.stale[t], unit = R * .0125;
  const spots = {fresh:[], stale:[]}, dots = [];
  g.strokeStyle = `rgba(255,255,255,${.75 * (1 - f)})`; g.lineWidth = small ? 1 : 1.6; g.beginPath();
  data.pages.forEach((p, i) => {
    const a = angle[i], hit = crawled.has(i), out = reach(before[i] + (hit ? 1 : f));
    const r = R * (hit ? out + (HUB - out) * ease : out), x = mid + Math.cos(a) * r, y = mid + Math.sin(a) * r;
    dots[i] = [x, y, Math.max(1.2, unit * Math.sqrt(p.importance))];
    (((hit && pull < 1 ? old : bits)[i] === "1") ? spots.stale : spots.fresh).push(dots[i]);
    if (hit) { g.moveTo(x, y); g.lineTo(mid + Math.cos(a) * R * out, mid + Math.sin(a) * R * out); }
  });
  g.stroke();
  for (const [name, color] of [["fresh", "--fresh"], ["stale", "--old"]]) {
    g.fillStyle = css(color); g.beginPath();
    spots[name].forEach(([x, y, r]) => { g.moveTo(x + r, y); g.arc(x, y, r, 0, 7); });
    g.fill();
  }
  // middle, ring labels in the first gap, kinds around the rim
  g.fillStyle = css("--bar"); g.beginPath(); g.arc(mid, mid, R * HUB * .9, 0, 7); g.fill();
  g.font = `500 ${small ? 11 : 13}px Plex, sans-serif`; g.textAlign = "center"; g.textBaseline = "middle";
  for (const [h, text] of RINGS) {
    const y = mid - R * reach(h), w = g.measureText(text).width + 10;
    g.fillStyle = css("--bar"); g.beginPath(); g.roundRect(mid - w / 2, y - 9, w, 18, 9); g.fill();
    g.fillStyle = "#fff"; g.fillText(text, mid, y + .5);
  }
  g.fillStyle = "#fff";
  for (const {name, from, to} of arcs) curved(g, name, mid, R + (small ? 9 : 13), (from + to) / 2);
  Object.assign(card, {dots, data, now:t});
  card.querySelector("strong").textContent = pct(run.series[t]);
}
function curved(g, text, mid, r, at) {               // letters set around the rim, never upside down
  const flip = Math.sin(at) > 0 ? -1 : 1, widths = [...text].map(ch => g.measureText(ch).width + .8);
  let a = at - flip * widths.reduce((x, y) => x + y, 0) / r / 2;
  [...text].forEach((ch, i) => {
    a += flip * widths[i] / r / 2;
    g.save(); g.translate(mid + Math.cos(a) * r, mid + Math.sin(a) * r); g.rotate(a + flip * Math.PI / 2); g.fillText(ch, 0, 0); g.restore();
    a += flip * widths[i] / r / 2;
  });
}
function hoverField(card, key) {
  const c = card.querySelector("canvas"), tip = card.querySelector(".tip");
  c.onpointermove = e => {
    if (!card.dots) return;
    let best = -1, near = 14;
    card.dots.forEach(([x, y], i) => { const d = Math.hypot(x - e.offsetX, y - e.offsetY); if (d < near) { near = d; best = i; } });
    tip.hidden = best < 0;
    if (best < 0) return;
    const p = card.data.pages[best], run = card.data.policies[key], h = agesOf(run)[card.now][best];
    tip.innerHTML = `<b>Page ${best}</b>, website ${p.site + 1}<br>${esc(p.kind)} changes, importance ${p.importance}×<br>Crawled ${h ? h + " h ago" : "this hour"}<br>${run.stale[card.now][best] === "1" ? "Copy out of date" : "Copy up to date"}`;
    const box = c.parentElement;
    tip.style.left = Math.max(0, Math.min(card.clientWidth - tip.offsetWidth - 4, box.offsetLeft + card.dots[best][0] + 12)) + "px";
    tip.style.top = box.offsetTop + card.dots[best][1] + 12 + "px";
  };
  c.onpointerleave = () => tip.hidden = true;
}

/* ---------- overview ---------- */
const HERO = ["dqn", "uniform"], HOUR_MS = 420;
let O = null, ovT = 0, ovOn = false, ovLast = 0, ovFrame = 0;
async function hero() {
  if (!O) {
    O = await api("/api/arena?budget=32&seed=11&only=" + HERO);
    $("ovFields").innerHTML = HERO.map(k => fieldCard(k, "ov")).join("");
    HERO.forEach(k => hoverField($("field-ov-" + k), k));
    ovT = calm ? O.hours - .001 : 0; ovOn = !calm;
  }
  heroDraw(); heroRun();
}
function heroDraw() {
  const t = Math.min(O.hours - 1, Math.floor(ovT));
  HERO.forEach(k => {
    const card = $("field-ov-" + k);
    drawWeb(card, O, k, Math.min(ovT, O.hours - .001));
    const n = [...O.policies[k].stale[t]].filter(b => b === "1").length;
    card.querySelector("small").textContent = `${n} of 400 copies out of date now`;
  });
  $("ovHour").textContent = dayHour(t); $("ovScrub").value = t;
  $("ovPlay").textContent = ovOn ? "Pause" : "Play";
}
function heroRun() {
  cancelAnimationFrame(ovFrame); ovLast = 0;
  const step = now => {
    if (!ovOn || $("overview").hidden) return;
    ovT += ovLast ? Math.min(now - ovLast, 100) / HOUR_MS : 0; ovLast = now;
    if (ovT >= O.hours) { ovT = O.hours - 1; ovOn = false; }
    heroDraw();
    ovFrame = requestAnimationFrame(step);
  };
  if (ovOn) ovFrame = requestAnimationFrame(step);
}
$("ovPlay").onclick = () => { if (!O) return; ovOn = !ovOn; if (ovOn && ovT >= O.hours - 1) ovT = 0; heroDraw(); heroRun(); };
$("ovScrub").oninput = () => { if (!O) return; ovOn = false; ovT = +$("ovScrub").value; heroDraw(); };

async function overview() {
  await getResults();
  const saved = Object.fromEntries(R.savings.weighted_freshness.map(s => [s.policy, s.mean_saved]));
  const d = at32("dqn"), u = at32("uniform"), p = R.predictor;
  $("ovHeadline").textContent = saved.uniform > 0
    ? `${pct(saved.uniform, 0)} fewer crawls, with important pages just as fresh`
    : "The DQN did not save crawls against uniform revisiting";
  $("ovSetup").textContent = `Our DQN against uniform revisiting, averaged over ${R.setup.seeds.length} sets of ${R.setup.pages} simulated pages. Below, both look after another 400 pages for a week, with 32 crawls an hour each.`;
  const h = v => v.toFixed(1) + " h", slow = Math.max(d.staleness_delay, u.staleness_delay) * 1.1;
  $("tiles").innerHTML =
    versus("Collection up to date", d.weighted_freshness, u.weighted_freshness, "Uniform", pct, 1, "Weighted by importance") +
    versus("Average delay", d.staleness_delay, u.staleness_delay, "Uniform", h, slow, "Before a change is picked up, lower is better") +
    versus("Wasted crawls", d.wasted_share, u.wasted_share, "Uniform", pct, 1, "Found nothing new, lower is better") +
    versus("Predictor accuracy", p.accuracy, p.rate_only.accuracy, "Rate only", pct, 1, "Guessing whether a page changed");
  if (!$("ovNote")) $("tiles").insertAdjacentHTML("afterend", `<p class="note" id="ovNote">The first three figures are at 32 crawls per hour for 400 pages.</p>`);
  $("ovSavings").innerHTML = barList(KEYS.slice(1).filter(k => saved[k] !== null)
    .map(k => ({name:NAMES[k], value:saved[k]})), KEYS.some(k => saved[k] < 0), v => pct(v, 0));
  const plain = R.savings.freshness.find(x => x.policy === "uniform").mean_saved;
  $("ovBut").textContent = plain < 0
    ? `The trade-off: if every page counted equally, the DQN would need ${pct(-plain, 0)} more crawls than uniform revisiting. It puts important pages first.`
    : `Counting every page equally, it still saves ${pct(plain, 0)} against uniform revisiting.`;
  const w = await api("/api/real").catch(() => null), v = w?.savings.dqn.weighted_freshness.uniform;
  $("ovBig").parentElement.hidden = v == null;
  if (v != null) {
    $("ovBig").textContent = pct(Math.abs(v), 0);
    $("ovReal").textContent = `${v > 0 ? "fewer" : "more"} crawls than uniform revisiting on ${w.setup.pages} real Wikipedia articles, for the same freshness. The DQN had only ever trained in a simulator.`;
  }
  $("target").oninput = planner; planner();
}

function planner() {
  const target = +$("target").value / 100, budgets = R.setup.budgets, most = budgets.at(-1);
  $("targetOut").textContent = pct(target, 0);
  const need = k => {                               // straight line between measured budgets
    const v = R.table[k].map(r => r.weighted_freshness);
    if (target <= v[0]) return {n:budgets[0], text:`≤ ${budgets[0]}`};
    const i = v.findIndex(f => f >= target);
    if (i < 0) return {n:most, text:`over ${most}`};
    const n = budgets[i - 1] + (target - v[i - 1]) / (v[i] - v[i - 1]) * (budgets[i] - budgets[i - 1]);
    return {n, text:n.toFixed(0)};
  };
  $("planner").innerHTML = KEYS.map(k => { const q = need(k);
    return `<div class="bar"><span>${NAMES[k]}</span><span class="track"><b style="width:${q.n / most * 100}%;background:${COLORS[k]}"></b></span><span>${q.text}</span></div>`;
  }).join("");
}

/* ---------- arena ---------- */
let A = null, arSeed = 11, raceTimer = null, arTicket = 0;
async function loadArena() {
  const mine = ++arTicket;
  stopRace();
  $("arHeadline").textContent = "Running six schedulers…";
  $("race").disabled = true;
  try {
    const data = await api(`/api/arena?budget=${$("arBudget").value}&seed=${arSeed}`);
    if (mine !== arTicket) return;
    A = data; clearError();
    $("arHour").value = A.hours - 1;
    $("standings").innerHTML = KEYS.map(k => `<div class="lane ${k}" id="lane-${k}"><div><span>${NAMES[k]}</span><span></span></div><i><b style="background:${COLORS[k]}"></b></i></div>`).join("");
    $("arFields").innerHTML = KEYS.map(k => fieldCard(k, "ar")).join("");
    KEYS.forEach(k => hoverField($("field-ar-" + k), k));
    kinds(); arena();
  } catch (err) { if (mine === arTicket) { $("arHeadline").textContent = "Scheduler arena"; fail(err); } }
  if (mine === arTicket) $("race").disabled = false;
}
function arena() {
  const t = +$("arHour").value, val = k => A.policies[k].series[t];
  const order = [...KEYS].sort((a, b) => val(b) - val(a));
  $("arHourOut").textContent = dayHour(t);
  order.forEach((k, i) => {
    const lane = $("lane-" + k);
    lane.style.transform = `translateY(${i * 52}px)`;
    lane.querySelector("div span").textContent = `${i + 1}. ${NAMES[k]}`;
    lane.querySelector("div span + span").textContent = pct(val(k));
    const card = $("field-ar-" + k);
    drawWeb(card, A, k, t + .35);
    card.classList.toggle("first", i === 0);
    card.querySelector("h3").textContent = `${i + 1}. ${NAMES[k]}`;
    lane.querySelector("b").style.width = val(k) * 100 + "%";
  });
  const gap = 100 * (val(order[0]) - val(order[1]));
  $("arHeadline").textContent = `${NAMES[order[0]]} ${t === A.hours - 1 ? "wins this week" : "leads"}, ${gap.toFixed(1)} points ahead of ${NAMES[order[1]]}`;
  lines($("arChart"), {xs:A.policies.dqn.series.map((_, i) => String(i + 1)), xName:"Hour", mark:t,
    ticks:[23, 47, 71, 95, 119, 143, 167], fmt:v => pct(v, 0) , height:312,
    series:KEYS.map(k => ({name:NAMES[k], color:COLORS[k], values:A.policies[k].series, width:k === "dqn" ? 3.5 : 2}))});
}
function kinds() {
  const names = Object.keys(A.kind_counts);
  const all = KEYS.flatMap(k => names.map(n => A.policies[k].kinds[n].weighted_freshness));
  const lo = Math.min(...all), hi = Math.max(...all);
  const about = {steady:"random, constant rate", bursty:"quiet, then flurries", periodic:"on a timetable"};
  $("kinds").innerHTML = `<thead><tr><th>Scheduler</th>${names.map(n => `<th>${esc(n)}<small>${about[n]}, ${A.kind_counts[n]} pages</small></th>`).join("")}</tr></thead><tbody>` +
    KEYS.map(k => `<tr><td>${NAMES[k]}</td>${names.map(n => {
      const c = A.policies[k].kinds[n], s = Math.round((c.weighted_freshness - lo) / (hi - lo || 1) * 45) + 5;
      return `<td style="background:color-mix(in srgb,var(--blue) ${s}%,var(--surface))">${pct(c.weighted_freshness)}<small>${pct(c.crawl_share, 0)} of crawls</small></td>`;
    }).join("")}</tr>`).join("") + "</tbody>";
}
function stopRace() { clearInterval(raceTimer); raceTimer = null; $("race").textContent = "Race"; }
$("race").onclick = () => {
  if (raceTimer) return stopRace();
  if (!A) return;
  const h = $("arHour");
  if (+h.value >= +h.max) h.value = 0;
  $("race").textContent = "Pause"; arena();
  raceTimer = setInterval(() => { h.value = +h.value + 1; arena(); if (+h.value >= +h.max) stopRace(); }, 80);
};
$("arHour").oninput = () => { stopRace(); if (A) arena(); };
$("arBudget").oninput = () => $("arBudgetOut").textContent = $("arBudget").value;
$("arBudget").onchange = loadArena;
$("arShuffle").onclick = () => { arSeed = (arSeed + 37) % 100000; loadArena(); };

/* ---------- decision lab ---------- */
const hoursText = h => h < 48 ? `${h} h` : `${+(h / 24).toFixed(1)} days`;
const FIELDS = [
  {id:"hours_since", label:"Last crawled", steps:[0,1,2,3,4,6,8,12,16,24,36,48,72,96,168,336], show:v => hoursText(v) + " ago"},
  {id:"change_every", label:"Changes about every", steps:[1,2,4,6,8,12,24,48,72,168,336,720], show:hoursText},
  {id:"importance", label:"Importance", steps:[.15,.3,.5,.75,1,1.5,2,3,4,6], show:v => v + "× average"},
  {id:"related", label:"Related pages that just changed", steps:[0,.1,.2,.3,.4,.5,.6,.7,.8,.9,1], show:v => pct(v, 0)},
  {id:"price", label:"Price of a crawl", steps:[.05,.1,.2,.5,1,1.7,3,5,8,10],
    show:v => v + ({.2:" (as at 96 crawls/h)", 1.7:" (as at 32 crawls/h)", 8:" (as at 8 crawls/h)"}[v] || "")},
];
const PRESETS = {
  news:{hours_since:3, change_every:2, importance:4, related:.7, price:1.7, changed_last:1},
  archive:{hours_since:72, change_every:720, importance:.3, related:0, price:1.7, changed_last:0},
  shop:{hours_since:24, change_every:24, importance:1, related:.3, price:1.7, changed_last:1},
  burst:{hours_since:12, change_every:168, importance:1, related:.9, price:1.7, changed_last:0}};
$("labForm").innerHTML = FIELDS.map(f => `<label class="slider"><span>${f.label} <output id="o-${f.id}"></output></span>
  <input type="range" id="f-${f.id}" min="0" max="${f.steps.length - 1}"></label>`).join("") +
  `<label class="check"><input type="checkbox" id="f-changed_last"> It had changed at the last visit</label>`;
const nearest = (steps, v) => steps.reduce((b, s, i) => Math.abs(s - v) < Math.abs(steps[b] - v) ? i : b, 0);
const labValue = f => f.steps[+$("f-" + f.id).value];
function setPage(page) {
  FIELDS.forEach(f => { if (f.id in page) $("f-" + f.id).value = nearest(f.steps, page[f.id]); });
  if ("changed_last" in page) $("f-changed_last").checked = !!page.changed_last;
  askLab();
}
let labTicket = 0, labWait = null, labReady = false;
function askLab() {
  FIELDS.forEach(f => {
    const text = f.show(labValue(f));
    $("o-" + f.id).textContent = text; $("f-" + f.id).setAttribute("aria-valuetext", text);
  });
  clearTimeout(labWait); labWait = setTimeout(lab, 120);
}
async function lab() {
  const mine = ++labTicket;
  const q = new URLSearchParams(FIELDS.map(f => [f.id, labValue(f)]));
  q.set("changed_last", $("f-changed_last").checked ? 1 : 0);
  $("verdict").style.opacity = .5;
  try {
    const d = await api("/api/whatif?" + q);
    if (mine !== labTicket) return;
    clearError();
    const pos = 50 + 48 * Math.tanh(d.advantage);      // squeezes any score onto the scale
    $("verdict").innerHTML = `<div class="call ${d.crawl ? "" : "wait"}"><b>${d.crawl ? "Crawl it" : "Leave it"}</b>
      <span>${esc(d.reason)}</span><div class="gauge"><i style="left:${pos}%"></i></div>
      <div class="ends"><span>Wait</span><span>Score ${signed(d.advantage)}</span><span>Crawl</span></div></div>
      <div class="inside"><h3>What decided it</h3>${explanationBars(d)}</div>`;
    drawMap(d.map);
  } catch (err) { if (mine === labTicket) fail(err); }
  if (mine === labTicket) $("verdict").style.opacity = 1;
}
function drawMap(m) {
  const top = Math.max(...m.score.flat().map(Math.abs), 1e-9);
  const col = nearest(m.hours_since, labValue(FIELDS[0])), row = nearest(m.change_every, labValue(FIELDS[1]));
  $("map").innerHTML = `<thead><tr><th>Changes every</th>${m.hours_since.map(h => `<th>${hoursText(h)}</th>`).join("")}</tr></thead><tbody>` +
    m.score.map((cells, r) => `<tr><th>${hoursText(m.change_every[r])}</th>${cells.map((v, c) =>
      `<td class="${r === row && c === col ? "at" : ""}" data-r="${m.change_every[r]}" data-c="${m.hours_since[c]}"
        title="Last crawled ${hoursText(m.hours_since[c])} ago, changes every ${hoursText(m.change_every[r])}: ${v > 0 ? "crawl" : "wait"} (${signed(v)})"
        style="background:color-mix(in srgb,var(--${v > 0 ? "blue" : "red"}) ${Math.round(Math.sqrt(Math.abs(v) / top) * 85)}%,var(--mid))">${v > 0 ? "●" : ""}</td>`).join("")}</tr>`).join("") +
    `</tbody><tfoot><tr><th></th><th colspan="${m.hours_since.length}">Time since last crawl</th></tr></tfoot>`;
}
$("labForm").oninput = askLab;
$("presets").onclick = e => { const p = PRESETS[e.target.dataset.p]; if (p) setPage(p); };
$("map").onclick = e => {
  const c = e.target.closest("td");
  if (c) setPage({change_every:+c.dataset.r, hours_since:+c.dataset.c});
};

/* ---------- training ---------- */
async function training() {
  await getResults();
  const t = R.training, mean = a => a.reduce((x, y) => x + y, 0) / a.length;
  const first = mean(t.slice(0, 5).map(r => r.reward)), last = mean(t.slice(-5).map(r => r.reward));
  $("trHeadline").textContent = last > first
    ? `Average penalty fell by ${pct(1 - last / first, 0)} between the first and last five episodes`
    : "Average reward did not improve over training";
  $("trSetup").textContent = `Double DQN with experience replay and a target network, trained for ${t.length} episodes in the simulator.`;
  $("trTiles").innerHTML = tile(first.toFixed(3), "Reward, first 5 episodes", "Average per page and hour.") +
    tile(last.toFixed(3), "Reward, last 5 episodes", "Includes the random exploration left.") +
    tile(R.predictor.train_rows.toLocaleString(), "Visits the predictor learned from", `Tested on ${R.predictor.test_rows.toLocaleString()} others.`);
  const xs = t.map(r => String(r.episode)), ticks = t.map((_, i) => i).filter(i => i === 0 || (i + 1) % 10 === 0);
  const smooth = t.map((_, i) => mean(t.slice(Math.max(0, i - 4), i + 1).map(r => r.reward)));
  const plot = (id, series, fmt, height) => lines($(id), {xs, ticks, xName:"Episode", series, fmt, height});
  plot("trReward", [{name:"5-episode average", color:COLORS.dqn, values:smooth, width:3},
    {name:"This episode", color:"var(--idle)", values:t.map(r => r.reward), width:1.5}], v => v.toFixed(3), 300);
  plot("trLoss", [{name:"Loss", color:COLORS.dqn, values:t.map(r => r.loss)}], v => v.toFixed(3), 240);
  plot("trEps", [{name:"Random decisions", color:COLORS.dqn, values:t.map(r => r.epsilon)}], v => pct(v, 0), 240);
}

/* ---------- test on real pages ---------- */
const REAL = {dqn:"DQN, simulator only", dqn_adapted:"DQN, adapted to real pages", optimal:NAMES.optimal,
  uniform:NAMES.uniform, proportional:NAMES.proportional, predictor_only:NAMES.predictor_only};
let W = null;
const grid = (id, head, rows) => $(id).innerHTML = `<thead><tr>${head.map(h => `<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>${rows.map(r => `<tr>${r.join("")}</tr>`).join("")}</tbody>`;
const mood = v => v > 0 ? "better" : v < 0 ? "worse" : "";
async function real() {
  W ??= await api("/api/real");
  const s = W.setup, keys = Object.keys(REAL), color = k => `var(--c-${k})`, others = keys.slice(2);
  const at = k => W.table[k].find(r => r.budget === s.shown);
  const clear = d => d.low > 0 ? 1 : d.high < 0 ? -1 : 0;
  const word = o => ["is less fresh than", "cannot be told apart from", "is fresher than"][clear(W.difference.dqn[o]) + 1];
  $("reHeadline").textContent = `On real pages, the simulator-trained DQN ${word("uniform")} uniform revisiting` +
    (word("uniform") === word("optimal") ? " and the optimal-rate method" : ` and ${word("optimal")} the optimal-rate method`);
  $("reSetup").textContent = `Tested on ${s.pages} Wikipedia articles in ${s.wikis.length} languages, with ${s.shown} crawls an hour for ${Math.round(s.test_hours / 24)} days.`;
  $("reFigures").innerHTML = [[s.edits.toLocaleString(), "real edits in 60 days"], [pct(at("dqn").weighted_freshness), "fresh with our DQN"],
    [pct(at("uniform").weighted_freshness), "fresh with uniform revisiting"], [pct(at("optimal").weighted_freshness), "fresh with optimal rate"]]
    .map(([v, t]) => `<div><b>${v}</b>${t}</div>`).join("");
  $("reChartNote").textContent = `Running average at ${s.shown} crawls an hour.`;
  const n = W.series.dqn.length, days = [...Array(n).keys()].filter(i => (i + 1) % 96 === 0);
  lines($("reChart"), {xs:W.series.dqn.map((_, i) => String(+((i + 1) / 24).toFixed(1))), ticks:days, xName:"Day", fmt:v => pct(v, 1),
    series:keys.map(k => ({name:REAL[k], color:color(k), values:W.series[k], width:k === "dqn" ? 3.5 : 2}))});
  $("reStanding").innerHTML = [...keys].sort((a, b) => at(b).weighted_freshness - at(a).weighted_freshness).map(k =>
    `<div class="bar"><span>${REAL[k]}</span><span class="track"><b style="width:${at(k).weighted_freshness * 100}%;background:${color(k)}"></b></span><span>${pct(at(k).weighted_freshness)}</span></div>`).join("");
  const points = d => { const f = v => (v > 0 ? "+" : "") + (100 * v).toFixed(1);
    return `<td><span class="${mood(clear(d))}">${f(d.mean)}</span> (${f(d.low)} to ${f(d.high)})</td>`; };
  grid("reDiff", ["Compared with", REAL.dqn, REAL.dqn_adapted], others.map(o => [`<td>${REAL[o]}</td>`, points(W.difference.dqn[o]), points(W.difference.dqn_adapted[o])]));
  const save = v => v === null ? "<td>out of range</td>" : `<td class="${mood(v)}">${pct(v)}</td>`;
  grid("reSaved", ["Compared with", `${REAL.dqn}, weighted`, `${REAL.dqn}, equal`, `${REAL.dqn_adapted}, weighted`, `${REAL.dqn_adapted}, equal`, `${REAL.dqn}, data`],
    others.map(o => [`<td>${REAL[o]}</td>`, ...["dqn", "dqn_adapted"].flatMap(m => ["weighted_freshness", "freshness"].map(q => save(W.savings[m][q][o]))), save(W.data_saved.dqn[o])]));
  grid("reTable", ["Crawls an hour", ...s.budgets.map(String)], keys.map(k => [`<td>${REAL[k]}</td>`, ...W.table[k].map(r => `<td>${pct(r.weighted_freshness)}</td>`)]));
  const all = Object.values(W.by_wiki).flatMap(o => Object.values(o)), lo = Math.min(...all), hi = Math.max(...all);
  grid("reWiki", ["Scheduler", ...s.wikis.map(w => w.toUpperCase())], keys.map(k => [`<td>${REAL[k]}</td>`, ...s.wikis.map(w => { const v = W.by_wiki[w][k];
    return `<td style="background:color-mix(in srgb,var(--blue) ${Math.round((v - lo) / (hi - lo || 1) * 45) + 5}%,var(--surface))">${pct(v)}</td>`; })]));
  grid("rePredictor", ["Measure", "Trained in simulator", "Trained on real pages", "Change rate only"],
    [["Accuracy", "accuracy"], ["Precision", "precision"], ["Recall", "recall"], ["F1", "f1"], ["Area under ROC curve", "roc_auc"], ["Accuracy of always guessing the common answer", "majority_accuracy"]]
    .map(([t, q]) => [`<td>${t}</td>`, ...["simulator", "adapted", "rate_only"].map(m => `<td>${pct(W.predictor[m][q])}</td>`)]));
}

/* ---------- presentation ---------- */
const TOUR = [
  ["overview", () => "Search engines keep copies of web pages, and pages change without warning. Orange means our copy is out of date. Checking every page all the time would waste bandwidth.", () => { ovT = 0; ovOn = !calm; if (O) { heroDraw(); heroRun(); } }],
  ["overview", () => "Pages drift outwards as their copy ages. Uniform revisiting treats every page alike. Our DQN pulls important pages back sooner and lets the others wait."],
  ["arena", () => "Six schedulers, the same pages, the same budget. Each one weaves a different web. Watch the ranking change through the week.", async () => { while (!A && $("arena").hidden === false) await new Promise(r => setTimeout(r, 200)); if (A && !raceTimer && !$("arena").hidden && !calm) { $("arHour").value = 0; $("race").click(); } }],
  ["lab", () => "We can question the network. An old archive page: is it worth a crawl? SHAP shows what pushed the decision each way.", () => setPage(PRESETS.archive)],
  ["lab", () => "Now a busy news page. Same network, same price for a crawl, and the balance of reasons shifts.", () => setPage(PRESETS.news)],
  ["results", () => "In the simulator, the DQN saves most against the simple strategies. Against the optimal-rate method from the literature, the gain is small."],
  ["real", () => "Then the real test: Wikipedia articles and their true edit times. The DQN clearly beats uniform revisiting and is level with the optimal-rate method."],
];
let step = -1;
function tour(n) {
  step = n;
  const on = n >= 0;
  $("tour").hidden = !on; document.body.classList.toggle("touring", on);
  if (!on) { $("present").focus(); return; }
  const [id, text, act] = TOUR[n];
  $("tourText").textContent = text();
  $("tourDots").textContent = `${n + 1} of ${TOUR.length}`;
  $("tourBack").disabled = n === 0;
  $("tourNext").textContent = n === TOUR.length - 1 ? "Finish" : "Next";
  const run = () => act && act();
  if (location.hash === "#" + id || (!location.hash && id === "overview")) run();
  else { addEventListener("section", () => setTimeout(run), {once:true}); location.hash = id; }
}
$("present").onclick = () => { tour(0); $("tourNext").focus(); };
$("tourNext").onclick = () => tour(step + 1 < TOUR.length ? step + 1 : -1);
$("tourBack").onclick = () => tour(step - 1);
$("tourEnd").onclick = () => tour(-1);
addEventListener("keydown", e => {
  if (step < 0 || /INPUT|SELECT|CANVAS/.test(e.target.tagName)) return;
  if (e.key === "ArrowRight") $("tourNext").click();
  else if (e.key === "ArrowLeft" && step > 0) tour(step - 1);
  else if (e.key === "Escape") tour(-1);
});

const OPEN = {
  real: () => real().catch(fail),
  overview: () => { overview().catch(fail); hero().catch(fail); },
  arena: () => A ? arena() : loadArena(),
  lab: () => { if (!labReady) { labReady = true; setPage(PRESETS.shop); } },
  training: () => training().catch(fail),
};
addEventListener("section", e => { if (e.detail !== "arena") stopRace(); OPEN[e.detail]?.(); });
let reflow;
addEventListener("resize", () => { clearTimeout(reflow); reflow = setTimeout(() => {
  if (O && !$("overview").hidden) heroDraw();
  if (A && !$("arena").hidden) arena();
  if (R && !$("training").hidden) training();
  if (W && !$("real").hidden) real().catch(fail);
}, 150); });
