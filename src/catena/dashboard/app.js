"use strict";

// Every name that comes from the store (chains, models, errors) goes in with
// textContent or as an SVG text node: nothing is parsed as HTML.

const SVG = "http://www.w3.org/2000/svg";
const REFRESH_MS = 15000;
let days = 30;
let openRun = null;
let runLimit = 25;

const $ = (id) => document.getElementById(id);

function el(tag, attrs, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
  for (const c of children) node.append(c instanceof Node ? c : String(c ?? ""));
  return node;
}

function svg(tag, attrs) {
  const node = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
  return node;
}

// --- formatting ------------------------------------------------------------

function usd(v) {
  v = Number(v) || 0;
  if (v === 0) return "$0.00";
  if (Math.abs(v) < 1) return "$" + v.toFixed(4);
  if (Math.abs(v) < 1000) return "$" + v.toFixed(2);
  return "$" + Math.round(v).toLocaleString();
}

function count(v) {
  v = Number(v) || 0;
  if (v >= 1e6) return (v / 1e6).toFixed(1) + "M";
  if (v >= 1e4) return (v / 1e3).toFixed(1) + "k";
  return v.toLocaleString();
}

function duration(s) {
  s = Number(s) || 0;
  if (s < 1) return Math.round(s * 1000) + " ms";
  if (s < 60) return s.toFixed(1) + " s";
  const m = Math.floor(s / 60);
  return m + " min " + Math.round(s % 60) + " s";
}

function when(ts) {
  const d = new Date(ts * 1000);
  const today = new Date();
  const time = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  if (d.toDateString() === today.toDateString()) return time;
  return d.toLocaleDateString([], { month: "short", day: "numeric" }) + " " + time;
}

function dayKey(d) {
  const p = (n) => String(n).padStart(2, "0");
  return d.getFullYear() + "-" + p(d.getMonth() + 1) + "-" + p(d.getDate());
}

function dayLabel(key, long) {
  const [y, m, d] = key.split("-").map(Number);
  const opts = long ? { weekday: "short", month: "short", day: "numeric", year: "numeric" } : { month: "short", day: "numeric" };
  return new Date(y, m - 1, d).toLocaleDateString([], opts);
}

const STATUS = {
  ok: { label: "OK", path: "M4.5 8.2l2.3 2.3 4.7-4.9" },
  error: { label: "Failed", path: "M5.5 5.5l5 5M10.5 5.5l-5 5" },
  running: { label: "Running", path: "M8 4.8V8l2.2 1.4" },
};

function statusBadge(status) {
  const s = STATUS[status] || { label: String(status), path: "" };
  const icon = svg("svg", { width: "16", height: "16", viewBox: "0 0 16 16", "aria-hidden": "true" });
  icon.append(svg("circle", { cx: "8", cy: "8", r: "7", fill: "none", stroke: "currentColor", "stroke-width": "1.5" }));
  if (s.path) icon.append(svg("path", { d: s.path, fill: "none", stroke: "currentColor", "stroke-width": "1.6", "stroke-linecap": "round", "stroke-linejoin": "round" }));
  return el("span", { class: "status " + status }, icon, s.label);
}

// --- tooltip ---------------------------------------------------------------

const tip = () => $("tooltip");

function showTip(target, title, lines, event) {
  const t = tip();
  t.replaceChildren(el("strong", {}, title), ...lines.flatMap((l, i) => (i ? [el("br"), el("span", {}, l)] : [el("span", {}, l)])));
  t.hidden = false;
  const r = target.getBoundingClientRect();
  const x = event && event.clientX ? event.clientX : r.left + r.width / 2;
  const y = event && event.clientY ? event.clientY : r.top;
  const w = t.offsetWidth, h = t.offsetHeight;
  t.style.left = Math.max(8, Math.min(window.innerWidth - w - 8, x - w / 2)) + "px";
  t.style.top = (y - h - 12 < 8 ? y + 16 : y - h - 12) + "px";
}

function hideTip() { tip().hidden = true; }

function withTip(node, title, lines) {
  node.addEventListener("mousemove", (e) => showTip(node, title, lines, e));
  node.addEventListener("mouseleave", hideTip);
  node.addEventListener("focus", () => showTip(node, title, lines));
  node.addEventListener("blur", hideTip);
}

// --- data ------------------------------------------------------------------

async function api(path) {
  const sep = path.includes("?") ? "&" : "?";
  const res = await fetch(path + sep + "days=" + days, { cache: "no-store" });
  const body = await res.json();
  if (!res.ok) throw Object.assign(new Error(body.error || res.statusText), { status: res.status });
  return body;
}

async function refresh() {
  try {
    const [summary, byDay, byModel, byChain, runs] = await Promise.all([
      api("/api/summary"),
      api("/api/costs?by=day"),
      api("/api/costs?by=model"),
      api("/api/costs?by=chain"),
      api("/api/runs?limit=" + (runLimit + 1)),
    ]);
    $("notice").hidden = true;
    $("db").textContent = summary.db;
    renderKpis(summary);
    renderDays(byDay);
    renderBars($("chart-models"), byModel, "calls");
    renderBars($("chart-chains"), byChain, "runs");
    renderRuns(runs);
    if (openRun) showRun(openRun, false);
  } catch (e) {
    const n = $("notice");
    n.hidden = false;
    if (e.status === 404) {
      n.replaceChildren(
        e.message + ". Record runs with ",
        el("code", {}, "RunStore().record()"),
        " (from catena.store), or point the dashboard at a store with ",
        el("code", {}, "--db"),
        "."
      );
    } else {
      n.textContent = "Could not load the run store: " + e.message;
    }
  }
}

// --- KPI tiles -------------------------------------------------------------

function renderKpis(s) {
  $("kpi-spend").textContent = usd(s.cost_usd);
  $("kpi-spend-sub").textContent = count(s.input_tokens) + " in · " + count(s.output_tokens) + " out tokens";
  $("kpi-runs").textContent = count(s.runs);
  $("kpi-runs-sub").textContent = s.runs ? usd(s.cost_usd / Math.max(1, s.runs)) + " per run (avg)" : "";
  $("kpi-calls").textContent = count(s.calls);
  $("kpi-calls-sub").textContent = s.failed_calls ? count(s.failed_calls) + " failed" : (s.cache_read_tokens ? count(s.cache_read_tokens) + " cached tokens read" : "");
  $("kpi-errors").textContent = s.runs ? (s.error_rate * 100).toFixed(s.error_rate && s.error_rate < 0.1 ? 1 : 0) + "%" : "–";
  $("kpi-errors-sub").textContent = s.runs ? count(s.failed_runs) + " of " + count(s.runs) + " runs" : "";
}

// --- spend per day (columns) -------------------------------------------------

function niceMax(v) {
  if (v <= 0) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= v) return m * p;
  return 10 * p;
}

function fillDays(rows) {
  const byKey = new Map(rows.map((r) => [r.key, r]));
  const end = new Date();
  let start;
  if (days > 0) {
    start = new Date(end);
    start.setDate(start.getDate() - Math.ceil(days) + 1);
  } else if (rows.length) {
    const [y, m, d] = rows[0].key.split("-").map(Number);
    start = new Date(y, m - 1, d);
  } else {
    start = new Date(end);
  }
  const out = [];
  for (const d = new Date(start); dayKey(d) <= dayKey(end); d.setDate(d.getDate() + 1)) {
    const key = dayKey(d);
    out.push(byKey.get(key) || { key, calls: 0, cost_usd: 0 });
  }
  return out;
}

function renderDays(rows) {
  const data = fillDays(rows);
  const box = $("chart-days");
  const W = Math.max(280, box.clientWidth), H = box.clientHeight || 200;
  const left = 52, right = 4, top = 8, bottom = 22;
  const plotW = W - left - right, plotH = H - top - bottom;
  const max = niceMax(Math.max(0, ...data.map((d) => d.cost_usd)));
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Spend per day" });

  for (let i = 0; i <= 4; i++) {
    const y = top + plotH - (plotH * i) / 4;
    if (i) root.append(svg("line", { class: "grid", x1: left, x2: W - right, y1: y, y2: y }));
    const t = svg("text", { class: "tick", x: left - 8, y: y + 4, "text-anchor": "end" });
    t.textContent = "$" + ((max * i) / 4).toFixed(max < 0.1 ? 4 : max < 10 ? 2 : 0);
    root.append(t);
  }

  const slot = plotW / data.length;
  const bw = Math.max(1, Math.min(24, slot - 2));
  const labelEvery = Math.ceil(data.length / Math.max(1, Math.floor(plotW / 64)));
  data.forEach((d, i) => {
    const x = left + i * slot + (slot - bw) / 2;
    const h = d.cost_usd > 0 ? Math.max(2, (d.cost_usd / max) * plotH) : 0;
    const y = top + plotH - h;
    const hit = svg("rect", { class: "hit", x: left + i * slot, y: top, width: slot, height: plotH, tabindex: "0" });
    const r = Math.min(4, bw / 2, h);
    // Rounded at the data end only, square on the baseline.
    const col = svg("path", {
      class: "col",
      d: h ? `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + bw - r}Q${x + bw},${y} ${x + bw},${y + r}V${y + h}Z` : "",
    });
    root.append(hit, col);
    withTip(hit, dayLabel(d.key, true), [usd(d.cost_usd) + " · " + count(d.calls) + " calls"]);
    if ((data.length - 1 - i) % labelEvery === 0) {
      const t = svg("text", { class: "tick", x: left + i * slot + slot / 2, y: H - 6, "text-anchor": "middle" });
      t.textContent = dayLabel(d.key);
      root.append(t);
    }
  });
  root.append(svg("line", { class: "base", x1: left, x2: W - right, y1: top + plotH, y2: top + plotH }));
  box.replaceChildren(root);

  const body = $("table-days").tBodies[0];
  body.replaceChildren(
    ...data.slice().reverse().map((d) =>
      el("tr", {}, el("td", {}, dayLabel(d.key, true)), el("td", { class: "num" }, count(d.calls)), el("td", { class: "num" }, usd(d.cost_usd)))
    )
  );
}

// --- spend by model / chain (ranked bars) ------------------------------------

function renderBars(box, rows, unit) {
  if (!rows.length) {
    box.replaceChildren(el("p", { class: "empty" }, "Nothing recorded in this period."));
    return;
  }
  const shown = rows.slice(0, 8);
  if (rows.length > 8) {
    const rest = rows.slice(8);
    shown.push({
      key: rows.length - 8 + " more",
      cost_usd: rest.reduce((a, r) => a + r.cost_usd, 0),
      [unit]: rest.reduce((a, r) => a + r[unit], 0),
      input_tokens: rest.reduce((a, r) => a + (r.input_tokens || 0), 0),
      output_tokens: rest.reduce((a, r) => a + (r.output_tokens || 0), 0),
    });
  }
  const max = Math.max(...shown.map((r) => r.cost_usd)) || 1;
  box.replaceChildren(
    ...shown.map((r) => {
      const fill = el("div", { class: "bar-fill" });
      fill.style.width = (100 * r.cost_usd) / max + "%";
      const row = el("div", { class: "bar-row", tabindex: "0" },
        el("span", { class: "bar-name" }, r.key ?? "(none)"),
        el("div", { class: "bar-track" }, fill),
        el("span", { class: "bar-value" }, usd(r.cost_usd))
      );
      withTip(row, String(r.key ?? "(none)"), [
        usd(r.cost_usd) + " · " + count(r[unit]) + " " + unit,
        count(r.input_tokens) + " in · " + count(r.output_tokens) + " out tokens",
      ]);
      return row;
    })
  );
}

// --- runs table and run detail ---------------------------------------------

function renderRuns(runs) {
  $("runs-more").hidden = runs.length <= runLimit;
  runs = runs.slice(0, runLimit);
  $("runs-empty").hidden = runs.length > 0;
  $("table-runs").hidden = runs.length === 0;
  $("table-runs").tBodies[0].replaceChildren(
    ...runs.map((r) => {
      const tr = el("tr", { tabindex: "0", "aria-selected": String(r.id === openRun) },
        el("td", {}, statusBadge(r.status)),
        el("td", {}, r.chain),
        el("td", {}, when(r.started_at)),
        el("td", { class: "num" }, duration(r.duration_s)),
        el("td", { class: "num" }, count(r.input_tokens + r.output_tokens)),
        el("td", { class: "num" }, usd(r.cost_usd))
      );
      tr.addEventListener("click", () => showRun(r.id, true));
      tr.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); showRun(r.id, true); } });
      return tr;
    })
  );
}

async function showRun(id, scroll) {
  let run;
  try {
    const res = await fetch("/api/runs/" + encodeURIComponent(id), { cache: "no-store" });
    if (!res.ok) return;
    run = await res.json();
  } catch { return; }
  openRun = id;
  for (const tr of $("table-runs").tBodies[0].rows) tr.setAttribute("aria-selected", "false");

  const detail = $("detail");
  $("detail-title").textContent = run.chain;
  const meta = [when(run.started_at), duration(run.duration_s), count(run.input_tokens) + " in · " + count(run.output_tokens) + " out tokens", usd(run.cost_usd)];
  $("detail-meta").replaceChildren(statusBadge(run.status), " · " + meta.join(" · "));
  $("detail-error").hidden = !run.error;
  $("detail-error").textContent = run.error || "";

  $("table-steps").tBodies[0].replaceChildren(
    ...(run.steps.length ? run.steps.map((s) => {
      const name = el("td", {}, s.name);
      const status = el("td", {}, statusBadge(s.status));
      if (s.error) status.append(el("div", { class: "detail-meta" }, s.error));
      return el("tr", {}, el("td", {}, s.idx + 1), name, status, el("td", { class: "num" }, duration(s.duration_s)), el("td", { class: "num" }, count(s.input_tokens + s.output_tokens)), el("td", { class: "num" }, usd(s.cost_usd)));
    }) : [el("tr", {}, el("td", { colspan: "6", class: "empty" }, "No steps recorded."))])
  );
  $("table-calls").tBodies[0].replaceChildren(
    ...(run.calls.length ? run.calls.map((c) => {
      const flags = [c.stream ? "stream" : "", c.batch ? "batch" : ""].filter(Boolean).join(", ");
      const model = el("td", {}, c.model);
      if (flags) model.append(el("span", { class: "detail-meta" }, " (" + flags + ")"));
      const status = el("td", {}, statusBadge(c.status));
      if (c.error) status.append(el("div", { class: "detail-meta" }, c.error));
      return el("tr", {}, el("td", {}, c.step ?? "–"), model, status, el("td", { class: "num" }, duration(c.duration_s)), el("td", { class: "num" }, count(c.input_tokens) + " / " + count(c.output_tokens)), el("td", { class: "num" }, count(c.cache_read_tokens)), el("td", { class: "num" }, usd(c.cost_usd)));
    }) : [el("tr", {}, el("td", { colspan: "7", class: "empty" }, "No model calls in this run (nested runs list their own)."))])
  );
  $("detail-children-head").hidden = $("detail-children").hidden = !run.children.length;
  $("detail-children").replaceChildren(
    ...run.children.map((c) => {
      const link = el("button", { type: "button", class: "child-link" }, c.chain);
      link.addEventListener("click", () => showRun(c.id, true));
      return el("li", {}, link, " · ", statusBadge(c.status), " · " + duration(c.duration_s) + " · " + usd(c.cost_usd));
    })
  );
  detail.hidden = false;
  if (scroll) detail.scrollIntoView({ behavior: "smooth", block: "start" });
}

// --- wiring ----------------------------------------------------------------

function setDays(value) {
  days = value;
  runLimit = 25;
  for (const b of document.querySelectorAll(".filters button")) b.setAttribute("aria-pressed", String(Number(b.dataset.days) === days));
  try { localStorage.setItem("catena.days", String(days)); } catch { /* storage unavailable */ }
  refresh();
}

document.addEventListener("DOMContentLoaded", () => {
  try {
    const saved = localStorage.getItem("catena.days");
    if (saved !== null && document.querySelector(`.filters button[data-days="${Number(saved)}"]`)) days = Number(saved);
  } catch { /* storage unavailable */ }
  for (const b of document.querySelectorAll(".filters button")) {
    b.setAttribute("aria-pressed", String(Number(b.dataset.days) === days));
    b.addEventListener("click", () => setDays(Number(b.dataset.days)));
  }
  $("runs-more").addEventListener("click", () => { runLimit = Math.min(runLimit + 50, 999); refresh(); });
  $("detail-close").addEventListener("click", () => { $("detail").hidden = true; openRun = null; refresh(); });
  let resizeTimer;
  window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(refresh, 200); });
  setInterval(() => { if (!document.hidden) refresh(); }, REFRESH_MS);
  refresh();
});
