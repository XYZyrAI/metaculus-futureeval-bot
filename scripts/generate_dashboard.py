"""Generate self-contained dark-theme interactive HTML backtest dashboard.

Follows:
- Global Rule #11: Dark theme default (:root dark vars, NO prefers-color-scheme: light
  auto-override), explicit Light/Dark toggle in header persisted via localStorage
  wrapped in try/catch.
- Global Rule #15: Automatically runs Node syntax validation (JSON.parse on embedded
  data + new Function on every inline <script>) when Node is installed.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = ROOT / "reports" / "backtest_results.json"
OUT_HTML = ROOT / "reports" / "backtest_dashboard.html"

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>FutureEval Bot — Offline Backtest Dashboard</title>
<style>
  :root {
    --bg: #0b0f17;
    --bg-elev: #121826;
    --bg-card: #161e2e;
    --bg-input: #0e1420;
    --border: #263147;
    --text: #e6edf7;
    --text-muted: #93a3be;
    --accent: #38bdf8;
    --accent-2: #34d399;
    --warn: #fbbf24;
    --danger: #f87171;
    --purple: #a78bfa;
    --row-hover: #1c263b;
    --badge-bg: rgba(56, 189, 248, 0.14);
    --badge-good-bg: rgba(52, 211, 153, 0.14);
    --badge-warn-bg: rgba(251, 191, 36, 0.14);
    --badge-bad-bg: rgba(248, 113, 113, 0.14);
    --shadow: 0 8px 28px rgba(0, 0, 0, 0.35);
    --grid: #222c40;
  }
  :root[data-theme="light"] {
    --bg: #f4f6fb;
    --bg-elev: #ffffff;
    --bg-card: #ffffff;
    --bg-input: #f1f5f9;
    --border: #cbd5e1;
    --text: #0f172a;
    --text-muted: #475569;
    --accent: #0284c7;
    --accent-2: #059669;
    --warn: #d97706;
    --danger: #dc2626;
    --purple: #7c3aed;
    --row-hover: #f1f5f9;
    --badge-bg: rgba(2, 132, 199, 0.12);
    --badge-good-bg: rgba(5, 150, 105, 0.12);
    --badge-warn-bg: rgba(217, 119, 6, 0.12);
    --badge-bad-bg: rgba(220, 38, 38, 0.12);
    --shadow: 0 6px 20px rgba(15, 23, 42, 0.08);
    --grid: #e2e8f0;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }
  .wrap { max-width: 1360px; margin: 0 auto; padding: 20px 24px 48px; }
  header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    padding-bottom: 16px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 18px;
  }
  .title-block h1 { margin: 0; font-size: 22px; letter-spacing: -0.02em; }
  .subtitle { color: var(--text-muted); font-size: 13px; margin-top: 4px; }
  .header-actions { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    border: 1px solid var(--border);
    background: var(--bg-card);
  }
  .pill.good { color: var(--accent-2); background: var(--badge-good-bg); border-color: rgba(52,211,153,0.35); }
  .pill.info { color: var(--accent); background: var(--badge-bg); border-color: rgba(56,189,248,0.35); }
  .pill.warn { color: var(--warn); background: var(--badge-warn-bg); border-color: rgba(251,191,36,0.35); }
  .btn {
    cursor: pointer;
    border: 1px solid var(--border);
    background: var(--bg-card);
    color: var(--text);
    padding: 7px 12px;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 600;
  }
  .btn:hover { border-color: var(--accent); }
  .disclaimer {
    background: var(--bg-elev);
    border: 1px solid var(--border);
    border-left: 4px solid var(--warn);
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 12.5px;
    color: var(--text-muted);
    margin-bottom: 18px;
  }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 14px;
    margin-bottom: 20px;
  }
  .card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
    box-shadow: var(--shadow);
  }
  .kpi-label { font-size: 12px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .kpi-val { font-size: 26px; font-weight: 700; margin: 6px 0 4px; font-variant-numeric: tabular-nums; }
  .kpi-sub { font-size: 12px; color: var(--text-muted); font-variant-numeric: tabular-nums; }
  .delta-pos { color: var(--accent-2); font-weight: 600; }
  .delta-neg { color: var(--danger); font-weight: 600; }
  .section-title { font-size: 15px; font-weight: 700; margin: 0 0 12px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; margin-bottom: 20px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; }
  th { font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--text-muted); background: var(--bg-elev); position: sticky; top: 0; }
  td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
  tbody tr:hover { background: var(--row-hover); }
  .highlight-row { background: rgba(52, 211, 153, 0.07); }
  .controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 12px; }
  select, input[type="search"] {
    background: var(--bg-input);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 7px 10px;
    font-size: 13px;
  }
  input[type="search"] { min-width: 240px; flex: 1; max-width: 380px; }
  .table-scroll { overflow-x: auto; max-height: 460px; overflow-y: auto; border: 1px solid var(--border); border-radius: 8px; }
  .tag { display: inline-block; padding: 2px 7px; border-radius: 6px; font-size: 11px; font-weight: 600; background: var(--badge-bg); color: var(--accent); }
  .tag.binary { background: rgba(56,189,248,0.14); color: var(--accent); }
  .tag.numeric { background: rgba(167,139,250,0.16); color: var(--purple); }
  .tag.discrete { background: rgba(251,191,36,0.14); color: var(--warn); }
  .tag.multiple_choice { background: rgba(52,211,153,0.14); color: var(--accent-2); }
  .svg-box { width: 100%; height: auto; display: block; }
  .legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--text-muted); margin-top: 8px; }
  .legend span { display: inline-flex; align-items: center; gap: 6px; }
  .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
  .tabs { display: flex; gap: 6px; flex-wrap: wrap; }
  .tab { cursor: pointer; padding: 5px 10px; border-radius: 7px; border: 1px solid var(--border); background: var(--bg-input); color: var(--text-muted); font-size: 12px; font-weight: 600; }
  .tab.active { background: var(--accent); color: #06121f; border-color: var(--accent); }
  .footer-note { margin-top: 20px; font-size: 12px; color: var(--text-muted); text-align: center; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="title-block">
      <h1>FutureEval Bot — Offline Backtest Dashboard</h1>
      <div class="subtitle" id="meta-subtitle">Loading benchmark metadata...</div>
    </div>
    <div class="header-actions">
      <span class="pill good" id="offline-pill">OFFLINE • 0 API Calls • $0</span>
      <span class="pill info" id="split-pill">Train/Test Split</span>
      <button class="btn" id="theme-toggle" type="button">☀️ Light</button>
    </div>
  </header>

  <div class="disclaimer" id="disclaimer-box"></div>

  <div class="kpi-grid" id="kpi-grid"></div>

  <div class="card" style="margin-bottom:20px;">
    <div class="section-title">
      <span>Strategy Comparison Matrix</span>
      <div class="tabs" id="split-tabs">
        <button class="tab active" data-split="all" type="button">All Questions</button>
        <button class="tab" data-split="train" type="button">Train (24)</button>
        <button class="tab" data-split="test" type="button">Held-Out Test (24)</button>
      </div>
    </div>
    <div style="overflow-x:auto;">
      <table id="summary-table">
        <thead>
          <tr>
            <th>Strategy</th>
            <th class="num">Binary Baseline ↑</th>
            <th class="num">Binary Brier ↓</th>
            <th class="num">Binary LogLoss ↓</th>
            <th class="num">Binary ECE ↓</th>
            <th class="num">Numeric Log ↑</th>
            <th class="num">Numeric CRPS ↓</th>
            <th class="num">90% Cov (target .90)</th>
            <th class="num">MC Baseline ↑</th>
            <th class="num">MC Brier ↓</th>
            <th class="num">Overall Baseline ↑</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <div class="section-title"><span>Binary Calibration Reliability Diagram</span><span class="pill info">10-bin ECE check</span></div>
      <svg id="cal-svg" class="svg-box" viewBox="0 0 460 300" aria-label="Calibration Reliability Diagram"></svg>
      <div class="legend" id="cal-legend"></div>
    </div>
    <div class="card">
      <div class="section-title">
        <span>Sensitivity Sweep (Extremizing d × Shrinkage α)</span>
        <div class="tabs" id="sweep-tabs">
          <button class="tab active" data-sweep-split="test" type="button">Held-Out Test</button>
          <button class="tab" data-sweep-split="train" type="button">Train</button>
        </div>
      </div>
      <svg id="sweep-svg" class="svg-box" viewBox="0 0 460 300" aria-label="Sensitivity Sweep Chart"></svg>
      <div class="legend" id="sweep-legend"></div>
    </div>
  </div>

  <div class="card" style="margin-bottom:20px;">
    <div class="section-title"><span>Stress-Test Regimes (Binary + Numeric)</span><span class="pill warn">Robustness Verification</span></div>
    <div style="overflow-x:auto;">
      <table id="regime-table">
        <thead>
          <tr>
            <th>Regime</th>
            <th class="num">Raw LLM Baseline ↑</th>
            <th class="num">Naive Avg Baseline ↑</th>
            <th class="num">Upgraded Bot Baseline ↑</th>
            <th class="num">Gain vs Raw LLM</th>
            <th class="num">Gain vs Naive Avg</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <div class="section-title">
      <span>Per-Question Score Explorer</span>
      <span class="pill info" id="explorer-count">0 shown</span>
    </div>
    <div class="controls">
      <input type="search" id="search-input" placeholder="Search title, domain, or ID..." />
      <select id="type-filter">
        <option value="all">All Types</option>
        <option value="binary">Binary</option>
        <option value="numeric">Continuous Numeric</option>
        <option value="discrete">Discrete Numeric</option>
        <option value="multiple_choice">Multiple-Choice</option>
      </select>
      <select id="domain-filter">
        <option value="all">All Domains</option>
      </select>
      <select id="split-filter">
        <option value="all">All Splits</option>
        <option value="train">Train</option>
        <option value="test">Held-Out Test</option>
      </select>
      <select id="sort-select">
        <option value="gain_desc">Sort: Bot Gain vs Avg ↓</option>
        <option value="gain_asc">Sort: Bot Gain vs Avg ↑</option>
        <option value="id_asc">Sort: Question ID ↑</option>
        <option value="bot_score_desc">Sort: Bot Score ↓</option>
      </select>
    </div>
    <div class="table-scroll">
      <table id="explorer-table">
        <thead>
          <tr>
            <th>ID</th>
            <th>Type</th>
            <th>Domain</th>
            <th>Split</th>
            <th>Question</th>
            <th class="num">Outcome</th>
            <th class="num">Base</th>
            <th class="num">Raw LLM</th>
            <th class="num">Naive Avg</th>
            <th class="num">Upgraded Bot</th>
            <th class="num">Δ vs Avg</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <div class="footer-note">
    Generated by <code>scripts/generate_dashboard.py</code> • Offline fixtures only • Dark-mode default with explicit toggle (Global Rules #11 &amp; #15).
  </div>
</div>

<script id="backtest-data" type="application/json">__EMBEDDED_JSON__</script>
<script>
(function() {
  "use strict";
  const STORAGE_KEY = "futureeval_backtest_theme";
  const htmlEl = document.documentElement;
  const toggleBtn = document.getElementById("theme-toggle");

  function applyTheme(theme) {
    const mode = theme === "light" ? "light" : "dark";
    htmlEl.setAttribute("data-theme", mode);
    toggleBtn.textContent = mode === "dark" ? "☀️ Light" : "🌙 Dark";
  }

  let savedTheme = "dark";
  try {
    const stored = window.localStorage.getItem(STORAGE_KEY);
    if (stored === "light" || stored === "dark") savedTheme = stored;
  } catch (e) {
    savedTheme = "dark";
  }
  applyTheme(savedTheme);

  toggleBtn.addEventListener("click", function() {
    const next = htmlEl.getAttribute("data-theme") === "dark" ? "light" : "dark";
    applyTheme(next);
    try {
      window.localStorage.setItem(STORAGE_KEY, next);
    } catch (e) {}
  });

  const DATA = JSON.parse(document.getElementById("backtest-data").textContent);
  const STRATEGIES = [
    { key: "base_rate", label: "Base-Rate Only", color: "#94a3b8" },
    { key: "raw_single", label: "Single Raw LLM", color: "#f87171" },
    { key: "naive_avg", label: "Naive Simple Avg", color: "#fbbf24" },
    { key: "upgraded_bot", label: "Upgraded FutureEval Bot", color: "#34d399" }
  ];

  function fmt(v, d) {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    return Number(v).toFixed(d === undefined ? 2 : d);
  }
  function fmtSigned(v, d) {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    const n = Number(v);
    return (n >= 0 ? "+" : "") + n.toFixed(d === undefined ? 2 : d);
  }
  function esc(str) {
    return String(str).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  document.getElementById("meta-subtitle").textContent =
    DATA.dataset_name + " • " + DATA.counts.total + " Qs (" +
    DATA.counts.binary + " binary, " + DATA.counts.numeric + " numeric, " +
    DATA.counts.discrete + " discrete, " + DATA.counts.multiple_choice + " MC) • Generated " + DATA.generated_at;
  document.getElementById("split-pill").textContent =
    "Train " + DATA.counts.train + " / Test " + DATA.counts.test;
  document.getElementById("disclaimer-box").textContent =
    "Dataset note: " + DATA.disclaimer + " Network block status: " + (DATA.network_blocked ? "HARD-BLOCKED (verified)" : "unverified") + ".";

  function renderKPIs(splitKey) {
    const s = DATA.summaries[splitKey];
    const bot = s.upgraded_bot;
    const raw = s.raw_single;
    const avg = s.naive_avg;
    const base = s.base_rate;
    const cards = [
      {
        label: "Overall Baseline Score (Upgraded Bot)",
        val: fmtSigned(bot.overall_baseline_score, 2),
        sub: "vs Avg " + fmtSigned(avg.overall_baseline_score, 2) + " (" + fmtSigned(bot.overall_baseline_score - avg.overall_baseline_score, 2) + ") • vs Raw " + fmtSigned(raw.overall_baseline_score, 2),
        cls: bot.overall_baseline_score >= avg.overall_baseline_score ? "delta-pos" : "delta-neg"
      },
      {
        label: "Binary Brier Score (↓ lower better)",
        val: fmt(bot.binary_brier, 4),
        sub: "Raw " + fmt(raw.binary_brier, 4) + " • Avg " + fmt(avg.binary_brier, 4) + " • Base " + fmt(base.binary_brier, 4),
        cls: ""
      },
      {
        label: "Binary Calibration ECE (↓ lower better)",
        val: fmt(bot.binary_ece, 4),
        sub: "Raw " + fmt(raw.binary_ece, 4) + " • Avg " + fmt(avg.binary_ece, 4) + " • Base " + fmt(base.binary_ece, 4),
        cls: ""
      },
      {
        label: "Numeric + Discrete Log Score (↑)",
        val: fmtSigned(bot.num_disc_log_score, 2),
        sub: "90% cov " + fmt((bot.num_disc_cov90 || 0) * 100, 1) + "% (Raw " + fmt((raw.num_disc_cov90 || 0) * 100, 1) + "%) • CRPS " + fmt(bot.num_disc_crps, 4),
        cls: ""
      }
    ];
    document.getElementById("kpi-grid").innerHTML = cards.map(c =>
      '<div class="card"><div class="kpi-label">' + esc(c.label) + '</div>' +
      '<div class="kpi-val ' + c.cls + '">' + esc(c.val) + '</div>' +
      '<div class="kpi-sub">' + esc(c.sub) + '</div></div>'
    ).join("");
  }

  function renderSummaryTable(splitKey) {
    const s = DATA.summaries[splitKey];
    const tbody = document.querySelector("#summary-table tbody");
    tbody.innerHTML = STRATEGIES.map(st => {
      const m = s[st.key];
      const cls = st.key === "upgraded_bot" ? ' class="highlight-row"' : "";
      return '<tr' + cls + '>' +
        '<td><span class="dot" style="background:' + st.color + ';margin-right:6px;"></span><strong>' + esc(st.label) + '</strong></td>' +
        '<td class="num">' + fmtSigned(m.binary_baseline_score, 2) + '</td>' +
        '<td class="num">' + fmt(m.binary_brier, 4) + '</td>' +
        '<td class="num">' + fmt(m.binary_log_loss, 4) + '</td>' +
        '<td class="num">' + fmt(m.binary_ece, 4) + '</td>' +
        '<td class="num">' + fmtSigned(m.num_disc_log_score, 2) + '</td>' +
        '<td class="num">' + fmt(m.num_disc_crps, 4) + '</td>' +
        '<td class="num">' + fmt((m.num_disc_cov90 || 0) * 100, 1) + '%</td>' +
        '<td class="num">' + fmtSigned(m.mc_baseline_score, 2) + '</td>' +
        '<td class="num">' + fmt(m.mc_brier, 4) + '</td>' +
        '<td class="num"><strong>' + fmtSigned(m.overall_baseline_score, 2) + '</strong></td>' +
      '</tr>';
    }).join("");
  }

  function renderCalibrationSVG() {
    const svg = document.getElementById("cal-svg");
    const padL = 48, padR = 16, padT = 18, padB = 38;
    const W = 460 - padL - padR, H = 300 - padT - padB;
    const xOf = v => padL + v * W;
    const yOf = v => padT + (1 - v) * H;
    let out = "";
    for (let i = 0; i <= 5; i++) {
      const v = i / 5;
      const gx = xOf(v).toFixed(1), gy = yOf(v).toFixed(1);
      out += '<line x1="' + padL + '" y1="' + gy + '" x2="' + (padL + W) + '" y2="' + gy + '" stroke="var(--grid)" stroke-width="1"/>';
      out += '<line x1="' + gx + '" y1="' + padT + '" x2="' + gx + '" y2="' + (padT + H) + '" stroke="var(--grid)" stroke-width="1"/>';
      out += '<text x="' + (padL - 8) + '" y="' + (parseFloat(gy) + 4) + '" fill="var(--text-muted)" font-size="10" text-anchor="end">' + v.toFixed(1) + '</text>';
      out += '<text x="' + gx + '" y="' + (padT + H + 16) + '" fill="var(--text-muted)" font-size="10" text-anchor="middle">' + v.toFixed(1) + '</text>';
    }
    out += '<line x1="' + xOf(0) + '" y1="' + yOf(0) + '" x2="' + xOf(1) + '" y2="' + yOf(1) + '" stroke="var(--text-muted)" stroke-dasharray="5,4" stroke-width="1.2"/>';
    out += '<text x="' + (padL + W / 2) + '" y="294" fill="var(--text-muted)" font-size="11" text-anchor="middle">Predicted Probability</text>';
    out += '<text x="14" y="' + (padT + H / 2) + '" fill="var(--text-muted)" font-size="11" text-anchor="middle" transform="rotate(-90 14 ' + (padT + H / 2) + ')">Observed Rate</text>';

    ["raw_single", "naive_avg", "upgraded_bot"].forEach(key => {
      const st = STRATEGIES.find(s => s.key === key);
      const bins = DATA.calibration_curves[key] || [];
      const pts = bins.filter(b => b.count > 0);
      if (pts.length > 0) {
        const d = pts.map((b, i) => (i === 0 ? "M" : "L") + xOf(b.mean_pred).toFixed(1) + "," + yOf(b.obs_rate).toFixed(1)).join(" ");
        out += '<path d="' + d + '" fill="none" stroke="' + st.color + '" stroke-width="2.2"/>';
        pts.forEach(b => {
          const r = Math.min(7, 2.5 + Math.sqrt(b.count));
          out += '<circle cx="' + xOf(b.mean_pred).toFixed(1) + '" cy="' + yOf(b.obs_rate).toFixed(1) + '" r="' + r.toFixed(1) + '" fill="' + st.color + '" opacity="0.9"><title>' + esc(st.label) + ' bin [' + b.bin_low.toFixed(1) + '-' + b.bin_high.toFixed(1) + ']: n=' + b.count + ', pred=' + b.mean_pred.toFixed(2) + ', obs=' + b.obs_rate.toFixed(2) + '</title></circle>';
        });
      }
    });
    svg.innerHTML = out;
    document.getElementById("cal-legend").innerHTML =
      '<span><i class="dot" style="background:var(--text-muted);"></i>Perfect Diagonal</span>' +
      ["raw_single", "naive_avg", "upgraded_bot"].map(k => {
        const st = STRATEGIES.find(s => s.key === k);
        return '<span><i class="dot" style="background:' + st.color + ';"></i>' + esc(st.label) + '</span>';
      }).join("");
  }

  function renderSweepSVG(splitKey) {
    const svg = document.getElementById("sweep-svg");
    const sweep = DATA.sensitivity_sweep;
    const ds = sweep.d_values;
    const alphas = sweep.alpha_values;
    const colors = { "0.15": "#38bdf8", "0.25": "#34d399", "0.35": "#a78bfa", "0.45": "#fbbf24" };
    const scores = [];
    sweep.grid.forEach(r => scores.push(splitKey === "test" ? r.test_binary_baseline : r.train_binary_baseline));
    const minY = Math.floor(Math.min.apply(null, scores) - 2);
    const maxY = Math.ceil(Math.max.apply(null, scores) + 2);
    const padL = 50, padR = 16, padT = 18, padB = 38;
    const W = 460 - padL - padR, H = 300 - padT - padB;
    const xOf = idx => padL + (ds.length > 1 ? (idx / (ds.length - 1)) * W : W / 2);
    const yOf = val => padT + (1 - (val - minY) / Math.max(1e-6, maxY - minY)) * H;

    let out = "";
    for (let i = 0; i <= 4; i++) {
      const v = minY + (i / 4) * (maxY - minY);
      const gy = yOf(v).toFixed(1);
      out += '<line x1="' + padL + '" y1="' + gy + '" x2="' + (padL + W) + '" y2="' + gy + '" stroke="var(--grid)" stroke-width="1"/>';
      out += '<text x="' + (padL - 8) + '" y="' + (parseFloat(gy) + 4) + '" fill="var(--text-muted)" font-size="10" text-anchor="end">' + v.toFixed(1) + '</text>';
    }
    ds.forEach((d, idx) => {
      out += '<text x="' + xOf(idx).toFixed(1) + '" y="' + (padT + H + 16) + '" fill="var(--text-muted)" font-size="10" text-anchor="middle">' + d.toFixed(2) + '</text>';
    });
    out += '<text x="' + (padL + W / 2) + '" y="294" fill="var(--text-muted)" font-size="11" text-anchor="middle">Extremizing Factor d</text>';
    out += '<text x="14" y="' + (padT + H / 2) + '" fill="var(--text-muted)" font-size="11" text-anchor="middle" transform="rotate(-90 14 ' + (padT + H / 2) + ')">Binary Baseline Score</text>';

    alphas.forEach(a => {
      const rows = sweep.grid.filter(r => Math.abs(r.alpha - a) < 1e-6).sort((x, y) => x.d - y.d);
      const key = a.toFixed(2);
      const col = colors[key] || "#38bdf8";
      const dStr = rows.map((r, i) => {
        const val = splitKey === "test" ? r.test_binary_baseline : r.train_binary_baseline;
        return (i === 0 ? "M" : "L") + xOf(i).toFixed(1) + "," + yOf(val).toFixed(1);
      }).join(" ");
      out += '<path d="' + dStr + '" fill="none" stroke="' + col + '" stroke-width="2.1"/>';
      rows.forEach((r, i) => {
        const val = splitKey === "test" ? r.test_binary_baseline : r.train_binary_baseline;
        out += '<circle cx="' + xOf(i).toFixed(1) + '" cy="' + yOf(val).toFixed(1) + '" r="3.2" fill="' + col + '"><title>d=' + r.d + ', alpha=' + r.alpha + ': ' + val.toFixed(2) + '</title></circle>';
      });
    });
    svg.innerHTML = out;
    document.getElementById("sweep-legend").innerHTML = alphas.map(a => {
      const key = a.toFixed(2);
      return '<span><i class="dot" style="background:' + (colors[key] || "#38bdf8") + ';"></i>α = ' + key + '</span>';
    }).join("");
  }

  function renderRegimes() {
    const tbody = document.querySelector("#regime-table tbody");
    tbody.innerHTML = (DATA.regimes || []).map(r => {
      const gRaw = r.upgraded_bot_baseline - r.raw_single_baseline;
      const gAvg = r.upgraded_bot_baseline - r.naive_avg_baseline;
      return '<tr>' +
        '<td><strong>' + esc(r.label) + '</strong><div style="font-size:11.5px;color:var(--text-muted);">' + esc(r.description) + '</div></td>' +
        '<td class="num">' + fmtSigned(r.raw_single_baseline, 2) + '</td>' +
        '<td class="num">' + fmtSigned(r.naive_avg_baseline, 2) + '</td>' +
        '<td class="num"><strong>' + fmtSigned(r.upgraded_bot_baseline, 2) + '</strong></td>' +
        '<td class="num ' + (gRaw >= 0 ? "delta-pos" : "delta-neg") + '">' + fmtSigned(gRaw, 2) + '</td>' +
        '<td class="num ' + (gAvg >= 0 ? "delta-pos" : "delta-neg") + '">' + fmtSigned(gAvg, 2) + '</td>' +
      '</tr>';
    }).join("");
  }

  const domains = Array.from(new Set(DATA.per_question.map(q => q.domain))).sort();
  const domainSel = document.getElementById("domain-filter");
  domains.forEach(d => {
    const opt = document.createElement("option");
    opt.value = d;
    opt.textContent = d.charAt(0).toUpperCase() + d.slice(1);
    domainSel.appendChild(opt);
  });

  function renderExplorer() {
    const qText = document.getElementById("search-input").value.trim().toLowerCase();
    const qType = document.getElementById("type-filter").value;
    const dom = domainSel.value;
    const spl = document.getElementById("split-filter").value;
    const sortBy = document.getElementById("sort-select").value;

    let rows = DATA.per_question.filter(q => {
      if (qType !== "all" && q.type !== qType) return false;
      if (dom !== "all" && q.domain !== dom) return false;
      if (spl !== "all" && q.split !== spl) return false;
      if (qText && !(String(q.id).includes(qText) || q.title.toLowerCase().includes(qText) || q.domain.toLowerCase().includes(qText))) return false;
      return true;
    });

    rows.sort((a, b) => {
      const ga = a.scores.upgraded_bot - a.scores.naive_avg;
      const gb = b.scores.upgraded_bot - b.scores.naive_avg;
      if (sortBy === "gain_desc") return gb - ga;
      if (sortBy === "gain_asc") return ga - gb;
      if (sortBy === "bot_score_desc") return b.scores.upgraded_bot - a.scores.upgraded_bot;
      return a.id - b.id;
    });

    document.getElementById("explorer-count").textContent = rows.length + " / " + DATA.per_question.length + " shown";
    document.querySelector("#explorer-table tbody").innerHTML = rows.map(q => {
      const delta = q.scores.upgraded_bot - q.scores.naive_avg;
      return '<tr>' +
        '<td class="num">' + q.id + '</td>' +
        '<td><span class="tag ' + esc(q.type) + '">' + esc(q.type) + '</span></td>' +
        '<td>' + esc(q.domain) + '</td>' +
        '<td>' + esc(q.split) + '</td>' +
        '<td>' + esc(q.title) + '</td>' +
        '<td class="num">' + esc(q.outcome_label) + '</td>' +
        '<td class="num">' + fmtSigned(q.scores.base_rate, 2) + '</td>' +
        '<td class="num">' + fmtSigned(q.scores.raw_single, 2) + '</td>' +
        '<td class="num">' + fmtSigned(q.scores.naive_avg, 2) + '</td>' +
        '<td class="num"><strong>' + fmtSigned(q.scores.upgraded_bot, 2) + '</strong></td>' +
        '<td class="num ' + (delta >= 0 ? "delta-pos" : "delta-neg") + '">' + fmtSigned(delta, 2) + '</td>' +
      '</tr>';
    }).join("");
  }

  document.querySelectorAll("#split-tabs .tab").forEach(btn => {
    btn.addEventListener("click", function() {
      document.querySelectorAll("#split-tabs .tab").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      const spl = btn.getAttribute("data-split");
      renderKPIs(spl);
      renderSummaryTable(spl);
    });
  });

  document.querySelectorAll("#sweep-tabs .tab").forEach(btn => {
    btn.addEventListener("click", function() {
      document.querySelectorAll("#sweep-tabs .tab").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      renderSweepSVG(btn.getAttribute("data-sweep-split"));
    });
  });

  ["search-input", "type-filter", "domain-filter", "split-filter", "sort-select"].forEach(id => {
    document.getElementById(id).addEventListener("input", renderExplorer);
    document.getElementById(id).addEventListener("change", renderExplorer);
  });

  renderKPIs("all");
  renderSummaryTable("all");
  renderCalibrationSVG();
  renderSweepSVG("test");
  renderRegimes();
  renderExplorer();
})();
</script>
</body>
</html>
"""


def validate_html_with_node(html_path: Path) -> None:
    node = shutil.which("node")
    if not node:
        print("WARN: node not found; skipping JS validation")
        return
    html_text = html_path.read_text(encoding="utf-8")
    # Ensure dark theme default & no prefers-color-scheme: light auto override
    assert 'data-theme="dark"' in html_text, "Missing data-theme='dark' default"
    assert "prefers-color-scheme: light" not in html_text.lower(), "Forbidden prefers-color-scheme: light override"

    js_check = r"""
const fs = require("fs");
const html = fs.readFileSync(process.argv[1], "utf8");
const jsonMatch = html.match(/<script id="backtest-data" type="application\/json">([\s\S]*?)<\/script>/);
if (!jsonMatch) throw new Error("Missing embedded backtest-data JSON script");
const parsed = JSON.parse(jsonMatch[1]);
if (!parsed.summaries || !parsed.per_question) throw new Error("Invalid embedded JSON structure");
const scriptRe = /<script(?:\s+[^>]*)?>([\s\S]*?)<\/script>/g;
let count = 0;
let m;
while ((m = scriptRe.exec(html)) !== null) {
  const tag = m[0].slice(0, m[0].indexOf(">"));
  if (tag.includes("application/json")) continue;
  new Function(m[1]);
  count += 1;
}
if (count === 0) throw new Error("No executable inline scripts found");
console.log("NODE_HTML_OK scripts=" + count + " questions=" + parsed.per_question.length);
"""
    proc = subprocess.run([node, "-e", js_check, str(html_path)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"HTML JS validation failed:\n{proc.stderr}\n{proc.stdout}")
    print(proc.stdout.strip())


def generate_dashboard(results_path: Path = RESULTS_PATH, out_html: Path = OUT_HTML) -> Path:
    data = json.loads(results_path.read_text(encoding="utf-8"))
    # Escape closing script tags defensively
    embedded = json.dumps(data, separators=(",", ":")).replace("</script>", "<\\/script>")
    html = HTML_TEMPLATE.replace("__EMBEDDED_JSON__", embedded)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    validate_html_with_node(out_html)
    print(f"Wrote {out_html} ({out_html.stat().st_size} bytes)")
    return out_html


if __name__ == "__main__":
    if len(sys.argv) > 1:
        generate_dashboard(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else OUT_HTML)
    else:
        generate_dashboard()
