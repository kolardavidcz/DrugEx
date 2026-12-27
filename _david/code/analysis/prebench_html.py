"""Offline standalone interactive 3D HTML report generator for conformer pre-benchmarks.

Produces a zero-external-dependency HTML5 file (works offline in any browser without CDN
access) featuring:
- Interactive drag-to-rotate 3D ``K x C -> Z`` surface mesh (vertical axis switchable across
  Mode-1 Margin / Self-Recovery / Prior p90 / Chiral Shift / Walltime, plus Mode-2 ROC-AUC /
  EF1% / Max F1 when active/decoy enrichment data is present),
- Panel A held-out reference-bank curve comparing ``Butina Density``, ``Populated-Basin MaxMin``,
  and ``UFF-min`` (with the ``2 x 2`` conformer-symmetry geometry-mismatch matrix),
- Automated medicinal-chemistry & stereochemistry warnings plus copyable production RL commands.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from _david.code.rl.infra.provenance import atomic_write_text

_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>DrugEx 3D Conformer Calibration — Interactive 3D Grid</title>
<style>
  :root {
    --bg: #0f172a; --card: #1e293b; --border: #334155;
    --fg: #f1f5f9; --muted: #94a3b8; --primary: #38bdf8;
    --primary-fg: #0f172a; --warn-bg: rgba(245, 158, 11, 0.14);
    --warn-border: #f59e0b; --ok: #34d399; --err: #f87171;
  }
  body.light {
    --bg: #f8fafc; --card: #ffffff; --border: #cbd5e1;
    --fg: #0f172a; --muted: #475569; --primary: #0284c7;
    --primary-fg: #ffffff; --warn-bg: rgba(245, 158, 11, 0.12);
    --warn-border: #d97706; --ok: #059669; --err: #dc2626;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 18px 20px 32px; background: var(--bg); color: var(--fg);
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    font-size: 14px; line-height: 1.45;
  }
  .wrap { max-width: 1220px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px; }
  .header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; border-bottom: 1px solid var(--border); padding-bottom: 10px; }
  .title { font-size: 18px; font-weight: 700; letter-spacing: -0.01em; }
  .subtitle { font-size: 12px; color: var(--muted); font-family: ui-monospace, SFMono-Regular, monospace; }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  button, select {
    background: var(--card); color: var(--fg); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 10px; font-size: 12px; cursor: pointer;
  }
  button.active { background: var(--primary); color: var(--primary-fg); border-color: var(--primary); font-weight: 600; }
  .grid-main { display: grid; grid-template-columns: 1.35fr 1fr; gap: 14px; }
  @media (max-width: 920px) { .grid-main { grid-template-columns: 1fr; } }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 14px; display: flex; flex-direction: column; gap: 10px; min-width: 0;
  }
  .card-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; }
  .card-title { font-weight: 600; font-size: 13px; }
  .mono { font-family: ui-monospace, SFMono-Regular, monospace; font-variant-numeric: tabular-nums; }
  .canvas-box { position: relative; width: 100%; height: 420px; border-radius: 8px; overflow: hidden; border: 1px solid var(--border); background: rgba(0,0,0,0.08); }
  canvas { width: 100%; height: 100%; display: block; cursor: grab; }
  canvas:active { cursor: grabbing; }
  .hud-tl { position: absolute; top: 8px; left: 10px; font-size: 12px; color: var(--muted); pointer-events: none; }
  .hud-tr { position: absolute; top: 8px; right: 10px; display: flex; align-items: center; gap: 6px; font-size: 12px; color: var(--muted); pointer-events: none; }
  .ramp { display: inline-block; width: 72px; height: 9px; border-radius: 3px; background: linear-gradient(90deg, #3b82f6, #10b981, #f59e0b, #ef4444); }
  .readout { font-size: 12px; color: var(--muted); display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px; border-top: 1px solid var(--border); padding-top: 8px; }
  .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 8px; }
  .kpi { border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }
  .kpi-label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .kpi-val { font-size: 16px; font-weight: 700; margin-top: 2px; }
  .warn-box { border: 1px solid var(--warn-border); background: var(--warn-bg); border-radius: 8px; padding: 8px 10px; font-size: 12px; }
  .cmd-box { background: rgba(0,0,0,0.22); border: 1px solid var(--border); border-radius: 6px; padding: 8px 10px; font-size: 12px; overflow-x: auto; white-space: nowrap; }
  body.light .cmd-box { background: #f1f5f9; }
  .legend { display: flex; flex-wrap: wrap; gap: 12px; font-size: 12px; color: var(--muted); }
  .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 4px; vertical-align: -1px; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { padding: 5px 7px; border-bottom: 1px solid var(--border); text-align: right; }
  th:first-child, td:first-child { text-align: left; }
  th { color: var(--muted); font-weight: 600; }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div>
      <div class="title">DrugEx 3D Conformer Calibration Surface</div>
      <div class="subtitle" id="hdr-sub"></div>
    </div>
    <div class="controls">
      <div id="mol-tabs" class="controls"></div>
      <button id="theme-btn">Light / Dark</button>
    </div>
  </div>

  <div class="kpi-grid" id="kpi-grid"></div>

  <div class="grid-main">
    <div class="card">
      <div class="card-head">
        <span class="card-title">3D Calibration Surface (X: Candidate C · Y: Reference K · Z: Score)</span>
        <div class="controls">
          <select id="metric-sel"></select>
          <button id="pol-btn" class="mono">per_isomer</button>
          <button id="reset-btn">Reset View</button>
        </div>
      </div>
      <div class="canvas-box">
        <canvas id="grid3d"></canvas>
        <div class="hud-tl mono">Drag to orbit · Hover any (K, C) node</div>
        <div class="hud-tr mono"><span id="leg-min"></span><span class="ramp"></span><span id="leg-max"></span></div>
      </div>
      <div class="readout mono">
        <span id="hover-readout">Hover a vertex on the 3D surface</span>
        <span id="rec-badge"></span>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <span class="card-title">Panel A · Reference Bank Selection (Held-Out p10 Worst-Basin ComboT)</span>
        <span id="pa-note" class="mono subtitle"></span>
      </div>
      <div id="chart-a" style="width:100%"></div>
      <div class="legend">
        <span><span class="dot" style="background:#38bdf8"></span>Butina Density</span>
        <span><span class="dot" style="background:#34d399"></span>Populated-Basin MaxMin</span>
        <span><span class="dot" style="background:#f59e0b"></span>UFF-min vs ETKDG (mismatch)</span>
      </div>
      <div id="sym-box" style="margin-top:4px"></div>
      <div id="warn-container" style="display:flex;flex-direction:column;gap:6px"></div>
    </div>
  </div>

  <div class="card">
    <div class="card-head">
      <span class="card-title">Recommended Production RL Commands &amp; Rationale</span>
      <span id="rationale-txt" class="subtitle"></span>
    </div>
    <div class="cmd-box mono" id="cmd-local"></div>
    <div class="cmd-box mono" id="cmd-meta"></div>
  </div>
</div>

<script>
const PAYLOAD = __PAYLOAD_JSON__;

if (window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches) {
  document.body.classList.add('light');
}

const state = { idx: 0, metric: 'signal_to_decoy_margin', policy: 'per_isomer', yaw: -0.68, pitch: 0.48, hovered: null };
const canvas = document.getElementById('grid3d');
const ctx = canvas.getContext('2d');
let projected = [];

function metricCatalog(item) {
  const list = [
    { key: 'signal_to_decoy_margin', label: 'Z: Signal-to-Decoy Margin (Mode 1)' },
    { key: 'self_2d_i4_p25', label: 'Z: 2D Self-Recovery p25 (I=4)' },
    { key: 'prior_decoy_p90', label: 'Z: Prior p90 (RL Threshold)' },
    { key: 'chiral_shift_2_minus_0', label: 'Z: Chiral Shift Δ(2 - 0)' },
    { key: 'est_hours_100ep_ns5k_16c', label: 'Z: Est. 100ep Hours (ns=5k, 16c)' }
  ];
  if (item.mode2_enrichment_by_k && Object.keys(item.mode2_enrichment_by_k).length > 0) {
    list.unshift(
      { key: 'mode2_roc_auc', label: 'Z: Mode-2 ROC-AUC (Actives vs Decoys)' },
      { key: 'mode2_ef1', label: 'Z: Mode-2 EF1%' },
      { key: 'mode2_max_f1', label: 'Z: Mode-2 Max F1' }
    );
  }
  return list;
}

function getGridData(item) {
  const isMode2 = state.metric.startsWith('mode2_');
  const src = isMode2 ? item.mode2_enrichment_by_k : item.panel_b_candidate_vs_prior_by_k;
  const subKey = isMode2 ? state.metric.replace('mode2_', '') : state.metric;
  const kKeys = Object.keys(src).map(Number).sort((a, b) => a - b);
  const cAxis = src[String(kKeys[0])][state.policy].map(r => r.C);
  const Z = kKeys.map(k => src[String(k)][state.policy].map(r => Number(r[subKey] ?? 0)));
  const rows = kKeys.map(k => src[String(k)][state.policy]);
  return { kKeys, cAxis, Z, rows, isMode2 };
}

function rampColor(t, alpha = 0.85) {
  const stops = [[59,130,246],[16,185,129],[245,158,11],[239,68,68]];
  const s = Math.max(0, Math.min(1, t)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(s));
  const f = s - i;
  const r = Math.round(stops[i][0] + f * (stops[i+1][0] - stops[i][0]));
  const g = Math.round(stops[i][1] + f * (stops[i+1][1] - stops[i][1]));
  const b = Math.round(stops[i][2] + f * (stops[i+1][2] - stops[i][2]));
  return `rgba(${r},${g},${b},${alpha})`;
}

function project(x, y, z, w, h) {
  const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw);
  const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
  const rx = x * cy - y * sy;
  const ry = x * sy + y * cy;
  const py = ry * cp - z * sp;
  const pz = ry * sp + z * cp;
  const scale = (Math.min(w, h) * 0.72) / (3.85 + py);
  return { sx: w * 0.50 + rx * scale, sy: h * 0.56 - pz * scale, depth: py };
}

function draw3D() {
  const item = PAYLOAD[state.idx];
  const { kKeys, cAxis, Z, rows, isMode2 } = getGridData(item);
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(300, rect.width), h = Math.max(300, rect.height);
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const cs = getComputedStyle(document.body);
  const fg = cs.getPropertyValue('--fg').trim();
  const muted = cs.getPropertyValue('--muted').trim();
  const border = cs.getPropertyValue('--border').trim();
  const primary = cs.getPropertyValue('--primary').trim();

  let zMin = Infinity, zMax = -Infinity;
  for (const row of Z) for (const v of row) { zMin = Math.min(zMin, v); zMax = Math.max(zMax, v); }
  const span = Math.max(1e-4, zMax - zMin);
  const zLo = zMin - span * 0.12, zHi = zMax + span * 0.08;
  document.getElementById('leg-min').textContent = zMin.toFixed(2);
  document.getElementById('leg-max').textContent = zMax.toFixed(2);

  const nK = kKeys.length, nC = cAxis.length;
  const nx = (ci) => nC === 1 ? 0 : -1.15 + (ci / (nC - 1)) * 2.30;
  const ny = (ki) => nK === 1 ? 0 : -0.80 + (ki / (nK - 1)) * 1.60;
  const nz = (v) => -0.55 + ((v - zLo) / Math.max(1e-6, zHi - zLo)) * 1.35;

  ctx.strokeStyle = border; ctx.lineWidth = 1;
  for (let ci = 0; ci < nC; ci++) {
    const a = project(nx(ci), -0.80, -0.55, w, h), b = project(nx(ci), 0.80, -0.55, w, h);
    ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy); ctx.stroke();
  }
  for (let ki = 0; ki < nK; ki++) {
    const a = project(-1.15, ny(ki), -0.55, w, h), b = project(1.15, ny(ki), -0.55, w, h);
    ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy); ctx.stroke();
  }

  const za = project(-1.15, 0.80, -0.55, w, h), zb = project(-1.15, 0.80, 0.80, w, h);
  ctx.beginPath(); ctx.moveTo(za.sx, za.sy); ctx.lineTo(zb.sx, zb.sy); ctx.stroke();
  ctx.fillStyle = muted; ctx.font = '12px ui-monospace, SFMono-Regular, monospace';
  for (let t = 0; t <= 3; t++) {
    const zv = zLo + (t / 3) * (zHi - zLo);
    const pt = project(-1.24, 0.84, nz(zv), w, h);
    ctx.textAlign = 'right'; ctx.fillText(zv.toFixed(2), pt.sx, pt.sy + 4);
  }
  ctx.textAlign = 'center';
  for (let ci = 0; ci < nC; ci++) {
    const pt = project(nx(ci), -0.98, -0.55, w, h);
    ctx.fillText(`C${cAxis[ci]}`, pt.sx, pt.sy + 4);
  }
  for (let ki = 0; ki < nK; ki++) {
    const pt = project(1.32, ny(ki), -0.55, w, h);
    ctx.fillText(`K=${kKeys[ki]}`, pt.sx, pt.sy + 4);
  }

  const quads = [];
  for (let ki = 0; ki < nK - 1; ki++) {
    for (let ci = 0; ci < nC - 1; ci++) {
      const v00 = Z[ki][ci], v10 = Z[ki][ci+1], v11 = Z[ki+1][ci+1], v01 = Z[ki+1][ci];
      const p00 = project(nx(ci), ny(ki), nz(v00), w, h);
      const p10 = project(nx(ci+1), ny(ki), nz(v10), w, h);
      const p11 = project(nx(ci+1), ny(ki+1), nz(v11), w, h);
      const p01 = project(nx(ci), ny(ki+1), nz(v01), w, h);
      const avg = (v00 + v10 + v11 + v01) / 4;
      quads.push({ pts: [p00, p10, p11, p01], depth: (p00.depth + p10.depth + p11.depth + p01.depth) / 4, t: (avg - zMin) / span });
    }
  }
  quads.sort((a, b) => b.depth - a.depth);
  for (const q of quads) {
    ctx.beginPath(); ctx.moveTo(q.pts[0].sx, q.pts[0].sy);
    for (let i = 1; i < 4; i++) ctx.lineTo(q.pts[i].sx, q.pts[i].sy);
    ctx.closePath();
    ctx.fillStyle = rampColor(q.t, 0.72); ctx.fill();
    ctx.strokeStyle = 'rgba(255,255,255,0.22)'; ctx.lineWidth = 0.8; ctx.stroke();
  }

  const rec = item.recommendation;
  projected = [];
  for (let ki = 0; ki < nK; ki++) {
    for (let ci = 0; ci < nC; ci++) {
      const val = Z[ki][ci];
      const pTop = project(nx(ci), ny(ki), nz(val), w, h);
      const pBot = project(nx(ci), ny(ki), -0.55, w, h);
      projected.push({ ki, ci, k: kKeys[ki], c: cAxis[ci], val, row: rows[ki][ci], sx: pTop.sx, sy: pTop.sy, bx: pBot.sx, by: pBot.sy, depth: pTop.depth, t: (val - zMin) / span });
    }
  }
  projected.sort((a, b) => b.depth - a.depth);
  for (const n of projected) {
    const isRec = n.k === rec.reference_conformers && n.c === rec.max_conformers;
    const isHov = state.hovered && state.hovered.ki === n.ki && state.hovered.ci === n.ci;
    if (isRec || isHov) {
      ctx.beginPath(); ctx.setLineDash([3, 2]);
      ctx.moveTo(n.bx, n.by); ctx.lineTo(n.sx, n.sy);
      ctx.strokeStyle = isHov ? fg : primary; ctx.lineWidth = 1.6; ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.beginPath(); ctx.arc(n.sx, n.sy, isHov ? 6 : isRec ? 5.2 : 3.2, 0, Math.PI * 2);
    ctx.fillStyle = rampColor(n.t, 1.0); ctx.fill();
    if (isRec || isHov) { ctx.strokeStyle = fg; ctx.lineWidth = 2; ctx.stroke(); }
    if (isRec) {
      ctx.fillStyle = fg; ctx.font = 'bold 12px ui-monospace, SFMono-Regular, monospace';
      ctx.textAlign = 'center'; ctx.fillText(`★ K=${n.k},C=${n.c}`, n.sx, n.sy - 10);
    }
  }

  const target = state.hovered || projected.find(n => n.k === rec.reference_conformers && n.c === rec.max_conformers) || projected[0];
  if (target) {
    const r = target.row;
    const tag = state.hovered ? 'Hover' : '★ Rec';
    const txt = isMode2
      ? `${tag} (K=${target.k}, C=${target.c}) · ROC-AUC=${r.roc_auc.toFixed(3)} · EF1%=${r.ef1.toFixed(2)} · EF5%=${r.ef5.toFixed(2)} · MaxF1=${r.max_f1.toFixed(3)}`
      : `${tag} (K=${target.k}, C=${target.c}) · Margin=${r.signal_to_decoy_margin.toFixed(3)} · Self_p25=${r.self_2d_i4_p25.toFixed(3)} · Prior_p90=${r.prior_decoy_p90.toFixed(3)} · ChiralΔ=${r.chiral_shift_2_minus_0 >= 0 ? '+' : ''}${r.chiral_shift_2_minus_0.toFixed(3)} · 100ep=${r.est_hours_100ep_ns5k_16c.toFixed(1)}h`;
    document.getElementById('hover-readout').textContent = txt;
  }
  document.getElementById('rec-badge').textContent = `★ Rec: K=${rec.reference_conformers}, C=${rec.max_conformers}, I=${rec.max_isomers}`;
}

function renderPanelA(item) {
  const pa = item.panel_a_reference_self_recovery;
  const bd = pa.butina_density || [];
  const pm = pa.butina_populated_maxmin || pa.butina_maxmin_combo || [];
  const uf = pa.uff_min_rmsd || [];
  const ks = bd.map(r => r.K_requested);
  const W = 440, H = 205, pL = 38, pR = 12, pT = 12, pB = 26;
  const pW = W - pL - pR, pH = H - pT - pB;
  const yMin = 0.4, yMax = 1.9;
  const xp = (i) => ks.length <= 1 ? pL + pW / 2 : pL + (i / (ks.length - 1)) * pW;
  const yp = (v) => pT + (1 - (v - yMin) / (yMax - yMin)) * pH;
  const recK = item.recommendation.reference_conformers;

  let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;overflow:visible">`;
  for (let t = 0; t <= 5; t++) {
    const v = yMin + (t / 5) * (yMax - yMin), y = yp(v);
    svg += `<line x1="${pL}" y1="${y}" x2="${W-pR}" y2="${y}" stroke="var(--border)" stroke-width="1"/>`;
    svg += `<text x="${pL-6}" y="${y+4}" text-anchor="end" font-size="12" fill="var(--muted)">${v.toFixed(1)}</text>`;
  }
  ks.forEach((k, i) => {
    const x = xp(i);
    if (k === recK) svg += `<line x1="${x}" y1="${pT}" x2="${x}" y2="${H-pB}" stroke="var(--primary)" stroke-dasharray="3,3" stroke-width="1.4"/>`;
    svg += `<text x="${x}" y="${H-6}" text-anchor="middle" font-size="12" fill="var(--muted)">K=${k}</text>`;
  });
  const series = [
    { name: 'Butina Density', color: '#38bdf8', rows: bd },
    { name: 'Populated MaxMin', color: '#34d399', rows: pm },
    { name: 'UFF-min (mismatch)', color: '#f59e0b', rows: uf }
  ];
  for (const s of series) {
    if (!s.rows.length) continue;
    const pts = s.rows.map((r, i) => `${xp(i).toFixed(1)},${yp(r.holdout_p10_combo).toFixed(1)}`).join(' ');
    svg += `<polyline fill="none" stroke="${s.color}" stroke-width="2.2" points="${pts}"/>`;
    s.rows.forEach((r, i) => {
      svg += `<circle cx="${xp(i).toFixed(1)}" cy="${yp(r.holdout_p10_combo).toFixed(1)}" r="3.4" fill="${s.color}"><title>${s.name} K=${r.K_requested}: p10=${r.holdout_p10_combo.toFixed(3)}, mean=${r.holdout_mean_combo.toFixed(3)}, p90_RMSD=${r.holdout_p90_rmsd}Å</title></circle>`;
    });
  }
  svg += `</svg>`;
  document.getElementById('chart-a').innerHTML = svg;
  document.getElementById('pa-note').textContent = `RMSD_pred=${item.profile.rmsd_pred.toFixed(1)}Å · ${item.reference_bank_meta.n_butina_clusters} clusters`;

  const sym = item.conformer_symmetry_check;
  if (sym && sym.etkdg_to_uff_mean_rmsd !== undefined) {
    document.getElementById('sym-box').innerHTML = `
      <table>
        <thead><tr><th>2×2 Conformer Symmetry (K=${sym.k_checked})</th><th>vs ETKDG holdout</th><th>vs UFF-min holdout</th></tr></thead>
        <tbody class="mono">
          <tr><td>Butina Density (ETKDGv3)</td><td><strong>${sym.butina_vs_etkdg_mean.toFixed(3)}</strong> (p10 ${sym.butina_vs_etkdg_p10.toFixed(3)})</td><td>${sym.butina_vs_uff_mean.toFixed(3)} (p10 ${sym.butina_vs_uff_p10.toFixed(3)})</td></tr>
          <tr><td>UFF-min + RMSD</td><td>${sym.uff_vs_etkdg_mean.toFixed(3)} (p10 ${sym.uff_vs_etkdg_p10.toFixed(3)})</td><td><strong>${sym.uff_vs_uff_mean.toFixed(3)}</strong> (p10 ${sym.uff_vs_uff_p10.toFixed(3)})</td></tr>
        </tbody>
      </table>
      <div class="subtitle" style="margin-top:4px">ETKDG→UFF heavy-atom shift: mean ${sym.etkdg_to_uff_mean_rmsd.toFixed(2)}Å (max ${sym.etkdg_to_uff_max_rmsd.toFixed(2)}Å). Matched engines always outscore cross-engine pairs.</div>`;
  } else {
    document.getElementById('sym-box').innerHTML = '';
  }

  const wbox = document.getElementById('warn-container');
  wbox.innerHTML = (item.warnings || []).map(w => `<div class="warn-box">⚠ ${w}</div>`).join('') || `<div class="subtitle">No chemistry or sampling warnings triggered.</div>`;
}

function renderAll() {
  const item = PAYLOAD[state.idx];
  const p = item.profile, r = item.recommendation;
  document.getElementById('hdr-sub').textContent = `${p.name} · NHA=${p.n_heavy_atoms}, NR=${p.n_rotatable_bonds}, Chiral=${p.n_chiral_total} (2^n=${p.theoretical_max_stereoisomers}) · SMILES SHA256 ${p.smiles_sha256.slice(0,12)}`;

  const tabs = document.getElementById('mol-tabs');
  tabs.innerHTML = PAYLOAD.map((it, i) => `<button data-i="${i}" class="${i===state.idx?'active':''}">${it.profile.name}</button>`).join('');
  tabs.querySelectorAll('button').forEach(b => b.addEventListener('click', () => { state.idx = Number(b.dataset.i); state.hovered = null; rebuildMetrics(); renderAll(); }));

  document.getElementById('kpi-grid').innerHTML = [
    ['Recommended K', `K = ${r.reference_conformers}`, `Rc=${p.rmsd_pred.toFixed(1)}Å`],
    ['Recommended C', `C = ${r.max_conformers} / iso`, `I = ${r.max_isomers}`],
    ['Signal-to-Decoy Margin', `${r.evidence.signal_to_decoy_margin >= 0 ? '+' : ''}${Number(r.evidence.signal_to_decoy_margin).toFixed(3)}`, `Prior p90=${Number(r.evidence.prior_p90).toFixed(3)}`],
    ['Chiral Δ(2−0)', `${Number(r.evidence.chiral_shift_2_minus_0) >= 0 ? '+' : ''}${Number(r.evidence.chiral_shift_2_minus_0).toFixed(3)}`, r.equalize_stereo_confs ? 'equalized_total' : 'per_isomer'],
    ['Est. 100ep (ns=5k, 16c)', `${Number(r.evidence.est_hours_100ep_ns5k_16c).toFixed(1)} h`, `Profile: ${r.slug}`]
  ].map(([k, v, s]) => `<div class="kpi"><div class="kpi-label">${k}</div><div class="kpi-val mono">${v}</div><div class="subtitle">${s}</div></div>`).join('');

  document.getElementById('pol-btn').textContent = state.policy;
  document.getElementById('rationale-txt').textContent = `${r.k_rationale} · ${r.c_rationale}`;
  document.getElementById('cmd-local').textContent = `Local RL:      python -m _david.code.rl --profile ${r.slug} --tag ${r.slug}_prod`;
  document.getElementById('cmd-meta').textContent  = `MetaCentrum:   python -m _david.code.tools.metacentrum.submit submit --name ${r.slug}_prod --set reference_smiles='${p.canonical_smiles}' --set reference_conformers=${r.reference_conformers} --set max_conformers=${r.max_conformers} --set max_isomers=${r.max_isomers}`;

  renderPanelA(item);
  draw3D();
}

function rebuildMetrics() {
  const sel = document.getElementById('metric-sel');
  const cats = metricCatalog(PAYLOAD[state.idx]);
  if (!cats.some(c => c.key === state.metric)) state.metric = cats[0].key;
  sel.innerHTML = cats.map(c => `<option value="${c.key}" ${c.key===state.metric?'selected':''}>${c.label}</option>`).join('');
}

let dragging = false, lx = 0, ly = 0;
canvas.addEventListener('pointerdown', e => { dragging = true; lx = e.clientX; ly = e.clientY; canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener('pointerup', () => { dragging = false; });
canvas.addEventListener('pointermove', e => {
  if (dragging) {
    state.yaw += (e.clientX - lx) * 0.01;
    state.pitch = Math.max(0.08, Math.min(1.25, state.pitch + (e.clientY - ly) * 0.008));
    lx = e.clientX; ly = e.clientY; draw3D(); return;
  }
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  let best = null, bd = 18;
  for (const n of projected) { const d = Math.hypot(n.sx - mx, n.sy - my); if (d < bd) { bd = d; best = n; } }
  if ((best?.ki !== state.hovered?.ki) || (best?.ci !== state.hovered?.ci)) { state.hovered = best; draw3D(); }
});
canvas.addEventListener('pointerleave', () => { if (!dragging && state.hovered) { state.hovered = null; draw3D(); } });

document.getElementById('metric-sel').addEventListener('change', e => { state.metric = e.target.value; draw3D(); });
document.getElementById('pol-btn').addEventListener('click', () => { state.policy = state.policy === 'per_isomer' ? 'equalized_total' : 'per_isomer'; renderAll(); });
document.getElementById('reset-btn').addEventListener('click', () => { state.yaw = -0.68; state.pitch = 0.48; draw3D(); });
document.getElementById('theme-btn').addEventListener('click', () => { document.body.classList.toggle('light'); draw3D(); });
window.addEventListener('resize', draw3D);

rebuildMetrics();
renderAll();
</script>
</body>
</html>
"""


def write_3d_html_report(results: Sequence[dict[str, Any]], out_html: Path) -> Path:
    """Render a self-contained offline 3D surface HTML dashboard to ``out_html``."""
    safe_json = json.dumps(list(results), separators=(",", ":")).replace("</", "<\\/")
    html = _HTML_TEMPLATE.replace("__PAYLOAD_JSON__", safe_json)
    atomic_write_text(out_html, html)
    return out_html
