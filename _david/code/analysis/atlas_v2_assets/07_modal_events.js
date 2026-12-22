// ----------------------------------------------------------------------------- RUN MODAL
function sparkline(run) {
  const c = run.curve || {}, W = 560, H = 126, m = 32;
  const series = [['desired', c.desired, '#16a34a'], ['unique', c.unique, '#2563eb']];
  const n = Math.max(...series.map(([, a]) => (a || []).length), 1);
  const totalEpochs = run.epochs_run || c.epochs || n;
  const X = i => m + i / Math.max(n - 1, 1) * (W - m - 12);
  const Y = v => H - 24 - v * (H - 48);
  const epochToX = ep => m + Math.min(Math.max((ep - 1) / Math.max(totalEpochs - 1, 1), 0), 1) * (W - m - 12);

  let out = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto">`;

  // Horizontal grid lines
  [0, .5, 1].forEach(y => {
    out += `<line x1="${m}" y1="${Y(y)}" x2="${W-12}" y2="${Y(y)}" stroke="var(--border-subtle)"/>
    <text x="${m-6}" y="${Y(y)+4}" text-anchor="end" font-size="10" fill="var(--text-soft)">${y}</text>`;
  });

  // Series curves
  series.forEach(([, arr, color]) => {
    if (!arr || !arr.length) return;
    out += `<polyline points="${arr.map((v, i) => `${X(i)},${Y(v)}`).join(' ')}" fill="none" stroke="${color}" stroke-width="2"/>`;
  });

  // Series legend
  out += `<text x="${W-12}" y="14" text-anchor="end" font-size="10" font-weight="600" fill="#16a34a">● desired</text>`;
  out += `<text x="${W-68}" y="14" text-anchor="end" font-size="10" font-weight="600" fill="#2563eb">● unique</text>`;

  // Epoch stops and markers
  let bestEp = run.best_desired_epoch || c.best_desired_epoch;
  if (!bestEp && c.desired && c.desired.length) {
    let maxIdx = 0;
    for (let i = 1; i < c.desired.length; i++) {
      if (c.desired[i] > c.desired[maxIdx]) maxIdx = i;
    }
    bestEp = Math.round((maxIdx / (c.desired.length - 1 || 1)) * (totalEpochs - 1)) + 1;
  }
  let stopEp = run.stop_epoch || c.stop_epoch;
  if (!stopEp && run.state === 'complete') stopEp = totalEpochs;
  const gmeanEp = run.gmean_epoch || c.gmean_epoch;

  // Shaded patience window between bestEp and stopEp
  if (bestEp && stopEp && stopEp > bestEp && stopEp <= totalEpochs) {
    const xBest = epochToX(bestEp);
    const xStop = epochToX(stopEp);
    out += `<rect x="${xBest}" y="${Y(1)}" width="${Math.max(xStop - xBest, 0)}" height="${Y(0) - Y(1)}" fill="#16a34a" fill-opacity="0.06"/>`;
    if (xStop - xBest > 45) {
      out += `<text x="${(xBest + xStop) / 2}" y="${Y(0) - 4}" text-anchor="middle" font-size="7.5" fill="var(--text-soft)" font-style="italic">patience window</text>`;
    }
  }

  // 1. HERO HIGHLIGHT: Peak Desired Model (before patience runs out)
  if (bestEp && c.desired && c.desired.length) {
    const xBest = epochToX(bestEp);
    const bestIdx = Math.min(Math.max(0, Math.round((bestEp - 1) / Math.max(totalEpochs - 1, 1) * (c.desired.length - 1))), c.desired.length - 1);
    const bestVal = c.desired[bestIdx];

    // Solid prominent vertical marker line for peak desired
    out += `<line x1="${xBest}" y1="16" x2="${xBest}" y2="${H-24}" stroke="#16a34a" stroke-width="2" stroke-dasharray="3,2"/>`;

    // Glow halo and marker dot on desired curve
    out += `<circle cx="${xBest}" cy="${Y(bestVal)}" r="8" fill="#16a34a" fill-opacity="0.25"/>`;
    out += `<circle cx="${xBest}" cy="${Y(bestVal)}" r="4.5" fill="#16a34a" stroke="#ffffff" stroke-width="2"/>`;

    // Top hero badge
    const badgeW = 142, badgeH = 16;
    const badgeX = Math.min(Math.max(xBest, m + badgeW / 2), W - 120 - badgeW / 2);
    out += `<g transform="translate(${badgeX}, 13)">
      <rect x="${-badgeW/2}" y="${-badgeH/2}" width="${badgeW}" height="${badgeH}" rx="3" fill="#16a34a"/>
      <text x="0" y="3.5" text-anchor="middle" font-size="9" font-weight="700" fill="#ffffff">★ peak desired (ep ${bestEp})</text>
    </g>`;
  }

  // 2. Patience Runs Out Marker
  if (stopEp && stopEp > bestEp && c.desired && c.desired.length) {
    const xStop = epochToX(stopEp);
    const stopIdx = Math.min(Math.max(0, Math.round((stopEp - 1) / Math.max(totalEpochs - 1, 1) * (c.desired.length - 1))), c.desired.length - 1);
    const stopVal = c.desired[stopIdx];

    // Vertical dashed marker line for patience runs out
    out += `<line x1="${xStop}" y1="20" x2="${xStop}" y2="${H-24}" stroke="#ea580c" stroke-width="1.5" stroke-dasharray="2,2"/>`;
    out += `<circle cx="${xStop}" cy="${Y(stopVal)}" r="3.5" fill="#ea580c" stroke="#ffffff" stroke-width="1.5"/>`;
    const stopAnchor = xStop > W - 115 ? 'end' : (xStop < m + 95 ? 'start' : 'middle');
    const stopTxtX = stopAnchor === 'end' ? Math.min(xStop - 4, W - 14) : (stopAnchor === 'start' ? Math.max(xStop + 4, m + 4) : xStop);
    out += `<text x="${stopTxtX}" y="${H-28}" text-anchor="${stopAnchor}" font-size="8" font-weight="600" fill="#ea580c">patience ran out (ep ${stopEp})</text>`;
  }

  // 3. Gmean marker (shows why gmean was late)
  if (gmeanEp && gmeanEp > (stopEp || bestEp)) {
    const xGm = epochToX(gmeanEp);
    out += `<line x1="${xGm}" y1="20" x2="${xGm}" y2="${H-24}" stroke="#94a3b8" stroke-width="1" stroke-dasharray="2,2"/>`;
    out += `<text x="${xGm - 3}" y="24" text-anchor="end" font-size="7.5" fill="#64748b">gmean (ep ${gmeanEp})</text>`;
  }

  // Epoch numbers at bottom axis
  out += `<text x="${m}" y="${H-6}" text-anchor="start" font-size="9" fill="var(--text-soft)">ep 1</text>`;
  out += `<text x="${W-12}" y="${H-6}" text-anchor="end" font-size="9" fill="var(--text-soft)">ep ${totalEpochs}</text>`;
  out += `<text x="${W/2}" y="${H-6}" text-anchor="middle" font-size="10" font-weight="600" fill="var(--text-soft)">training epochs trajectory</text></svg>`;
  return out;
}

function spacePlot(run) {
  const t = ((run.diversity || {}).thumb);
  if (!t || !t.stop || !t.prior) return '';
  const W = 560, H = 250, m = 34;
  const allX = [...t.stop.x, ...t.prior.x];
  const allY = [...t.stop.y, ...t.prior.y];
  let refX = null, refY = null;
  if (t.ref && typeof t.ref.x === 'number' && typeof t.ref.y === 'number') {
    refX = t.ref.x; refY = t.ref.y;
  }
  if (refX != null) { allX.push(refX); allY.push(refY); }

  const pts = [...allX, ...allY].filter(v => typeof v === 'number');
  if (pts.length < 4) return '';
  let x0 = Math.min(...allX), x1 = Math.max(...allX);
  let y0 = Math.min(...allY), y1 = Math.max(...allY);
  const pad = s => (s < 0.05 ? 0.05 : s) * 0.06; x0 -= pad(x1-x0); x1 += pad(x1-x0); y0 -= pad(y1-y0); y1 += pad(y1-y0);
  const X = v => m + (v - x0) / (x1 - x0) * (W - m - 12);
  const Y = v => H - 26 - (v - y0) / (y1 - y0) * (H - 40);
  let out = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto">`;
  out += `<rect x="${m}" y="10" width="${W-m-12}" height="${H-36}" fill="none" stroke="var(--border-subtle)"/>`;
  const isTsne = Boolean(t.method && String(t.method).toLowerCase().includes('t-sne'));
  const ax1Lbl = isTsne ? 't-SNE 1' : 'PC1';
  const ax2Lbl = isTsne ? 't-SNE 2' : 'PC2';
  const r = 1.6;
  for (let i = 0; i < t.prior.x.length; i++) {
    const px = t.prior.x[i], py = t.prior.y[i];
    out += `<circle cx="${X(px)}" cy="${Y(py)}" r="${r}" fill="var(--text-soft)" opacity="0.30"><title>Prior sample (${ax1Lbl}: ${num(px)}, ${ax2Lbl}: ${num(py)})</title></circle>`;
  }
  for (let i = 0; i < t.stop.x.length; i++) {
    const sx = t.stop.x[i], sy = t.stop.y[i], isDes = Boolean(t.stop.desired[i]);
    out += `<circle cx="${X(sx)}" cy="${Y(sy)}" r="${r+0.4}" fill="${isDes ? '#16a34a' : '#dc2626'}" opacity="${isDes ? 0.65 : 0.35}"><title>Stop policy sample (${isDes ? 'DESIRED ★' : 'not desired'})\n${ax1Lbl}: ${num(sx)}, ${ax2Lbl}: ${num(sy)}</title></circle>`;
  }

  // Plot Reference Molecule (EGCG)
  if (refX != null && refY != null) {
    const rx = X(refX), ry = Y(refY);
    out += `<g style="cursor:pointer;">
      <circle cx="${rx}" cy="${ry}" r="9" fill="rgba(245,158,11,0.2)" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="2 2"/>
      <polygon points="${rx},${ry-7} ${rx+6},${ry+5} ${rx-6},${ry+5}" fill="#f59e0b" stroke="#b45309" stroke-width="1.2"/>
      <text x="${rx+10}" y="${ry+3}" font-size=\"10.5\" font-weight="800" fill="#b45309">EGCG (ref)</text>
      <title>Target Reference: EGCG\n(${ax1Lbl}: ${num(refX)}, ${ax2Lbl}: ${num(refY)})</title>
    </g>`;
  }

  const footerLbl = isTsne
    ? `${t.method || 't-SNE (ECFP4 Tanimoto)'}${t.perplexity ? ` · perp=${t.perplexity}` : ''}`
    : `PC1 (${num((t.explained||[0])[0]*100,1)}% var)`;
  out += `<text x="${(m+W-12)/2}" y="${H-10}" text-anchor="middle" font-size="10" fill="var(--text-soft)">${footerLbl}</text>
    <circle cx="${m+14}" cy="16" r="3" fill="var(--text-soft)" opacity="0.5"/><text x="${m+20}" y="19" font-size="10" fill="var(--text-soft)">prior</text>
    <circle cx="${m+62}" cy="16" r="3" fill="#16a34a"/><text x="${m+68}" y="19" font-size="10" fill="#16a34a">policy·desired</text>
    <circle cx="${m+152}" cy="16" r="3" fill="#dc2626"/><text x="${m+158}" y="19" font-size="10" fill="#dc2626">policy·not</text>
    <polygon points="${m+226},12 ${m+231},20 ${m+221},20" fill="#f59e0b"/><text x="${m+235}" y="19" font-size="10" font-weight="700" fill="#b45309">reference (EGCG)</text>
  </svg>`;
  return out;
}

function diversityBlock(run) {
  const d = run.diversity;
  if (!d) return `<h3>Chemical diversity</h3><p class="dim">no cached profile yet</p>`;
  const s = (d.arms || {}).stop || {}, p = (d.arms || {}).prior || {};
  const fmt = v => v == null ? '—' : num(v);
  return `
    <h3>Chemical diversity <small class="dim">stop arm vs prior, unique valid molecules</small></h3>
    <div class="kv">
      <div><span>#Butina desired (Tc≥0.40)</span><b>${s.butina_desired != null ? Math.round(s.butina_desired).toLocaleString() : '—'} <small>(prior ${p.butina_desired != null ? Math.round(p.butina_desired).toLocaleString() : '—'})</small></b></div>
      <div><span>#Butina all (Tc≥0.40)</span><b>${s.butina_all != null ? Math.round(s.butina_all).toLocaleString() : '—'} <small>(prior ${p.butina_all != null ? Math.round(p.butina_all).toLocaleString() : '—'})</small></b></div>
      <div><span>#Butina Unf@0.30</span><b>${s.butina_unfolded_desired != null ? Math.round(s.butina_unfolded_desired).toLocaleString() : '—'} <small>(prior ${p.butina_unfolded_desired != null ? Math.round(p.butina_unfolded_desired).toLocaleString() : '—'})</small></b></div>
      <div><span>#Scaf-Butina@0.40</span><b>${s.scaffold_butina_desired != null ? Math.round(s.scaffold_butina_desired).toLocaleString() : '—'} <small>(prior ${p.scaffold_butina_desired != null ? Math.round(p.scaffold_butina_desired).toLocaleString() : '—'})</small></b></div>
      <div><span>#CSK desired (generic)</span><b>${s.csk_desired != null ? Math.round(s.csk_desired).toLocaleString() : '—'} <small>(prior ${p.csk_desired != null ? Math.round(p.csk_desired).toLocaleString() : '—'})</small></b></div>
      <div><span>SED MURCKO / CSK (Fil 2026)</span><b>${fmt(s.sed_murcko)} / ${fmt(s.sed_csk)} <small>(prior ${fmt(p.sed_murcko)} / ${fmt(p.sed_csk)})</small></b></div>
      <div><span>SED Desired MURCKO / CSK</span><b>${fmt(s.sed_murcko_desired)} / ${fmt(s.sed_csk_desired)} <small>(prior ${fmt(p.sed_murcko_desired)} / ${fmt(p.sed_csk_desired)})</small></b></div>
      <div><span>effective molecules</span><b>${s.effective_molecules != null ? Math.round(s.effective_molecules).toLocaleString() : '—'} <small>(prior ${p.effective_molecules != null ? Math.round(p.effective_molecules).toLocaleString() : '—'})</small></b></div>
      <div><span>effective scaffolds</span><b>${s.effective_scaffolds != null ? Math.round(s.effective_scaffolds).toLocaleString() : '—'} <small>(prior ${p.effective_scaffolds != null ? Math.round(p.effective_scaffolds).toLocaleString() : '—'})</small></b></div>
      <div><span>scaffold entropy ratio</span><b>${fmt(s.scaffold_entropy_ratio)} <small>(prior ${fmt(p.scaffold_entropy_ratio)})</small></b></div>
    </div>
    ${d.thumb ? `<div class="space-plot">${spacePlot(run)}</div>` : ''}`;
}

function showRunModalById(runId) {
  const r = DATA.runs.find(x => x.run_id === runId);
  if (r) showRunModal(r);
}

function showRunModal(r) {
  const s = r.arms.stop || {}, p = r.arms.prior || {}, b = r.arms.best || {}, g = r.arms.gmean || {};
  const mc = MEDCHEM(r), c3 = COMMON3D(r);
  const desiredMols = (r.best_desired && r.best_desired.length) ? r.best_desired : (r.lead ? [r.lead] : []);
  const scafs = r.scaffolds_top || [];

  const propSummaryHtml = (mc.n_desired_unique > 0 || c3.common_rocs_mean != null) ? `
    <h3>Desired Pool Properties &amp; Common 3D Summary</h3>
    <div class="kv">
      ${mc.n_desired_unique ? `<div><span>Unique Desired</span><b>${mc.n_desired_unique.toLocaleString()}</b></div>` : ''}
      <div><span>Med QED / SA</span><b>${num(mc.qed_median, 2)} / ${num(mc.sa_median, 2)}</b></div>
      ${c3.common_rocs_mean != null ? `<div><span>Common 3D ROCS</span><b>${num(c3.common_rocs_mean, 3)} <small>(gap ${c3.rocs_inflation_gap >= 0 ? '+' : ''}${num(c3.rocs_inflation_gap, 3)})</small></b></div>` : ''}
    </div>` : '';

  const renderModalScafs = mode => {
    const list = scafs.slice();
    if (mode === 'populated') list.sort((a, b) => (b.n_hits - a.n_hits) || (b.best_rocs - a.best_rocs));
    else list.sort((a, b) => (b.best_rocs - a.best_rocs) || (b.n_hits - a.n_hits));
    return list.length
      ? `<div class="scaf-grid">${list.map((sc, i) => renderScaffoldCard(sc, i)).join('')}</div>`
      : '<p class="dim">No ≥2-ring scaffolds recorded.</p>';
  };

  $('modal').innerHTML = `
    <div class="modal-header-row">
      <h1 id="modal-title">${esc(r.run_id)}</h1>
      <button type="button" class="close" id="modal-close" aria-label="Close modal">✕</button>
    </div>
    <div style="margin:4px 0 10px;display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
      <span class="verdict-pill vp-${r.verdict}">${esc(r.verdict)}</span>
      ${r.frontier ? '<span class="star">★ frontier</span>' : ''}
      ${r.rank && r.rank <= 5 ? `<span class="medal m${r.rank}">#${r.rank} in family</span>` : ''}
      ${Object.entries(r.criteriaRanks || {}).filter(([ck, rk]) => ck !== state.rankCriterion && rk <= 5).map(([ck, rk]) => `<span class="crit-rank-pill">${esc((RANK_CRITERIA[ck] || {}).label || ck)} #${rk}</span>`).join('')}
      <span class="run-tag">${esc(r.repo)} · state ${esc(r.state)} · ${r.epochs_run ?? '—'} epochs · ${num(r.hours,1)} h</span>
      <button type="button" class="btn sm" onclick="$('run-dialog').close();compareRun('${esc(r.run_id)}')" style="margin-left:auto;">Compare in Comparator</button>
    </div>

    <h3>Why this verdict</h3>
    <ul>${(r.reasons && r.reasons.length ? r.reasons : ['no reasons recorded']).map(esc).map(x => `<li>${x}</li>`).join('')}</ul>

    <h3>Configuration</h3>
    <div class="kv">
      ${Object.entries(r.factors || {}).map(([k, v]) => `<div><span>${esc(k)}</span><b>${esc(v)}</b></div>`).join('')}
      <div><span>ROCS C:S weights</span><b>${esc(_csRatio(r))}</b></div>
      <div><span>Shape Tversky (α, β)</span><b>(${Number((r.axes||{}).rocs_shape_alpha ?? 1)}, ${Number((r.axes||{}).rocs_shape_beta ?? 1)})</b></div>
      <div><span>Colour Tversky (α, β)</span><b>(${Number((r.axes||{}).rocs_color_alpha ?? 1)}, ${Number((r.axes||{}).rocs_color_beta ?? 1)})</b></div>
    </div>

    ${propSummaryHtml}

    <h3>Evaluation Arms (Judged on Live Policy Stop Arm)</h3>
    <div class="scroll">
      <table class="data" style="margin-top:4px;">
        <thead><tr><th>Arm</th><th>Role &amp; Model Checkpoint</th><th>Desired Ratio</th><th>Unique Ratio</th><th>Valid Ratio</th><th>ROCS Med</th><th>HAC Med</th></tr></thead>
        <tbody>
          <tr style="background:rgba(22,163,74,0.06);font-weight:600;">
            <td><b>stop arm ★</b></td>
            <td><b>Live policy model at stop (primary decision metric)</b></td>
            <td><b>${num(s.desired_ratio)}</b></td>
            <td><b>${num(s.unique_ratio)}</b></td>
            <td>${num(s.valid_ratio)}</td>
            <td>${num(s.rocs_median)}</td>
            <td>${num((r.chemistry.stop||{}).hac_median,0)}</td>
          </tr>
          <tr>
            <td><b>prior</b></td>
            <td>Frozen initial generator distribution</td>
            <td>${num(p.desired_ratio)}</td>
            <td>${num(p.unique_ratio)}</td>
            <td>${num(p.valid_ratio)}</td>
            <td>${num(p.rocs_median)}</td>
            <td>${num((r.chemistry.prior||{}).hac_median,0)}</td>
          </tr>
          <tr>
            <td><b>best desired</b></td>
            <td>Peak desired_ratio checkpoint</td>
            <td>${num(b.desired_ratio)}</td>
            <td>${num(b.unique_ratio)}</td>
            <td>${num(b.valid_ratio)}</td>
            <td>${num(b.rocs_median)}</td>
            <td>—</td>
          </tr>
          <tr style="opacity:0.65;">
            <td><b>gmean (legacy)</b></td>
            <td>Geometric mean checkpoint (deprecated / too late)</td>
            <td>${num(g.desired_ratio)}</td>
            <td>${num(g.unique_ratio)}</td>
            <td>${num(g.valid_ratio)}</td>
            <td>${num(g.rocs_median)}</td>
            <td>—</td>
          </tr>
        </tbody>
      </table>
    </div>

    ${diversityBlock(r)}

    <h3>Training curve</h3>${sparkline(r)}

    ${desiredMols.length ? `
      <div style="margin-top:18px;">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;flex-wrap:wrap;gap:6px;">
          <h3 style="margin:0;">Top Diverse Desired Leads (${desiredMols.length})</h3>
          <div style="display:flex;gap:6px;">
            <button type="button" class="btn sm" onclick="copyAllSmiles('${esc(r.run_id)}')">📋 Copy SMILES</button>
            <button type="button" class="btn sm" onclick="downloadSmilesTsv('${esc(r.run_id)}')">⬇ Leads TSV</button>
          </div>
        </div>
        <div class="mols">${desiredMols.map((m, idx) => renderLeadCard(m, idx)).join('')}</div>
      </div>` : ''}

    ${scafs.length ? `
      <div style="display:flex;justify-content:space-between;align-items:center;margin-top:20px;margin-bottom:8px;flex-wrap:wrap;gap:8px;">
        <h3 style="margin:0;">Top ≥2-Ring Scaffolds <small style="font-weight:normal;color:var(--text-muted);">(${scafs.length} distinct Murcko cores · Tc &lt; 0.40)</small></h3>
        <div style="display:flex;gap:4px;" id="modal-scaf-toggles">
          <button type="button" class="btn sm active" data-smode="rocs">Best ROCS</button>
          <button type="button" class="btn sm" data-smode="populated">Most Populated</button>
        </div>
      </div>
      <div id="modal-scaf-list">${renderModalScafs('rocs')}</div>` : ''}

    ${r.repeats && r.repeats.length ? `<h3>What it collapsed onto (${r.repeats.length} modes)</h3>
      <div class="mols">${r.repeats.map(m => `
        <div class="mol">${MOL_SVG(m)}
          <div class="meta"><b>${m.count}× per ${s.n || r.n_expected || 5000}</b> · ROCS ${num(m.rocs)}<br>${esc(m.smiles)}</div>
        </div>`).join('')}</div>` : ''}

    ${r.missing && r.missing.length ? `<h3>Incomplete Arms</h3>
      <div class="kv"><div><span>missing</span><b>${esc(r.missing.join(', '))}</b></div></div>
      <p style="margin-top:8px"><code class="code-block">python -m _david.code.tools.score_arms ${esc(r.run_id)}</code></p>` : ''}
  `;

  bindAccessibleTabs($('modal-lead-tabs'));
  const scafToggles = $('modal-scaf-toggles');
  if (scafToggles) {
    scafToggles.querySelectorAll('button').forEach(btn => {
      btn.onclick = () => {
        scafToggles.querySelectorAll('button').forEach(x => x.classList.remove('active'));
        btn.classList.add('active');
        $('modal-scaf-list').innerHTML = renderModalScafs(btn.dataset.smode);
      };
    });
  }

  const dlg = $('run-dialog');
  $('modal-close').onclick = () => dlg.close();
  if (!dlg.open) dlg.showModal();
  $('modal').scrollTop = 0;
}

// ----------------------------------------------------------------------------- EVENTS & EXPORTS
function setupEvents() {
  // Tree Floor Presets
  const applyTreePreset = (btnId, order) => {
    state.layerOrder = order;
    state.activeLayers = new Set(order);
    document.querySelectorAll('.tree-preset-btn').forEach(b => b.classList.toggle('active', b.id === btnId));
    renderFloorControls();
    renderTree({ center: true });
  };
  $('btn-preset-exploration').onclick = () => applyTreePreset('btn-preset-exploration', ['epsilon', 'n_samples', 'reward', 'budget', 'geometry', 'color', 'shape_color', 'dissim']);
  $('btn-preset-reward').onclick = () => applyTreePreset('btn-preset-reward', ['reward', 'n_samples', 'budget', 'geometry', 'epsilon', 'color', 'shape_color', 'dissim']);
  $('btn-preset-geometry').onclick = () => applyTreePreset('btn-preset-geometry', ['geometry', 'n_samples', 'budget', 'reward', 'epsilon', 'color', 'shape_color', 'dissim']);
  $('btn-preset-budget').onclick = () => applyTreePreset('btn-preset-budget', ['budget', 'n_samples', 'geometry', 'reward', 'epsilon', 'color', 'shape_color', 'dissim']);
  if ($('btn-preset-color')) {
    $('btn-preset-color').onclick = () => applyTreePreset('btn-preset-color', ['color', 'shape_color', 'n_samples', 'reward', 'geometry', 'epsilon', 'budget', 'dissim']);
  }
  if ($('btn-preset-dissim')) {
    $('btn-preset-dissim').onclick = () => applyTreePreset('btn-preset-dissim', ['dissim', 'n_samples', 'reward', 'epsilon', 'geometry', 'budget', 'color', 'shape_color']);
  }

  // Orientation
  $('btn-lr').onclick = () => { state.layout = 'lr'; renderTree({ center: true }); };
  $('btn-td').onclick = () => { state.layout = 'td'; renderTree({ center: true }); };

  // Zoom
  $('btn-zoom-in').onclick = () => { state.zoom = Math.min(2.5, state.zoom * 1.2); applyTransform(); };
  $('btn-zoom-out').onclick = () => { state.zoom = Math.max(0.2, state.zoom / 1.2); applyTransform(); };
  $('btn-zoom-reset').onclick = () => { state.zoom = 1; state.pan = {x:0, y:0}; applyTransform(); };
  $('btn-zoom-fit').onclick = () => {
    const vp = $('viewport'), canvas = $('canvas');
    if (!vp || !canvas) return;
    const zx = (vp.clientWidth - 40) / canvas.offsetWidth;
    const zy = (vp.clientHeight - 40) / canvas.offsetHeight;
    state.zoom = Math.max(0.15, Math.min(1.5, Math.min(zx, zy)));
    state.pan = { x: 20, y: 20 };
    vp.scrollTop = 0; vp.scrollLeft = 0;
    applyTransform();
  };

  // Pan via dragging
  const vp = $('viewport');
  let isDown = false, startPos = {x:0, y:0};
  vp.onmousedown = e => {
    if (e.target.closest('.run-card')) return;
    isDown = true; startPos = { x: e.clientX - state.pan.x, y: e.clientY - state.pan.y };
  };
  window.onmousemove = e => {
    if (!isDown) return;
    state.pan = { x: e.clientX - startPos.x, y: e.clientY - startPos.y };
    applyTransform();
  };
  window.onmouseup = () => isDown = false;

  // Tree controls (Hide 1-value floors, Depth, Compact, Sort, Edge color)
  if ($('btn-tree-hide-single')) {
    $('btn-tree-hide-single').onclick = () => {
      const famRuns = DATA.runs.filter(r => r.family_key === state.family.key && passesGlobalFilters(r, { ignoreFamily: true }));
      state.layerOrder.forEach(id => {
        const vals = new Set(famRuns.map(r => (r.factors || {})[id] ?? '—'));
        if (vals.size <= 1) state.activeLayers.delete(id);
      });
      renderFloorControls(); renderTree();
    };
  }
  if ($('btn-tree-show-all-floors')) {
    $('btn-tree-show-all-floors').onclick = () => {
      state.activeLayers = new Set(state.layerOrder);
      renderFloorControls(); renderTree();
    };
  }
  document.querySelectorAll('[data-tree-depth]').forEach(btn => {
    btn.onclick = () => {
      document.querySelectorAll('[data-tree-depth]').forEach(b => b.classList.toggle('active', b === btn));
      collapseTreeToDepth(Number(btn.dataset.treeDepth));
      renderTree({ center: true });
    };
  });
  if ($('chk-tree-compact')) {
    $('chk-tree-compact').checked = state.treeCompact;
    $('chk-tree-compact').onchange = () => { state.treeCompact = $('chk-tree-compact').checked; renderTree(); };
  }
  if ($('sel-tree-sort')) {
    $('sel-tree-sort').value = state.treeSort;
    $('sel-tree-sort').onchange = () => { state.treeSort = $('sel-tree-sort').value; renderTree(); };
  }
  if ($('sel-tree-edge')) {
    $('sel-tree-edge').value = state.treeEdgeColor;
    $('sel-tree-edge').onchange = () => { state.treeEdgeColor = $('sel-tree-edge').value; renderTree(); };
  }

  // Global family segmented toggle
  document.querySelectorAll('#global-family-seg .seg-btn').forEach(btn => {
    btn.onclick = () => {
      const fam = btn.dataset.gfam;
      state.globalFamily = fam;
      state.paramFilters.include_qed = '';
      if ($('gf-include_qed')) $('gf-include_qed').value = '';
      if (fam === 'rocs') {
        // Clear +QED-only slices that would otherwise leave 0 SA+ROCS runs visible
        if (state.only3DScored) state.only3DScored = false;
        if (state.onlyTversky) state.onlyTversky = false;
        if (state.rocsWeightSlice && state.rocsWeightSlice !== 'std') state.rocsWeightSlice = '';
        if (state.onlyPhase2) state.onlyPhase2 = false;
        if (state.dissimSlice && state.dissimSlice !== 'off') state.dissimSlice = '';
        if (state.mapX === 'native_rocs_mean' || state.mapY === 'common_rocs_mean' || state.activeMapPreset === 'common_vs_native') {
          const p = MAP_PRESETS.tradeoff_2d_rocs_circ;
          state.activeMapPreset = 'tradeoff_2d_rocs_circ';
          state.explorerMode = p.mode;
          state.mapX = p.x; state.mapY = p.y; state.mapZ = p.z;
          state.mapColor = p.color; state.mapShape = p.shape; state.mapSize = p.size; state.mapPairBy = p.pair;
          state.mapOptGrayDom = !!p.grayDom;
        }
      }
      if (fam === 'qed' || fam === 'rocs') {
        const f = DATA.families.find(x => x.key === fam);
        if (f) {
          state.family = f;
          if (![...state.collapsedPaths].some(p => p.startsWith(fam + '/'))) {
            collapseTreeToDepth(2);
          }
          renderFamilyTabs();
          renderConstants();
        }
      }
      refreshActiveView();
    };
  });

  // Full judged runs (incl. collapsed & unlearned, excl. pilot & incomplete) quick toggle
  if ($('btn-slice-cleanconc')) {
    $('btn-slice-cleanconc').onclick = () => {
      const isFullJudged = state.verdictsOn.has('clean') && state.verdictsOn.has('concentrated')
        && state.verdictsOn.has('collapsed') && state.verdictsOn.has('unlearned')
        && !state.verdictsOn.has('pilot') && !state.verdictsOn.has('incomplete');
      state.verdictsOn = isFullJudged
        ? new Set(['clean', 'concentrated'])
        : new Set(['clean', 'concentrated', 'collapsed', 'unlearned']);
      renderVerdictFilter();
      refreshActiveView();
    };
  }

  // More filters collapsible drawer
  if ($('more-filters') && $('more-filters-panel')) {
    $('more-filters').addEventListener('toggle', () => {
      $('more-filters-panel').style.display = $('more-filters').open ? 'flex' : 'none';
    });
  }

  // Global slice presets & toggles
  const setParamFilter = (k, val) => {
    state.paramFilters[k] = val;
    const gf = $('gf-' + k), mf = $('mf-' + k);
    if (gf) gf.value = val;
    if (mf) mf.value = val;
  };
  const bindParamSlice = (btnId, axisKey, targetVal) => {
    const btn = $(btnId);
    if (!btn) return;
    btn.onclick = () => {
      setParamFilter(axisKey, state.paramFilters[axisKey] === targetVal ? '' : targetVal);
      refreshActiveView();
    };
  };
  bindParamSlice('btn-slice-fdef', 'color_ff', 'fdef');
  bindParamSlice('btn-slice-raw', 'minimize', 'false');
  const _ensureArchiveAxis = () => {
    const v5Missing = new Set(['butina_desired', 'butina_all', 'scaffold_butina_desired', 'sed_csk_desired', 'csk_desired', 'butina_unfolded_desired']);
    if (v5Missing.has(state.mapX)) {
      state.mapX = 'eff';
      if ($('map-x-metric')) $('map-x-metric').value = 'eff';
    }
  };
  if ($('btn-slice-opt')) {
    $('btn-slice-opt').onclick = () => {
      const next = state.paramFilters.minimize === 'true' ? '' : 'true';
      setParamFilter('minimize', next);
      if (next === 'true' && !state.showArchived && DATA.runs.some(r => r.archived)) {
        state.showArchived = true;
        state.regimeSlice = 'all';
        _ensureArchiveAxis();
      }
      refreshActiveView();
    };
  }
  if ($('btn-toggle-archived')) {
    $('btn-toggle-archived').onclick = () => {
      state.showArchived = !state.showArchived;
      state.regimeSlice = state.showArchived ? 'all' : 'active';
      refreshActiveView();
    };
  }
  if ($('slice-regime')) {
    $('slice-regime').onchange = () => {
      state.regimeSlice = $('slice-regime').value || 'active';
      state.showArchived = state.regimeSlice !== 'active';
      if (state.regimeSlice === 'etkdg_mmff_ref' || state.regimeSlice === 'mmff94s') {
        _ensureArchiveAxis();
      }
      refreshActiveView();
    };
  }
  bindParamSlice('btn-slice-k4', 'reference_conformers', '4');
  bindParamSlice('btn-slice-c20', 'max_conformers', '20');
  bindParamSlice('btn-slice-prtd', 'scheme', 'PRTD');
  if ($('btn-slice-3d')) {
    $('btn-slice-3d').onclick = () => {
      state.only3DScored = !state.only3DScored;
      refreshActiveView();
    };
  }
  if ($('slice-rocs-weights')) {
    $('slice-rocs-weights').onchange = () => {
      state.rocsWeightSlice = $('slice-rocs-weights').value;
      state.onlyTversky = state.rocsWeightSlice === 'tversky';
      refreshActiveView();
    };
  }
  if ($('btn-slice-tversky')) {
    $('btn-slice-tversky').onclick = () => {
      state.rocsWeightSlice = state.rocsWeightSlice === 'tversky' ? '' : 'tversky';
      state.onlyTversky = state.rocsWeightSlice === 'tversky';
      refreshActiveView();
    };
  }
  if ($('slice-dissim')) {
    $('slice-dissim').onchange = () => {
      state.dissimSlice = $('slice-dissim').value;
      state.onlyPhase2 = state.dissimSlice === 'phase2';
      refreshActiveView();
    };
  }
  if ($('btn-slice-phase2')) {
    $('btn-slice-phase2').onclick = () => {
      state.dissimSlice = state.dissimSlice === 'phase2' ? '' : 'phase2';
      state.onlyPhase2 = state.dissimSlice === 'phase2';
      refreshActiveView();
    };
  }
  if ($('btn-slice-anchor-nbhd')) {
    $('btn-slice-anchor-nbhd').onclick = () => {
      state.anchorNeighborhoodOnly = !state.anchorNeighborhoodOnly;
      refreshActiveView();
    };
  }
  if ($('btn-global-reset-filters')) {
    $('btn-global-reset-filters').onclick = () => {
      state.globalFamily = 'both';
      state.verdictsOn = new Set(['clean', 'concentrated', 'collapsed', 'unlearned']);
      state.paramFilters = {};
      state.anchorNeighborhoodOnly = false;
      state.only3DScored = false;
      state.onlyTversky = false;
      state.rocsWeightSlice = '';
      state.onlyPhase2 = false;
      state.dissimSlice = '';
      state.showArchived = false;
      state.regimeSlice = 'active';
      state.mapOptGrayDom = false;
      state.highlightGrayLow = false;
      if ($('map-opt-gray-dom')) $('map-opt-gray-dom').checked = false;
      if ($('chk-gray-low')) $('chk-gray-low').checked = false;
      state.searchQuery = '';
      if ($('search')) $('search').value = '';
      document.querySelectorAll('[id^="gf-"], [id^="mf-"]').forEach(el => { el.value = ''; });
      renderVerdictFilter();
      refreshActiveView();
    };
  }
  if ($('chk-gray-low')) {
    $('chk-gray-low').checked = state.highlightGrayLow;
    $('chk-gray-low').onchange = () => { state.highlightGrayLow = $('chk-gray-low').checked; refreshActiveView(); };
  }
  if ($('chk-black-anchor')) {
    $('chk-black-anchor').checked = state.highlightBlackAnchor;
    $('chk-black-anchor').onchange = () => { state.highlightBlackAnchor = $('chk-black-anchor').checked; refreshActiveView(); };
  }

  // Rank criterion selector (updates #1–#5 medals and 1-step beaten across all views)
  if ($('rank-criterion')) {
    $('rank-criterion').value = state.rankCriterion;
    $('rank-criterion').onchange = () => {
      state.rankCriterion = $('rank-criterion').value;
      computeDynamicRanks();
      computeRunInsights();
      refreshActiveView();
    };
  }

  // Search input
  $('search').oninput = e => {
    state.searchQuery = e.target.value.trim();
    if (state.view === 'view-models') {
      if (state.explorerMode === '3d') drawScatter3D(); else drawScatter();
      renderBestModelsShortlist();
    }
    if (state.view === 'view-table') renderTable();
    if (state.view === 'view-tree') renderTree();
  };

  // Light-dismiss fallback for browsers without native <dialog closedby="any">
  const dlg = $('run-dialog');
  if (dlg && !('closedBy' in HTMLDialogElement.prototype)) {
    let downOutside = false;
    const isOutside = e => {
      const rect = dlg.getBoundingClientRect();
      return e.clientX < rect.left || e.clientX > rect.right || e.clientY < rect.top || e.clientY > rect.bottom;
    };
    dlg.addEventListener('pointerdown', e => { downOutside = e.target === dlg && isOutside(e); });
    dlg.addEventListener('pointerup', e => {
      if (downOutside && e.target === dlg && isOutside(e)) dlg.close();
      downOutside = false;
    });
  }
  if ($('btn-back-meeting')) {
    $('btn-back-meeting').onclick = () => {
      if (state.returnToMeetingPage != null) state.meetingPage = state.returnToMeetingPage;
      state.returnToMeetingPage = null;
      switchToView('view-meeting');
    };
  }
  window.onkeydown = e => {
    const tgt = e.target;
    const editing = tgt && (tgt.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/i.test(tgt.tagName));
    if (editing || e.ctrlKey || e.metaKey || e.altKey || (dlg && dlg.open)) return;
    if (e.key === 'f' && state.view === 'view-tree') {
      $('btn-zoom-fit').click();
    } else if (state.view === 'view-meeting' && e.key === 'ArrowRight') {
      setMeetingPage(state.meetingPage + 1);
    } else if (state.view === 'view-meeting' && e.key === 'ArrowLeft') {
      setMeetingPage(state.meetingPage - 1);
    }
  };

  // Export CSV
  $('btn-export-csv').onclick = () => {
    exportFilteredTable(false);
  };
  if ($('btn-export-filtered-csv')) {
    $('btn-export-filtered-csv').onclick = () => exportFilteredTable(false);
  }
  if ($('btn-export-filtered-json')) {
    $('btn-export-filtered-json').onclick = () => exportFilteredTable(true);
  }

  // Export SVG / 3D PNG (resolves CSS custom properties so exported files render cleanly standalone)
  $('btn-export-svg').onclick = () => {
    if (state.view === 'view-models' && state.explorerMode === '3d') {
      const c = $('scatter-3d-canvas');
      if (!c) return;
      const a = document.createElement('a');
      a.href = c.toDataURL('image/png');
      a.download = 'best_models_3d.png';
      a.click();
      return;
    }
    const svgs = state.view === 'view-models'
      ? Array.from(document.querySelectorAll('#scatter-box svg'))
      : (state.view === 'view-trends'
        ? Array.from(document.querySelectorAll('#trend-slope-svg svg'))
        : [$('edges')]);
    if (!svgs.length || !svgs[0]) return;
    const cs = getComputedStyle(document.documentElement);
    const bg = (cs.getPropertyValue('--bg-surface') || '#ffffff').trim();
    let raw;
    if (svgs.length === 1) {
      raw = svgs[0].outerHTML.replace(/(<svg[^>]*>)/, `$1<rect width="100%" height="100%" fill="${bg}"/>`);
    } else {
      const vb0 = (svgs[0].getAttribute('viewBox') || '0 0 560 440').split(/\s+/).map(Number);
      const w = vb0[2] || 560, h = vb0[3] || 440;
      const inner = svgs.map((s, idx) => `<g transform="translate(${idx * w},0)">${s.innerHTML}</g>`).join('');
      raw = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w * svgs.length} ${h}"><rect width="100%" height="100%" fill="${bg}"/>${inner}</svg>`;
    }
    ['--bg-page','--bg-surface','--bg-surface-2','--text-main','--text-muted','--text-soft','--border-subtle','--border-strong']
      .forEach(v => {
        const val = cs.getPropertyValue(v).trim();
        if (val) raw = raw.split(`var(${v})`).join(val);
      });
    const blob = new Blob([raw], { type:'image/svg+xml' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = state.view === 'view-models' ? 'best_models_2d.svg' : (state.view === 'view-trends' ? 'hyperparameter_trends.svg' : 'atlas_export.svg');
    a.click();
    URL.revokeObjectURL(url);
  };
}

function copyMolSmiles(btn) {
  const smiles = btn.getAttribute('data-smiles');
  if (!smiles) return;
  navigator.clipboard.writeText(smiles);
  const orig = btn.textContent;
  btn.textContent = '✓ Copied';
  btn.style.background = '#16a34a';
  btn.style.color = '#fff';
  setTimeout(() => {
    btn.textContent = orig;
    btn.style.background = '';
    btn.style.color = '';
  }, 1400);
}

function _getRunMolsForMode(r) {
  return (r.best_desired && r.best_desired.length) ? r.best_desired : (r.lead ? [r.lead] : []);
}

function copyAllSmiles(runId) {
  const r = DATA.runs.find(x => x.run_id === runId);
  if (!r) return;
  const mols = _getRunMolsForMode(r);
  const text = mols.map(m => m.smiles).join('\n');
  navigator.clipboard.writeText(text);
  alert(`Copied ${mols.length} SMILES to clipboard!`);
}

function downloadSmilesTsv(runId) {
  const r = DATA.runs.find(x => x.run_id === runId);
  if (!r) return;
  const mols = _getRunMolsForMode(r);
  const lines = [
    'Rank\tROCS\tCommon3D\tQED\tSA\tEGCG_Murcko\tSMILES',
    ...mols.map((m, i) => [
      i + 1,
      m.rocs ?? '',
      m.common_rocs ?? '',
      m.qed ?? '',
      m.sa ?? '',
      m.egcg_murcko ?? '',
      m.smiles,
    ].join('\t')),
  ];
  const blob = new Blob([lines.join('\n')], { type: 'text/tab-separated-values' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a'); a.href = url; a.download = `${runId}_leads.tsv`; a.click();
  URL.revokeObjectURL(url);
}

function exportFilteredTable(isJson) {
  const runs = DATA.runs.filter(r => passesGlobalFilters(r) && matchSearch(r));
  if (isJson) {
    const blob = new Blob([JSON.stringify(runs, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a'); a.href = url; a.download = 'runs_filtered.json'; a.click();
    URL.revokeObjectURL(url);
  } else {
    const headers = ['run_id','verdict','rank','state','n_samples','scheme','budget','geometry','epsilon','color','desired','unique','butina_desired','butina_all','butina_unfolded_desired','scaffold_butina_desired','scaffolds_desired','csk_all','csk_desired','sed_murcko','sed_csk','sed_murcko_desired','sed_csk_desired','eff_scaffolds','scaffold_entropy','rocs','qed_median','sa_median','common_rocs_mean','rocs_inflation_gap','epochs_run','hours','peak_epoch','stop_epoch'];
    const rows = runs.map(r => {
      const s = r.arms.stop || {}, div = ((r.diversity||{}).arms||{}).stop || {};
      const mc = MEDCHEM(r), c3 = COMMON3D(r);
      return [
        r.run_id, r.verdict, r.rank || '', r.state, (r.axes||{}).n_samples ?? '',
        r.factors.reward, r.factors.budget,
        r.factors.geometry, r.factors.epsilon, r.factors.color,
        s.desired_ratio, s.unique_ratio, div.butina_desired, div.butina_all,
        div.butina_unfolded_desired, div.scaffold_butina_desired,
        div.scaffolds_desired, div.csk_all, div.csk_desired,
        div.sed_murcko, div.sed_csk, div.sed_murcko_desired, div.sed_csk_desired,
        div.effective_scaffolds,
        div.scaffold_entropy_ratio, s.rocs_median,
        mc.qed_median ?? '', mc.sa_median ?? '',
        c3.common_rocs_mean ?? '', c3.rocs_inflation_gap ?? '',
        r.epochs_run ?? '', r.hours ?? '',
        r.best_desired_epoch || '', r.stop_epoch || ''
      ].map(v => `"${String(v ?? '').replace(/"/g, '""')}"`).join(',');
    });
    const blob = new Blob([[headers.join(','), ...rows].join('\n')], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a'); a.href = url; a.download = 'runs_filtered.csv'; a.click();
    URL.revokeObjectURL(url);
  }
}

function renderFooter() {
  $('footer').innerHTML = `
    Generated ${DATA.generated || 'recently'} · Scanning ${DATA.totals.runs} runs across ${DATA.roots.join(', ')} · Judged strictly on the stop arm (live policy).
  `;
}

async function _loadCompressedSvgs() {
  const el = document.getElementById('atlas-svgs-gz');
  const b64 = el ? el.textContent.trim() : '';
  if (!b64 || b64.startsWith('__')) return;
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const ds = new DecompressionStream('gzip');
  const stream = new Blob([bytes]).stream().pipeThrough(ds);
  DATA.svgs = await new Response(stream).json();
}

_loadCompressedSvgs().then(init, err => {
  console.error('SVG decompression failed:', err);
  init();
});
