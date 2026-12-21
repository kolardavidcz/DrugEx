// ----------------------------------------------------------------------------- ACCESSIBLE TABS & CARD RENDERERS
function bindAccessibleTabs(container, onSelect) {
  if (!container) return;
  const tablist = container.querySelector('[role="tablist"]');
  if (!tablist) return;
  const tabs = Array.from(tablist.querySelectorAll('[role="tab"]'));
  const panels = tabs.map(t => container.querySelector('#' + CSS.escape(t.getAttribute('aria-controls') || '')));

  function activate(idx, { focus = false } = {}) {
    tabs.forEach((t, i) => {
      const sel = i === idx;
      t.setAttribute('aria-selected', sel ? 'true' : 'false');
      t.setAttribute('tabindex', sel ? '0' : '-1');
      if (panels[i]) {
        if (sel) panels[i].removeAttribute('hidden');
        else panels[i].setAttribute('hidden', 'until-found');
      }
    });
    if (focus && tabs[idx]) tabs[idx].focus();
    if (onSelect && tabs[idx]) onSelect(tabs[idx].dataset.tabKey || String(idx));
  }

  tabs.forEach((tab, idx) => {
    tab.addEventListener('click', () => activate(idx));
    tab.addEventListener('keydown', e => {
      let next = null;
      if (e.key === 'ArrowRight') next = (idx + 1) % tabs.length;
      else if (e.key === 'ArrowLeft') next = (idx - 1 + tabs.length) % tabs.length;
      else if (e.key === 'Home') next = 0;
      else if (e.key === 'End') next = tabs.length - 1;
      if (next !== null) {
        e.preventDefault();
        activate(next, { focus: true });
      }
    });
  });

  panels.forEach((panel, idx) => {
    if (!panel) return;
    panel.addEventListener('beforematch', () => activate(idx));
  });
}

function renderLeadCard(m, idx) {
  return `
    <div class="mol">
      ${MOL_SVG(m)}
      <div class="meta">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:4px;flex-wrap:wrap;">
          <span><b>#${idx + 1}</b> · ROCS <b>${num(m.rocs, 3)}</b>${m.common_rocs != null ? ` <span class="c3d-pill" title="Common ETKDGv3 Butina K=4 C=20 fdef 1:1 TanimotoCombo">3D ${num(m.common_rocs, 3)}</span>` : ''}</span>
          <button type="button" class="btn sm" style="padding:1px 6px;font-size:10px;" data-smiles="${esc(m.smiles)}" onclick="copyMolSmiles(this)">Copy</button>
        </div>
        <div class="mol-metrics-row">
          <span>QED <b>${num(m.qed, 2)}</b></span>
          <span>SA <b>${num(m.sa, 2)}</b></span>
          ${m.egcg_murcko != null ? `<span title="Unfolded Murcko ECFP4 Tanimoto to EGCG">EGCG-M ${num(m.egcg_murcko, 2)}</span>` : ''}
        </div>
        <code style="font-size:9.5px;display:block;margin-top:4px;word-break:break-all;max-height:40px;overflow-y:auto;">${esc(m.smiles)}</code>
      </div>
    </div>`;
}

function renderScaffoldCard(s, idx, { extraBadge = '', showRunLink = false } = {}) {
  const scafSvg = SVG_BY_SMILES(s.smiles);
  const hitSvg = SVG_BY_SMILES(s.best_mol_smiles);
  return `
    <div class="scaf-card">
      <div class="scaf-svgs">
        <div class="scaf-svg-box">${scafSvg || '<div class="dim" style="padding:20px 0;">—</div>'}<div class="scaf-svg-lbl">Murcko Core (${s.rings ?? '?'} rings)</div></div>
        <div class="scaf-svg-box">${hitSvg || '<div class="dim" style="padding:20px 0;">—</div>'}<div class="scaf-svg-lbl">Best Hit (ROCS ${num(s.best_mol_rocs ?? s.best_rocs, 3)})</div></div>
      </div>
      <div style="display:flex;justify-content:space-between;align-items:center;gap:4px;flex-wrap:wrap;font-size:11px;">
        <span><b>#${idx + 1}</b> · <b>${s.n_hits ?? s.total_hits ?? 0}</b> hits${s.n_runs != null ? ` · <b>${s.n_runs}</b> runs` : ''} · ROCS <b>${num(s.best_rocs, 3)}</b></span>
        ${extraBadge ? `<span style="display:flex;gap:4px;align-items:center;">${extraBadge}</span>` : ''}
      </div>
      <div class="mol-metrics-row" style="font-size:10px;color:var(--text-muted);">
        ${s.med_qed != null ? `<span>Med QED <b>${num(s.med_qed, 2)}</b></span>` : ''}
        ${s.med_sa != null ? `<span>Med SA <b>${num(s.med_sa, 2)}</b></span>` : ''}
        ${s.egcg_murcko != null ? `<span>EGCG-M <b>${num(s.egcg_murcko, 2)}</b></span>` : ''}
      </div>
      <div style="display:flex;gap:5px;margin-top:6px;flex-wrap:wrap;align-items:center;">
        <button type="button" class="btn sm" style="padding:2px 7px;font-size:10px;" data-smiles="${esc(s.smiles)}" onclick="copyMolSmiles(this)">Copy Core</button>
        ${s.best_mol_smiles ? `<button type="button" class="btn sm" style="padding:2px 7px;font-size:10px;" data-smiles="${esc(s.best_mol_smiles)}" onclick="copyMolSmiles(this)">Copy Hit</button>` : ''}
        ${showRunLink && s.best_run ? `<button type="button" class="btn sm" style="padding:2px 7px;font-size:10px;margin-left:auto;" onclick="showRunModalById('${esc(s.best_run)}')">${esc(s.best_run.slice(0, 26))}</button>` : ''}
      </div>
    </div>`;
}

// ----------------------------------------------------------------------------- CROSS-MODEL & SCAFFOLDS VIEW
function _runScafSet(r) {
  const bag = r.scaf_bag || [];
  const s = new Set();
  for (let i = 0; i < bag.length; i++) s.add(bag[i][0]);
  return s;
}

function renderCrossEval() {
  const baseRuns = DATA.runs.filter(r =>
    passesGlobalFilters(r)
    && r.verdict !== 'pilot' && r.verdict !== 'incomplete'
  );

  // 1. Common Physical 3D Ruler Leaderboard + Parity SVG
  const ceSum = DATA.cross_eval_summary || {};
  const scored3d = baseRuns.filter(r => COMMON3D(r).common_rocs_mean != null)
    .sort((a, b) => (COMMON3D(b).common_rocs_mean ?? -1) - (COMMON3D(a).common_rocs_mean ?? -1));
  if ($('ce-3d-subtitle')) {
    $('ce-3d-subtitle').textContent = scored3d.length
      ? `${scored3d.length} runs scored on ${ceSum.ruler_spec || 'ETKDGv3 Butina K=4 C=20 fdef 1:1 TanimotoCombo'} (${(ceSum.n_mols || 0).toLocaleString()} unique leads cached)`
      : 'No cross_eval_3d.tsv loaded yet — run python -m _david.code.analysis.cross_eval --representative';
  }
  if (!scored3d.length) {
    $('ce-3d-panel').innerHTML = `<div class="constants-card">Run <code>python -m _david.code.analysis.cross_eval --representative --family qed</code> and rebuild the atlas to populate the apples-to-apples Common Physical 3D Ruler leaderboard.</div>`;
  } else {
    const W = 480, H = 290, m = { l: 48, r: 16, t: 24, b: 36 };
    const vals = scored3d.flatMap(r => [COMMON3D(r).native_rocs_mean, COMMON3D(r).common_rocs_mean]).filter(v => v != null);
    const lo = Math.max(0.6, Math.min(...vals) - 0.04);
    const hi = Math.min(1.8, Math.max(...vals) + 0.04);
    const X = v => m.l + (v - lo) / (hi - lo || 1) * (W - m.l - m.r);
    const Y = v => H - m.b - (v - lo) / (hi - lo || 1) * (H - m.t - m.b);
    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;background:var(--bg-page);border:1px solid var(--border-subtle);border-radius:8px;">`;
    svg += `<text x="${(m.l + W - m.r) / 2}" y="15" text-anchor="middle" font-size="11" font-weight="750" fill="var(--text-main)">Native Scoring-Function ROCS vs Common Physical 3D Ruler</text>`;
    [0, 0.25, 0.5, 0.75, 1].forEach(t => {
      const v = lo + (hi - lo) * t;
      svg += `<line x1="${m.l}" y1="${Y(v)}" x2="${W - m.r}" y2="${Y(v)}" stroke="var(--border-subtle)"/>`;
      svg += `<text x="${m.l - 5}" y="${Y(v) + 3}" text-anchor="end" font-size="9" fill="var(--text-soft)">${v.toFixed(2)}</text>`;
      svg += `<line x1="${X(v)}" y1="${m.t}" x2="${X(v)}" y2="${H - m.b}" stroke="var(--border-subtle)"/>`;
      svg += `<text x="${X(v)}" y="${H - m.b + 13}" text-anchor="middle" font-size="9" fill="var(--text-soft)">${v.toFixed(2)}</text>`;
    });
    svg += `<line x1="${X(lo)}" y1="${Y(lo)}" x2="${X(hi)}" y2="${Y(hi)}" stroke="#64748b" stroke-width="1.5" stroke-dasharray="4 3"/>`;
    svg += `<text x="${X(hi) - 6}" y="${Y(hi) + 12}" text-anchor="end" font-size="8.5" fill="var(--text-soft)">y = x (zero inflation)</text>`;
    scored3d.forEach(r => {
      const c3 = COMMON3D(r);
      const isOpt = Boolean((r.axes || {}).minimize);
      const fill = isOpt ? '#16a34a' : '#ea580c';
      svg += `<circle cx="${X(c3.native_rocs_mean)}" cy="${Y(c3.common_rocs_mean)}" r="5" fill="${fill}" fill-opacity="0.85" stroke="#fff" stroke-width="1" style="cursor:pointer;" onclick="showRunModalById('${esc(r.run_id)}')">
        <title>${esc(r.run_id)} (${esc(r.factors.reward)} · ${esc(r.factors.geometry)})\nNative: ${num(c3.native_rocs_mean, 3)} | Common 3D: ${num(c3.common_rocs_mean, 3)} | Gap: ${num(c3.rocs_inflation_gap, 3)}</title></circle>`;
    });
    svg += `<text x="${(m.l + W - m.r) / 2}" y="${H - 5}" text-anchor="middle" font-size="9.5" fill="var(--text-muted)">Native Top-K Mean ROCS</text>`;
    svg += `<text x="13" y="${(m.t + H - m.b) / 2}" text-anchor="middle" font-size="9.5" fill="var(--text-muted)" transform="rotate(-90 13 ${(m.t + H - m.b) / 2})">Common 3D Ruler ROCS (ETKDGv3 Butina K4 C20 fdef)</text>`;
    svg += `<circle cx="${m.l + 10}" cy="${m.t + 10}" r="4" fill="#16a34a"/><text x="${m.l + 18}" y="${m.t + 13}" font-size="9" fill="var(--text-muted)">opt (MMFF94s)</text>`;
    svg += `<circle cx="${m.l + 105}" cy="${m.t + 10}" r="4" fill="#ea580c"/><text x="${m.l + 113}" y="${m.t + 13}" font-size="9" fill="var(--text-muted)">raw (unopt)</text>`;
    svg += `</svg>`;

    const tblHtml = `<div class="scroll" style="max-height:300px;overflow-y:auto;"><table class="data">
      <thead><tr><th>#</th><th>Run</th><th>Config</th><th class="num">Common 3D</th><th class="num">3D Max</th><th class="num">Shape / Color</th><th class="num">Native</th><th class="num">Gap</th><th></th></tr></thead>
      <tbody>${scored3d.slice(0, 50).map((r, i) => {
        const c3 = COMMON3D(r);
        const gap = c3.rocs_inflation_gap;
        return `<tr>
          <td class="num"><b>${i + 1}</b></td>
          <td><b>${esc(r.run_id)}</b></td>
          <td style="font-size:10.5px;color:var(--text-muted);">${esc(r.factors.reward)} · ε=${esc(r.factors.epsilon)} · ${esc(r.factors.geometry)} · ${esc(r.factors.color)}</td>
          <td class="num cell-good"><b>${num(c3.common_rocs_mean, 3)}</b></td>
          <td class="num">${num(c3.common_rocs_max, 3)}</td>
          <td class="num">${num(c3.common_shape_med, 2)} / ${num(c3.common_color_med, 2)}</td>
          <td class="num">${num(c3.native_rocs_mean, 3)}</td>
          <td class="num ${gap != null && gap > 0.08 ? 'cell-warn' : ''}">${gap != null ? (gap >= 0 ? '+' : '') + num(gap, 3) : '—'}</td>
          <td><button type="button" class="btn sm" onclick="showRunModalById('${esc(r.run_id)}')">Inspect</button></td>
        </tr>`;
      }).join('')}</tbody>
    </table></div>`;
    $('ce-3d-panel').innerHTML = `<div class="ce-two-col"><div>${svg}</div><div>${tblHtml}</div></div>`;
  }

  // 3. Scaffold Jaccard Overlap Heatmap + Greedy Ensemble Union Curve
  const overlapPool = baseRuns
    .filter(r => (r.verdict === 'clean' || r.verdict === 'concentrated') && (r.scaf_bag || []).length > 0)
    .sort((a, b) => (STOPDIV(b).scaffold_butina_desired ?? 0) - (STOPDIV(a).scaffold_butina_desired ?? 0))
    .slice(0, 14);

  if (overlapPool.length < 2) {
    $('ce-jaccard-panel').innerHTML = '<p class="dim">Need at least 2 clean/concentrated runs with ≥2-ring scaffolds to compute overlap.</p>';
    $('ce-ensemble-panel').innerHTML = '';
  } else {
    const sets = overlapPool.map(_runScafSet);
    const shortId = id => id.length > 18 ? id.slice(9, 25) : id;
    let hm = `<table class="heatmap-table"><thead><tr><th>Run (top ${overlapPool.length} by #Scaf@0.40)</th>${overlapPool.map((r, j) => `<th title="${esc(r.run_id)}">${j + 1}</th>`).join('')}</tr></thead><tbody>`;
    for (let i = 0; i < overlapPool.length; i++) {
      hm += `<tr><th style="text-align:left;" title="${esc(overlapPool[i].run_id)}">${i + 1}. ${esc(shortId(overlapPool[i].run_id))}</th>`;
      for (let j = 0; j < overlapPool.length; j++) {
        let inter = 0;
        sets[i].forEach(x => { if (sets[j].has(x)) inter++; });
        const union = sets[i].size + sets[j].size - inter;
        const jac = union ? inter / union : 0;
        const bg = i === j ? 'rgba(37,99,235,0.22)' : `rgba(16,185,129,${Math.min(0.85, jac * 1.4).toFixed(2)})`;
        hm += `<td class="hm-cell" style="background:${bg};" title="${esc(overlapPool[i].run_id)} vs ${esc(overlapPool[j].run_id)}\nJaccard=${jac.toFixed(2)} (shared ${inter} / union ${union})" onclick="comparePair('${esc(overlapPool[i].run_id)}','${esc(overlapPool[j].run_id)}')">${i === j ? '1.0' : jac.toFixed(2)}</td>`;
      }
      hm += `</tr>`;
    }
    hm += `</tbody></table>`;
    $('ce-jaccard-panel').innerHTML = hm;

    // Greedy max-coverage ensemble over all eligible filtered runs (up to k=8)
    const allBagRuns = baseRuns.filter(r => (r.verdict === 'clean' || r.verdict === 'concentrated') && (r.scaf_bag || []).length > 0);
    const allSets = allBagRuns.map(_runScafSet);
    const covered = new Set();
    const chosenSteps = [];
    const used = new Set();
    const maxK = Math.min(8, allBagRuns.length);
    for (let step = 0; step < maxK; step++) {
      let bestIdx = -1, bestGain = -1;
      for (let i = 0; i < allBagRuns.length; i++) {
        if (used.has(i)) continue;
        let gain = 0;
        allSets[i].forEach(x => { if (!covered.has(x)) gain++; });
        if (gain > bestGain) { bestGain = gain; bestIdx = i; }
      }
      if (bestIdx < 0 || bestGain <= 0) break;
      used.add(bestIdx);
      allSets[bestIdx].forEach(x => covered.add(x));
      chosenSteps.push({ run: allBagRuns[bestIdx], gain: bestGain, total: covered.size });
    }
    const EW = 430, EH = 210, em = { l: 46, r: 16, t: 22, b: 30 };
    const maxTot = Math.max(1, ...chosenSteps.map(s => s.total));
    const EX = i => em.l + (i / Math.max(chosenSteps.length - 1, 1)) * (EW - em.l - em.r);
    const EY = v => EH - em.b - (v / maxTot) * (EH - em.t - em.b);
    let esvg = `<svg viewBox="0 0 ${EW} ${EH}" style="width:100%;height:auto;background:var(--bg-page);border:1px solid var(--border-subtle);border-radius:8px;">`;
    esvg += `<text x="${(em.l + EW - em.r) / 2}" y="14" text-anchor="middle" font-size="11" font-weight="750" fill="var(--text-main)">Greedy Multi-Model Ensemble Coverage (≥2-Ring Scaffolds)</text>`;
    [0, 0.5, 1].forEach(t => {
      const v = Math.round(maxTot * t);
      esvg += `<line x1="${em.l}" y1="${EY(v)}" x2="${EW - em.r}" y2="${EY(v)}" stroke="var(--border-subtle)"/>`;
      esvg += `<text x="${em.l - 5}" y="${EY(v) + 3}" text-anchor="end" font-size="9" fill="var(--text-soft)">${v}</text>`;
    });
    if (chosenSteps.length > 1) {
      esvg += `<polyline points="${chosenSteps.map((s, i) => `${EX(i)},${EY(s.total)}`).join(' ')}" fill="none" stroke="var(--brand-indigo)" stroke-width="2.5"/>`;
    }
    chosenSteps.forEach((s, i) => {
      esvg += `<circle cx="${EX(i)}" cy="${EY(s.total)}" r="4.5" fill="var(--brand-indigo)" stroke="#fff" stroke-width="1.2" style="cursor:pointer;" onclick="showRunModalById('${esc(s.run.run_id)}')">
        <title>Model #${i + 1}: ${esc(s.run.run_id)} (+${s.gain} new scaffolds → ${s.total} total)</title></circle>`;
      esvg += `<text x="${EX(i)}" y="${EH - em.b + 13}" text-anchor="middle" font-size="9" fill="var(--text-soft)">+${i + 1}</text>`;
    });
    esvg += `<text x="${(em.l + EW - em.r) / 2}" y="${EH - 4}" text-anchor="middle" font-size="9" fill="var(--text-muted)">Models Combined (Greedy Max-Coverage Order)</text></svg>`;
    const listHtml = `<ol style="margin:8px 0 0 18px;font-size:11px;color:var(--text-muted);">${chosenSteps.slice(0, 5).map(s => `
      <li><a href="#" onclick="showRunModalById('${esc(s.run.run_id)}');return false;" style="color:var(--brand-blue);font-weight:700;text-decoration:none;">${esc(s.run.run_id)}</a>
      (${esc(s.run.factors.reward)} · ε=${esc(s.run.factors.epsilon)} · ${esc(s.run.factors.geometry)}) — <b>+${s.gain}</b> new → <b>${s.total}</b> union</li>`).join('')}</ol>`;
    $('ce-ensemble-panel').innerHTML = esvg + listHtml;
  }

  // 4. Campaign-Wide Meaningful Scaffolds 2-Tab Explorer
  const cs = DATA.campaign_scaffolds || {};
  if ($('ce-wl-subtitle')) {
    $('ce-wl-subtitle').textContent = 'Distinct ≥2-ring Murcko cores ranked by cross-run consensus or peak ROCS';
  }
  const famFilter = arr => (arr || []).filter(s => state.globalFamily === 'both' || (s.families || []).includes(state.globalFamily));
  const consensus = famFilter(cs.consensus);
  const topRocs = famFilter(cs.top_rocs || cs.top_true_hops);
  const activeKey = (state.ceScafTab === 'top_rocs') ? 'top_rocs' : 'consensus';

  const tabsMeta = [
    { key: 'consensus', id: 'ce-tab-cons', panel: 'ce-panel-cons', label: `Consensus Scaffolds (${consensus.length})`, items: consensus },
    { key: 'top_rocs', id: 'ce-tab-rocs', panel: 'ce-panel-rocs', label: `Top ROCS Scaffolds (${topRocs.length})`, items: topRocs },
  ];
  const expEl = $('ce-scaffolds-explorer');
  expEl.innerHTML = `
    <div class="atlas-tabs" id="ce-scaf-tabs">
      <div role="tablist" aria-label="Campaign scaffold views">
        ${tabsMeta.map(t => `<button type="button" role="tab" id="${t.id}" aria-controls="${t.panel}" data-tab-key="${t.key}" aria-selected="${t.key === activeKey ? 'true' : 'false'}" tabindex="${t.key === activeKey ? '0' : '-1'}">${esc(t.label)}</button>`).join('')}
      </div>
      ${tabsMeta.map(t => `
        <div role="tabpanel" id="${t.panel}" aria-labelledby="${t.id}"${t.key === activeKey ? '' : ' hidden="until-found"'}>
          <div class="tabpanel-inner">
            ${t.items.length
              ? `<div class="scaf-grid">${t.items.slice(0, 15).map((s, idx) => renderScaffoldCard(s, idx, { showRunLink: true })).join('')}</div>`
              : '<p class="dim">No scaffolds in this category under current family filter.</p>'}
          </div>
        </div>`).join('')}
    </div>`;
  bindAccessibleTabs($('ce-scaf-tabs'), k => { state.ceScafTab = k; });
}

// ----------------------------------------------------------------------------- RUN COMPARATOR
function renderComparator() {
  const runs = DATA.runs.filter(r => state.verdictsOn.has(r.verdict) || r.run_id === state.cmpA || r.run_id === state.cmpB)
    .sort((a,b) => a.run_id.localeCompare(b.run_id));
  $('cmp-run-a').innerHTML = runs.map(r => `<option value="${r.run_id}">${esc(r.run_id)} (${r.verdict})</option>`).join('');
  $('cmp-run-b').innerHTML = runs.map(r => `<option value="${r.run_id}">${esc(r.run_id)} (${r.verdict})</option>`).join('');

  if (!state.cmpA && runs.length) state.cmpA = runs[0].run_id;
  if (!state.cmpB && runs.length) state.cmpB = runs.length > 1 ? runs[1].run_id : runs[0].run_id;
  $('cmp-run-a').value = state.cmpA;
  $('cmp-run-b').value = state.cmpB;

  $('cmp-run-a').onchange = () => { state.cmpA = $('cmp-run-a').value; updateCompareResult(); };
  $('cmp-run-b').onchange = () => { state.cmpB = $('cmp-run-b').value; updateCompareResult(); };
  $('btn-cmp-swap').onclick = () => {
    [state.cmpA, state.cmpB] = [state.cmpB, state.cmpA];
    $('cmp-run-a').value = state.cmpA; $('cmp-run-b').value = state.cmpB;
    updateCompareResult();
  };
  $('btn-cmp-vs-gold').onclick = () => {
    const ra = DATA.runs.find(r => r.run_id === state.cmpA);
    const fk = ra ? ra.family_key : null;
    const gold = DATA.runs.find(r => r.rank === 1 && (!fk || r.family_key === fk)) || DATA.runs.find(r => r.rank === 1);
    if (gold) { state.cmpB = gold.run_id; $('cmp-run-b').value = state.cmpB; updateCompareResult(); }
  };
  $('btn-cmp-vs-clean').onclick = () => {
    const ra = DATA.runs.find(r => r.run_id === state.cmpA);
    const fk = ra ? ra.family_key : null;
    const crit = RANK_CRITERIA[state.rankCriterion] || RANK_CRITERIA.desired;
    const clean = DATA.runs
      .filter(r => r.verdict === 'clean' && (!fk || r.family_key === fk) && crit.get(r) != null)
      .sort((a, b) => crit.get(b) - crit.get(a))[0];
    if (clean) { state.cmpB = clean.run_id; $('cmp-run-b').value = state.cmpB; updateCompareResult(); }
  };

  updateCompareResult();
}

function overlaySparkline(ra, rb) {
  const ca = ra.curve || {}, cb = rb.curve || {};
  const da = ca.desired || [], db = cb.desired || [], ua = ca.unique || [], ub = cb.unique || [];
  if (!da.length && !db.length) return '';
  const W = 720, H = 155, m = 34;
  const maxEp = Math.max(ra.epochs_run || ca.epochs || da.length, rb.epochs_run || cb.epochs || db.length, 1);
  const plotArr = (arr, runEpochs, color, dash) => {
    if (!arr.length) return '';
    const epSpan = Math.max(runEpochs || arr.length, 1);
    const pts = arr.map((v, i) => {
      const ep = 1 + (i / Math.max(arr.length - 1, 1)) * (epSpan - 1);
      const x = m + ((ep - 1) / Math.max(maxEp - 1, 1)) * (W - m - 14);
      const y = H - 24 - v * (H - 44);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
    return `<polyline points="${pts}" fill="none" stroke="${color}" stroke-width="2" ${dash ? `stroke-dasharray="${dash}"` : ''}/>`;
  };
  let out = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;background:var(--bg-page);border:1px solid var(--border-subtle);border-radius:8px;">`;
  [0, 0.5, 1].forEach(y => {
    const py = H - 24 - y * (H - 44);
    out += `<line x1="${m}" y1="${py}" x2="${W - 14}" y2="${py}" stroke="var(--border-subtle)"/>`;
    out += `<text x="${m - 6}" y="${py + 3}" text-anchor="end" font-size="9.5" fill="var(--text-soft)">${y}</text>`;
  });
  out += plotArr(da, ra.epochs_run || ca.epochs, '#16a34a', '');
  out += plotArr(ua, ra.epochs_run || ca.epochs, '#2563eb', '');
  out += plotArr(db, rb.epochs_run || cb.epochs, '#16a34a', '5 3');
  out += plotArr(ub, rb.epochs_run || cb.epochs, '#2563eb', '5 3');
  out += `<text x="${m + 4}" y="14" font-size="10" font-weight="700" fill="var(--text-main)">Overlaid Training Trajectories (Solid = Run A, Dashed = Run B)</text>`;
  out += `<text x="${W - 14}" y="14" text-anchor="end" font-size="9.5" font-weight="650" fill="#16a34a">― desired  <tspan fill="#2563eb">― unique</tspan></text>`;
  out += `<text x="${m}" y="${H - 6}" font-size="9" fill="var(--text-soft)">ep 1</text>`;
  out += `<text x="${W - 14}" y="${H - 6}" text-anchor="end" font-size="9" fill="var(--text-soft)">ep ${maxEp}</text></svg>`;
  return out;
}

function updateCompareResult() {
  const ra = DATA.runs.find(r => r.run_id === state.cmpA);
  const rb = DATA.runs.find(r => r.run_id === state.cmpB);
  if (!ra || !rb) return;

  const sa = ra.arms.stop || {}, sb = rb.arms.stop || {};
  const diva = ((ra.diversity||{}).arms||{}).stop || {}, divb = ((rb.diversity||{}).arms||{}).stop || {};
  const mca = MEDCHEM(ra), mcb = MEDCHEM(rb);
  const c3a = COMMON3D(ra), c3b = COMMON3D(rb);

  // Chemical space overlap on >=2-ring scaffolds
  const setA = _runScafSet(ra), setB = _runScafSet(rb);
  let sharedCount = 0;
  setA.forEach(x => { if (setB.has(x)) sharedCount++; });
  const onlyACount = setA.size - sharedCount;
  const onlyBCount = setB.size - sharedCount;
  const unionCount = setA.size + setB.size - sharedCount;
  const jaccard = unionCount ? sharedCount / unionCount : 0;

  const rows = [
    ['Verdict', `<span class="verdict-pill vp-${ra.verdict}">${ra.verdict}</span>`, `<span class="verdict-pill vp-${rb.verdict}">${rb.verdict}</span>`, ra.verdict !== rb.verdict],
    ['Rank Medal', ra.rank ? `#${ra.rank}` : (ra.frontier ? '★' : '—'), rb.rank ? `#${rb.rank}` : (rb.frontier ? '★' : '—'), ra.rank !== rb.rank],
    ['Samples / Epoch (n_samples)', esc((ra.factors||{}).n_samples || (ra.axes||{}).n_samples), esc((rb.factors||{}).n_samples || (rb.axes||{}).n_samples), (ra.axes||{}).n_samples !== (rb.axes||{}).n_samples],
    ['Reward Scheme', esc(ra.factors.reward), esc(rb.factors.reward), ra.factors.reward !== rb.factors.reward],
    ['Epsilon ε', esc((ra.axes||{}).epsilon), esc((rb.axes||{}).epsilon), (ra.axes||{}).epsilon !== (rb.axes||{}).epsilon],
    ['Geometry (K · engine)', esc(ra.factors.geometry), esc(rb.factors.geometry), ra.factors.geometry !== rb.factors.geometry],
    ['Conformer Budget', esc(ra.factors.budget), esc(rb.factors.budget), ra.factors.budget !== rb.factors.budget],
    ['Colour Force Field', esc(ra.factors.color), esc(rb.factors.color), ra.factors.color !== rb.factors.color],
    ['ROCS C:S · α/β', esc(_rocsWeightsTag(ra)), esc(_rocsWeightsTag(rb)), _rocsWeightsTag(ra) !== _rocsWeightsTag(rb)],
    ['2D Dissim · β', esc(ra.factors.dissim || 'off'), esc(rb.factors.dissim || 'off'), (ra.factors.dissim || 'off') !== (rb.factors.dissim || 'off')],
    ['Include QED', esc((ra.axes||{}).include_qed), esc((rb.axes||{}).include_qed), (ra.axes||{}).include_qed !== (rb.axes||{}).include_qed],
    ['Stop Desired Ratio', num(sa.desired_ratio), num(sb.desired_ratio), Math.abs((sa.desired_ratio||0) - (sb.desired_ratio||0)) > 0.05, num((sa.desired_ratio||0) - (sb.desired_ratio||0))],
    ['Stop Unique Ratio', num(sa.unique_ratio), num(sb.unique_ratio), Math.abs((sa.unique_ratio||0) - (sb.unique_ratio||0)) > 0.05, num((sa.unique_ratio||0) - (sb.unique_ratio||0))],
    ['ROCS Median (native)', num(sa.rocs_median, 3), num(sb.rocs_median, 3), Math.abs((sa.rocs_median||0) - (sb.rocs_median||0)) > 0.03, num((sa.rocs_median||0) - (sb.rocs_median||0), 3)],
    ['Common Physical 3D ROCS (Top-10)', num(c3a.common_rocs_mean, 3), num(c3b.common_rocs_mean, 3), c3a.common_rocs_mean !== c3b.common_rocs_mean, (c3a.common_rocs_mean != null && c3b.common_rocs_mean != null) ? num(c3a.common_rocs_mean - c3b.common_rocs_mean, 3) : '—'],
    ['3D Scoring Inflation Gap', num(c3a.rocs_inflation_gap, 3), num(c3b.rocs_inflation_gap, 3), c3a.rocs_inflation_gap !== c3b.rocs_inflation_gap, (c3a.rocs_inflation_gap != null && c3b.rocs_inflation_gap != null) ? num(c3a.rocs_inflation_gap - c3b.rocs_inflation_gap, 3) : '—'],
    ['#Butina Desired (Tc≥0.40)', diva.butina_desired != null ? Math.round(diva.butina_desired).toLocaleString() : '—', divb.butina_desired != null ? Math.round(divb.butina_desired).toLocaleString() : '—', diva.butina_desired !== divb.butina_desired, diva.butina_desired != null && divb.butina_desired != null ? Math.round(diva.butina_desired - divb.butina_desired) : '—'],
    ['#Butina Unf@0.30', diva.butina_unfolded_desired != null ? Math.round(diva.butina_unfolded_desired).toLocaleString() : '—', divb.butina_unfolded_desired != null ? Math.round(divb.butina_unfolded_desired).toLocaleString() : '—', diva.butina_unfolded_desired !== divb.butina_unfolded_desired, diva.butina_unfolded_desired != null && divb.butina_unfolded_desired != null ? Math.round(diva.butina_unfolded_desired - divb.butina_unfolded_desired) : '—'],
    ['#Scaf-Butina@0.40 (Murcko)', diva.scaffold_butina_desired != null ? Math.round(diva.scaffold_butina_desired).toLocaleString() : '—', divb.scaffold_butina_desired != null ? Math.round(divb.scaffold_butina_desired).toLocaleString() : '—', diva.scaffold_butina_desired !== divb.scaffold_butina_desired, diva.scaffold_butina_desired != null && divb.scaffold_butina_desired != null ? Math.round(diva.scaffold_butina_desired - divb.scaffold_butina_desired) : '—'],
    ['Effective Scaffolds', diva.effective_scaffolds ? Math.round(diva.effective_scaffolds).toLocaleString() : '—', divb.effective_scaffolds ? Math.round(divb.effective_scaffolds).toLocaleString() : '—', diva.effective_scaffolds !== divb.effective_scaffolds, diva.effective_scaffolds && divb.effective_scaffolds ? Math.round(diva.effective_scaffolds - divb.effective_scaffolds) : '—'],
    ['QED Median', num(mca.qed_median, 3), num(mcb.qed_median, 3), mca.qed_median !== mcb.qed_median, (mca.qed_median != null && mcb.qed_median != null) ? num(mca.qed_median - mcb.qed_median, 3) : '—'],
    ['SA Median', num(mca.sa_median, 2), num(mcb.sa_median, 2), mca.sa_median !== mcb.sa_median, (mca.sa_median != null && mcb.sa_median != null) ? num(mca.sa_median - mcb.sa_median, 2) : '—'],
    ['Epochs Run / Walltime', `${ra.epochs_run ?? '—'} ep (${num(ra.hours, 1)} h)`, `${rb.epochs_run ?? '—'} ep (${num(rb.hours, 1)} h)`, ra.epochs_run !== rb.epochs_run],
    ['Post-Peak Decay', num(ra.postpeak_decay), num(rb.postpeak_decay), ra.postpeak_decay !== rb.postpeak_decay],
  ];

  const molsA = (ra.best_desired && ra.best_desired.length) ? ra.best_desired : (ra.lead ? [ra.lead] : []);
  const molsB = (rb.best_desired && rb.best_desired.length) ? rb.best_desired : (rb.lead ? [rb.lead] : []);

  const scafsA = (ra.scaffolds_top || []).slice(0, 4);
  const scafsB = (rb.scaffolds_top || []).slice(0, 4);
  const smiSetA = new Set((ra.scaf_bag || []).map(x => SCAF_VOCAB[x[0]]));
  const smiSetB = new Set((rb.scaf_bag || []).map(x => SCAF_VOCAB[x[0]]));

  $('compare-result').innerHTML = `
    <div class="overlap-strip">
      <div class="overlap-box"><span>≥2-Ring Scaffolds (A)</span><b>${setA.size}</b></div>
      <div class="overlap-box"><span>≥2-Ring Scaffolds (B)</span><b>${setB.size}</b></div>
      <div class="overlap-box"><span>Shared (A ∩ B)</span><b style="color:var(--brand-blue);">${sharedCount}</b></div>
      <div class="overlap-box"><span>Unique to A (A \\ B)</span><b style="color:#059669;">${onlyACount}</b></div>
      <div class="overlap-box"><span>Unique to B (B \\ A)</span><b style="color:#d97706;">${onlyBCount}</b></div>
      <div class="overlap-box"><span>Union / Jaccard</span><b>${unionCount} <small style="font-size:11px;color:var(--text-muted);">(${jaccard.toFixed(2)})</small></b></div>
    </div>

    <table class="compare-diff-table">
      <thead>
        <tr><th>Feature / Property</th><th>Run A: ${esc(ra.run_id)}</th><th>Run B: ${esc(rb.run_id)}</th><th>Delta (A − B)</th></tr>
      </thead>
      <tbody>
        ${rows.map(([label, valA, valB, diff, delta]) => `
          <tr class="${diff ? 'diff-change' : 'diff-match'}">
            <td><b>${label}</b></td>
            <td>${valA}</td>
            <td>${valB}</td>
            <td style="font-family:monospace;">${delta != null ? delta : (diff ? '≠' : '=')}</td>
          </tr>
        `).join('')}
      </tbody>
    </table>

    <div style="margin-top:20px;">
      <h3 style="margin-bottom:8px;">Training Epochs Trajectories</h3>
      <div style="margin-bottom:12px;">${overlaySparkline(ra, rb)}</div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;">
        <div style="background:var(--bg-surface);border:1px solid var(--border-subtle);border-radius:8px;padding:12px;">
          <h4 style="margin:0 0 6px 0;font-size:12px;display:flex;justify-content:space-between;">
            <span>Run A: <b>${esc(ra.run_id)}</b></span>
            <span class="verdict-pill vp-${ra.verdict}">${ra.verdict}</span>
          </h4>
          ${sparkline(ra)}
        </div>
        <div style="background:var(--bg-surface);border:1px solid var(--border-subtle);border-radius:8px;padding:12px;">
          <h4 style="margin:0 0 6px 0;font-size:12px;display:flex;justify-content:space-between;">
            <span>Run B: <b>${esc(rb.run_id)}</b></span>
            <span class="verdict-pill vp-${rb.verdict}">${rb.verdict}</span>
          </h4>
          ${sparkline(rb)}
        </div>
      </div>
    </div>

    <div style="margin-top:20px;display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
      <h3 style="margin:0;">Side-by-Side Top-5 Diverse Desired Leads</h3>
    </div>
    <div class="compare-structures" style="margin-top:10px;">
      <div class="compare-mol-box" style="text-align:left;">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
          <h4 style="margin:0;">Run A (top ${Math.min(5, molsA.length)} of ${molsA.length})</h4>
          <button type="button" class="btn sm" onclick="copyAllSmiles('${esc(ra.run_id)}')">Copy SMILES</button>
        </div>
        ${molsA.length ? `<div class="mols" style="grid-template-columns:repeat(auto-fill,minmax(175px,1fr));">${molsA.slice(0, 5).map((m, i) => renderLeadCard(m, i)).join('')}</div>` : '<p class="dim">No desired molecules recorded.</p>'}
      </div>
      <div class="compare-mol-box" style="text-align:left;">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
          <h4 style="margin:0;">Run B (top ${Math.min(5, molsB.length)} of ${molsB.length})</h4>
          <button type="button" class="btn sm" onclick="copyAllSmiles('${esc(rb.run_id)}')">Copy SMILES</button>
        </div>
        ${molsB.length ? `<div class="mols" style="grid-template-columns:repeat(auto-fill,minmax(175px,1fr));">${molsB.slice(0, 5).map((m, i) => renderLeadCard(m, i)).join('')}</div>` : '<p class="dim">No desired molecules recorded.</p>'}
      </div>
    </div>

    <div style="margin-top:20px;">
      <h3 style="margin-bottom:8px;">Side-by-Side ≥2-Ring Scaffolds</h3>
      <div class="compare-structures">
        <div class="compare-mol-box" style="text-align:left;">
          <h4 style="margin:0 0 8px 0;">Run A Scaffolds (${scafsA.length})</h4>
          ${scafsA.length ? `<div class="scaf-grid" style="grid-template-columns:1fr;">${scafsA.map((s, i) => renderScaffoldCard(s, i, { extraBadge: smiSetB.has(s.smiles) ? '<span class="shared-pill">SHARED</span>' : '<span class="clean-ok-pill">ONLY A</span>' })).join('')}</div>` : '<p class="dim">No ≥2-ring scaffolds.</p>'}
        </div>
        <div class="compare-mol-box" style="text-align:left;">
          <h4 style="margin:0 0 8px 0;">Run B Scaffolds (${scafsB.length})</h4>
          ${scafsB.length ? `<div class="scaf-grid" style="grid-template-columns:1fr;">${scafsB.map((s, i) => renderScaffoldCard(s, i, { extraBadge: smiSetA.has(s.smiles) ? '<span class="shared-pill">SHARED</span>' : '<span class="hop-badge hop-a">ONLY B</span>' })).join('')}</div>` : '<p class="dim">No ≥2-ring scaffolds.</p>'}
        </div>
      </div>
    </div>
  `;
}

// ----------------------------------------------------------------------------- RUNS TABLE VIEW
const COLS = [
  ['run_id','Run ID', r => `<b>${esc(r.label)}</b>${state.highlightBlackAnchor && r.isBaselineAnchor ? ' <span class="anchor-pill">ANCHOR</span>' : ''}`],
  ['family','Family', r => `<span class="fam-pill fp-${r.family_key === 'qed' ? 'qed' : 'rocs'}">${r.family_key === 'qed' ? '+QED' : 'SA+ROCS'}</span>`],
  ['verdict','Verdict', r => `<span class="verdict-pill vp-${r.verdict}">${r.verdict}</span>`],
  ['rank','Rank', r => r.rank && r.rank <= 5 ? `<span class="medal m${r.rank}">#${r.rank}</span>` : (r.frontier ? '<span class="star">★</span>' : (r.beatenByOne ? `<span class="gray-low-tag" title="1 change (${esc(r.beatenByOne.axis)}=${esc(r.beatenByOne.toVal)}) improves criterion">↑1-step</span>` : ''))],
  ['n_samples','N/ep', r => esc((r.factors||{}).n_samples || '—'), 1],
  ['reward','Scheme', r => esc(r.factors.reward)],
  ['budget','Budget', r => esc(r.factors.budget)],
  ['geometry','Geometry', r => esc(r.factors.geometry)],
  ['epsilon','ε', r => esc(r.factors.epsilon)],
  ['color','Colour', r => esc(r.factors.color)],
  ['rocs_weights','ROCS C:S · α/β', r => esc(_rocsWeightsTag(r))],
  ['dissim','2D Dissim', r => _isPhase2Run(r) ? _dissimBadgeHtml(r) : '<span class="dim">—</span>'],
  ['desired_ratio','Desired', r => num((r.arms.stop||{}).desired_ratio), 1],
  ['unique_ratio','Unique', r => {
    const u = (r.arms.stop||{}).unique_ratio;
    const cls = u == null ? '' : u < .35 ? 'cell-warn' : u >= .7 ? 'cell-good' : '';
    return `<span class="${cls}">${num(u)}</span>`;
  }, 1],
  ['butina_desired','#Butina (Des)', r => {
    const v = (((r.diversity||{}).arms||{}).stop||{}).butina_desired;
    return v != null ? Math.round(v).toLocaleString() : '—';
  }, 1],
  ['butina_all','#Butina (All)', r => {
    const v = (((r.diversity||{}).arms||{}).stop||{}).butina_all;
    return v != null ? Math.round(v).toLocaleString() : '—';
  }, 1],
  ['scaffold_butina_desired','#Scaf@0.40', r => {
    const v = (((r.diversity||{}).arms||{}).stop||{}).scaffold_butina_desired;
    return v != null ? Math.round(v).toLocaleString() : '—';
  }, 1],
  ['csk_desired','#CSK (Des)', r => {
    const v = (((r.diversity||{}).arms||{}).stop||{}).csk_desired;
    return v != null ? Math.round(v).toLocaleString() : '—';
  }, 1],
  ['sed_csk','SED CSK', r => num((((r.diversity||{}).arms||{}).stop||{}).sed_csk, 3), 1],
  ['rocs_median','ROCS Med', r => num((r.arms.stop||{}).rocs_median, 3), 1],
  ['rocs_gain','ΔROCS', r => { const g = ROCS_GAIN(r); return g == null ? '—' : ((g >= 0 ? '+' : '') + num(g, 3)); }, 1],
  ['common_rocs_mean','3D Ruler', r => num(COMMON3D(r).common_rocs_mean, 3), 1],
  ['rocs_inflation_gap','3D Gap', r => { const v = COMMON3D(r).rocs_inflation_gap; return v == null ? '—' : ((v >= 0 ? '+' : '') + num(v, 3)); }, 1],
  ['qed_median','QED', r => num(MEDCHEM(r).qed_median, 2), 1],
  ['sa_median','SA', r => num(MEDCHEM(r).sa_median, 2), 1],
  ['peak_epoch','Peak Ep', r => r.best_desired_epoch ? `ep ${r.best_desired_epoch}` : '—', 1],
  ['stop_epoch','Stop Ep', r => r.stop_epoch ? `ep ${r.stop_epoch}` : '—', 1],
  ['actions','Actions', r => `
    <button class="btn sm" onclick="showRunModalById('${r.run_id}')">Inspect</button>
    <button class="btn sm" onclick="compareRun('${r.run_id}')">Compare</button>
  `],
];

function renderTable() {
  const runs = DATA.runs.filter(r => passesGlobalFilters(r) && matchSearch(r));
  runs.sort((a,b) => {
    const getSortVal = r => {
      const s = r.arms.stop || {}, div = ((r.diversity||{}).arms||{}).stop || {};
      if (state.tableKey === 'run_id') return r.run_id;
      if (state.tableKey === 'family') return r.family_key || '';
      if (state.tableKey === 'verdict') return r.verdict;
      if (state.tableKey === 'rank') return r.rank ? (10 - r.rank) : (r.frontier ? 1 : -1);
      if (state.tableKey === 'n_samples') return Number((r.axes||{}).n_samples ?? -1);
      if (state.tableKey === 'desired_ratio') return s.desired_ratio ?? -1;
      if (state.tableKey === 'unique_ratio') return s.unique_ratio ?? -1;
      if (state.tableKey === 'butina_desired') return div.butina_desired ?? -1;
      if (state.tableKey === 'butina_all') return div.butina_all ?? -1;
      if (state.tableKey === 'butina_unfolded_desired') return div.butina_unfolded_desired ?? -1;
      if (state.tableKey === 'scaffold_butina_desired') return div.scaffold_butina_desired ?? -1;
      if (state.tableKey === 'csk_desired') return div.csk_desired ?? -1;
      if (state.tableKey === 'sed_csk') return div.sed_csk ?? -1;
      if (state.tableKey === 'sed_murcko') return div.sed_murcko ?? -1;
      if (state.tableKey === 'sed_csk_desired') return div.sed_csk_desired ?? -1;
      if (state.tableKey === 'eff_scaffolds') return div.effective_scaffolds ?? -1;
      if (state.tableKey === 'scaffold_entropy') return div.scaffold_entropy_ratio ?? -1;
      if (state.tableKey === 'rocs_median') return s.rocs_median ?? -1;
      if (state.tableKey === 'rocs_gain') return ROCS_GAIN(r) ?? -999;
      if (state.tableKey === 'common_rocs_mean') return COMMON3D(r).common_rocs_mean ?? -1;
      if (state.tableKey === 'rocs_inflation_gap') return COMMON3D(r).rocs_inflation_gap ?? -999;
      if (state.tableKey === 'qed_median') return MEDCHEM(r).qed_median ?? -1;
      if (state.tableKey === 'sa_median') return MEDCHEM(r).sa_median ?? 999;
      if (state.tableKey === 'peak_epoch') return r.best_desired_epoch ?? -1;
      if (state.tableKey === 'stop_epoch') return r.stop_epoch ?? -1;
      if (state.tableKey === 'rocs_weights') return _rocsWeightsTag(r);
      if (state.tableKey === 'dissim') return (r.factors && r.factors.dissim) || 'off';
      return (r.factors && r.factors[state.tableKey]) ?? '';
    };
    const va = getSortVal(a), vb = getSortVal(b);
    if (typeof va === 'number' && typeof vb === 'number') return state.tableDesc ? vb - va : va - vb;
    return state.tableDesc ? String(vb).localeCompare(String(va)) : String(va).localeCompare(String(vb));
  });

  if ($('table-summary-stats')) {
    const colName = (COLS.find(c => c[0] === state.tableKey) || [])[1] || state.tableKey;
    $('table-summary-stats').innerHTML = `Showing <b>${runs.length}</b> of <b>${DATA.runs.length}</b> runs · Sorted by <b>${colName}</b> (${state.tableDesc ? 'descending' : 'ascending'})`;
  }

  const thead = `<thead><tr>${COLS.map(([id, label, , numCol]) =>
    `<th class="${numCol?'num':''}" data-col="${id}">${label} ${state.tableKey === id ? (state.tableDesc ? '↓' : '↑') : ''}</th>`
  ).join('')}</tr></thead>`;

  const tbody = `<tbody>${runs.map(r => {
    const cls = (state.highlightGrayLow && r.beatenByOne) ? 'is-gray-low' : '';
    return `<tr class="${cls}">${COLS.map(([, , fn, numCol]) => `<td class="${numCol?'num':''}">${fn(r)}</td>`).join('')}</tr>`;
  }).join('')}</tbody>`;

  $('table').innerHTML = thead + tbody;
  $('table').querySelectorAll('th').forEach(th => {
    th.onclick = () => {
      const col = th.dataset.col;
      if (!col || col === 'actions') return;
      if (state.tableKey === col) state.tableDesc = !state.tableDesc;
      else { state.tableKey = col; state.tableDesc = true; }
      renderTable();
    };
  });
}

function compareRun(runId) {
  state.cmpA = runId;
  const tab = document.querySelector('.nav-tab[data-view="view-compare"]');
  if (tab) tab.click();
}

// ----------------------------------------------------------------------------- REBUILD VIEW
function renderRebuild() {
  const incomplete = DATA.runs.filter(r => r.missing && r.missing.length);
  $('rebuild-table').innerHTML = `
    <thead><tr>
      <th>Run ID</th><th>State</th><th>Epochs Trained</th><th>Missing Arms</th><th>Command</th><th>Actions</th>
    </tr></thead>
    <tbody>
      ${incomplete.map(r => `
        <tr>
          <td><b>${esc(r.run_id)}</b></td>
          <td><span class="killed-tag">${esc(r.state)}</span></td>
          <td>${r.epochs_run ?? '—'}</td>
          <td>${esc(r.missing.join(', '))}</td>
          <td><code>python -m _david.code.tools.score_arms ${esc(r.run_id)}</code></td>
          <td><button class="btn sm" onclick="navigator.clipboard.writeText('python -m _david.code.tools.score_arms ${r.run_id}')">Copy</button></td>
        </tr>
      `).join('')}
    </tbody>
  `;

  $('btn-copy-all-rebuild').onclick = () => {
    const script = incomplete.map(r => `python -m _david.code.tools.score_arms ${r.run_id}`).join('\n');
    navigator.clipboard.writeText(script);
    alert(`Copied ${incomplete.length} rebuild commands to clipboard!`);
  };
}

