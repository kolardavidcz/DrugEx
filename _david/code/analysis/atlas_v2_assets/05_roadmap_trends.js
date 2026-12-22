// ----------------------------------------------------------------------------- TRAINING ROADMAP & LIVE PRESETS
function _findRun(id) {
  return DATA.runs.find(r => r.run_id === id) || null;
}

function _meetingMiniTable(rows, cols) {
  if (!rows.length) return '<p class="dim">No matching runs loaded.</p>';
  return `<div class="scroll"><table class="data"><thead><tr>${cols.map(c => `<th class="${c.num ? 'num' : ''}">${esc(c.label)}</th>`).join('')}</tr></thead>
    <tbody>${rows.map(r => `<tr>${cols.map(c => `<td class="${c.num ? 'num' : ''}">${c.render(r)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
}

const MEETING_PAGES = [
  {
    id: 'step1_budget',
    shortTitle: '1. Training Budget',
    tag: 'Active Focus',
    title: 'Step 1. Training Budget — n_samples per Epoch & Stopping Horizon',
    banner: 'Evaluate how sampling budget per RL epoch (n_samples ∈ {1,000, 2,500, 5,000, 10,000}) and exploration ε shape Desired yield, ROCS median, and Taylor–Butina diversity (#Butina@0.40 & #Scaf-Butina@0.40) on pure ETKDGv3 + Butina(RMSD_pred).',
    points: [
      '<b>Why this comes first:</b> Before optimizing 2D dissimilarity or ROCS Tversky weights, we need a reliable training horizon where RL converges cleanly without noisy validation stops or early plateauing.',
      '<b>Primary decision metrics:</b> Compare <code>#Butina Desired (Tc≥0.40)</code>, scaffold-only <code>#Scaf-Butina@0.40</code>, <code>ROCS Median</code>, <code>Desired Ratio</code>, and walltime across matched <code>n_samples × ε</code> cells.',
      '<b>Check the trajectories:</b> Click any run row or matched pair to inspect its epoch-by-epoch desired/unique curve and patience window.',
    ],
    actions: [
      { label: '📊 2D: n_samples × #Butina Desired (Color: ε)', primary: true, cfg: { view: 'view-models', family: 'both', verdicts: ['clean', 'concentrated', 'collapsed', 'unlearned'], preset: 'tradeoff_2d_nsamples' } },
      { label: '📊 2D: #Butina × ROCS Median', primary: true, cfg: { view: 'view-models', family: 'both', verdicts: ['clean', 'concentrated', 'collapsed', 'unlearned'], preset: 'tradeoff_2d_rocs_circ' } },
      { label: '📊 2D: #Scaf-Butina × ROCS Median', cfg: { view: 'view-models', family: 'both', verdicts: ['clean', 'concentrated', 'collapsed', 'unlearned'], preset: 'tradeoff_2d_scaf' } },
      { label: '📈 Matched Trends: n_samples × ε Matrix', cfg: { view: 'view-trends', family: 'both', trendMetric: 'butina_desired', trendFactor: 'n_samples', trendIncludeAll: true, hmRow: 'n_samples', hmCol: 'epsilon' } },
      { label: '🧊 Optional 3D Cube: Desired × ROCS × Z:#Butina', cfg: { view: 'view-models', family: 'both', verdicts: ['clean', 'concentrated', 'collapsed', 'unlearned'], preset: 'main_3d_rocs' } },
    ],
    liveTitle: 'Live Summary by Samples / Epoch (n_samples · full-scale runs)',
    liveRender: () => {
      const full = DATA.runs.filter(r => r.verdict !== 'pilot' && r.verdict !== 'incomplete');
      const groups = new Map();
      full.forEach(r => {
        const k = (r.axes || {}).n_samples != null ? Number((r.axes || {}).n_samples) : 0;
        if (!groups.has(k)) groups.set(k, []);
        groups.get(k).push(r);
      });
      const rows = [...groups.entries()].sort((a, b) => a[0] - b[0]).map(([ns, rs]) => ({
        label: ns ? `N=${ns.toLocaleString()}` : 'unknown',
        n: rs.length,
        clean: rs.filter(r => r.verdict === 'clean').length,
        des: _median(rs.map(r => STOP(r).desired_ratio).filter(v => v != null)),
        rocs: _median(rs.map(r => STOP(r).rocs_median).filter(v => v != null)),
        butina: _median(rs.map(r => STOPDIV(r).butina_desired).filter(v => v != null)),
        scaf: _median(rs.map(r => STOPDIV(r).scaffold_butina_desired).filter(v => v != null)),
        ep: _median(rs.map(r => r.epochs_run).filter(v => v != null)),
        hrs: _median(rs.map(r => r.hours).filter(v => v != null)),
      }));
      return _meetingMiniTable(rows, [
        { label: 'n_samples', render: x => `<b>${esc(x.label)}</b>` },
        { label: 'Runs (Clean)', num: true, render: x => `${x.n} (${x.clean})` },
        { label: 'Desired', num: true, render: x => num(x.des, 3) },
        { label: 'ROCS Med', num: true, render: x => num(x.rocs, 3) },
        { label: '#Butina Des', num: true, render: x => x.butina != null ? Math.round(x.butina).toLocaleString() : '—' },
        { label: '#Scaf@0.40', num: true, render: x => x.scaf != null ? Math.round(x.scaf).toLocaleString() : '—' },
        { label: 'Med Epochs', num: true, render: x => x.ep != null ? Math.round(x.ep) : '—' },
        { label: 'Med Hours', num: true, render: x => num(x.hrs, 1) },
      ]);
    },
  },
  {
    id: 'step2_conformers',
    shortTitle: '2. Conformers (K & C)',
    tag: 'Geometry',
    title: 'Step 2. Conformer Ensemble — Reference K, Candidate Budget C & Common 3D Ruler',
    banner: 'Pure ETKDGv3 conformers with Taylor–Butina(RMSD_pred) reference selection (no force-field minimization). Always validate K and C sweeps on the shared Common Physical 3D Ruler to detect extreme-tail conformer inflation.',
    points: [
      '<b>Reference selection (<code>K</code>):</b> Largest-cluster centroids from Taylor–Butina clustering at PubChem3D <code>RMSD_pred</code> (<code>0.6 Å</code> for EGCG) give strictly nested reference banks.',
      '<b>Candidate conformer budget (<code>C</code>):</b> Larger <code>C</code> raises native training ROCS via extreme-value sampling, so the <code>Native vs Common 3D Ruler</code> parity plot is essential to separate genuine 3D gain from sampling inflation.',
      '<b>Matched-pair check:</b> Use the <code>K × C</code> heatmap in Hyperparameter Trends to verify ceteris-paribus deltas.',
    ],
    actions: [
      { label: '📏 2D Parity: Common Physical 3D Ruler vs Native (y = x)', primary: true, cfg: { view: 'view-models', family: 'both', verdicts: ['clean', 'concentrated'], only3D: true, preset: 'common_vs_native' } },
      { label: '📈 Matched Trends: K × C Interaction Matrix', primary: true, cfg: { view: 'view-trends', family: 'both', trendMetric: 'common_rocs_mean', trendFactor: 'max_conformers', trendIncludeAll: false, hmRow: 'geometry', hmCol: 'max_conformers' } },
      { label: '📐 Open Cross-Model 3D Ruler Leaderboard', cfg: { view: 'view-crosseval', family: 'both', verdicts: ['clean', 'concentrated'] } },
    ],
    liveTitle: 'Live Summary by Reference K × Candidate Budget C (full-scale runs)',
    liveRender: () => {
      const full = DATA.runs.filter(r => r.verdict !== 'pilot' && r.verdict !== 'incomplete');
      const groups = new Map();
      full.forEach(r => {
        const ax = r.axes || {};
        const key = `${ax.reference_conformers ?? '?'}|${ax.max_conformers ?? '?'}|${ax.minimize ? 'opt' : 'raw'}`;
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key).push(r);
      });
      const rows = [...groups.entries()].map(([k, rs]) => {
        const [rk, mc, eng] = k.split('|');
        return {
          label: `K=${rk} · C=${mc} · ${eng}`,
          n: rs.length,
          des: _median(rs.map(r => STOP(r).desired_ratio).filter(v => v != null)),
          rocs: _median(rs.map(r => STOP(r).rocs_median).filter(v => v != null)),
          c3: _median(rs.map(r => COMMON3D(r).common_rocs_mean).filter(v => v != null)),
          butina: _median(rs.map(r => STOPDIV(r).butina_desired).filter(v => v != null)),
        };
      }).sort((a, b) => (b.c3 ?? b.rocs ?? -1) - (a.c3 ?? a.rocs ?? -1)).slice(0, 12);
      return _meetingMiniTable(rows, [
        { label: 'Conformer Config', render: x => `<b>${esc(x.label)}</b>` },
        { label: 'n', num: true, render: x => x.n },
        { label: 'Desired', num: true, render: x => num(x.des, 3) },
        { label: 'Native ROCS', num: true, render: x => num(x.rocs, 3) },
        { label: 'Common 3D', num: true, render: x => `<b>${num(x.c3, 3)}</b>` },
        { label: '#Butina Des', num: true, render: x => x.butina != null ? Math.round(x.butina).toLocaleString() : '—' },
      ]);
    },
  },
  {
    id: 'step3_dissim',
    shortTitle: '3. 2D Dissimilarity',
    tag: 'Next Stage',
    title: 'Step 3. 2D Fingerprint Dissimilarity Objective (Scaffold Hopping Pressure)',
    banner: 'Once training budget and conformer settings are locked, test explicit 2D dissimilarity objectives (murcko_ecfp4, gen_murcko_ecfp4, rdkfp) calibrated strictly from prior quantiles to avoid target leakage.',
    points: [
      '<b>Zero-leakage calibration:</b> Set similarity bounds strictly from the unconditioned prior distribution rather than any held-out actives.',
      '<b>Keep β = 0.0:</b> Reward baseline shifting destabilizes multi-objective RL; compare fingerprints cleanly at <code>β = 0.0</code>.',
      '<b>Evaluate scaffold breadth:</b> Pair <code>#Scaf-Butina@0.40</code> with Common 3D ROCS to confirm 2D escape does not erode 3D pharmacophore overlap.',
    ],
    actions: [
      { label: '🎨 2D: Highlight & Color by 2D Dissimilarity', primary: true, cfg: { view: 'view-models', family: 'both', verdicts: ['clean', 'concentrated', 'collapsed', 'unlearned'], preset: 'dissim_2d_focus' } },
      { label: '📊 2D: #Scaf-Butina × ROCS', cfg: { view: 'view-models', family: 'both', verdicts: ['clean', 'concentrated'], preset: 'tradeoff_2d_scaf' } },
      { label: '📈 Matched Trends: 2D Dissimilarity Factor', cfg: { view: 'view-trends', family: 'both', trendMetric: 'scaffold_butina_desired', trendFactor: 'dissim', trendIncludeAll: true, hmRow: 'dissim', hmCol: 'epsilon' } },
    ],
    liveTitle: 'Loaded Runs with 2D Dissimilarity Active',
    liveRender: () => {
      const p2 = DATA.runs.filter(r => _isPhase2Run(r) && r.verdict !== 'pilot' && r.verdict !== 'incomplete')
        .sort((a, b) => (STOPDIV(b).scaffold_butina_desired ?? -1) - (STOPDIV(a).scaffold_butina_desired ?? -1));
      return _meetingMiniTable(p2, [
        { label: 'Run', render: r => `<a href="#" onclick="showRunModalById('${esc(r.run_id)}');return false;" style="color:var(--brand-blue);font-weight:700;text-decoration:none;">${esc(r.run_id)}</a>` },
        { label: '2D Dissim · β', render: r => _dissimBadgeHtml(r) || esc(r.factors.dissim) },
        { label: 'Verdict', render: r => `<span class="verdict-pill vp-${r.verdict}">${esc(r.verdict)}</span>` },
        { label: 'Desired', num: true, render: r => num(STOP(r).desired_ratio, 3) },
        { label: '#Butina Des', num: true, render: r => STOPDIV(r).butina_desired ?? '—' },
        { label: '#Scaf@0.40', num: true, render: r => `<b>${STOPDIV(r).scaffold_butina_desired ?? '—'}</b>` },
        { label: 'Common 3D', num: true, render: r => `<b>${num(COMMON3D(r).common_rocs_mean, 3)}</b>` },
      ]);
    },
  },
  {
    id: 'step4_weights',
    shortTitle: '4. ROCS C:S & α/β',
    tag: 'Later Stage',
    title: 'Step 4. ROCS Colour:Shape Ratio & Asymmetric Tversky (α, β) Weighting',
    banner: 'Compare colour-weighted TanimotoCombo (C:S) and asymmetric TverskyCombo (α, β) against standard 1:1 TanimotoCombo using the neutral Common Physical 3D Ruler.',
    points: [
      '<b>Why neutral re-scoring is mandatory:</b> Changing <code>C:S</code> or Tversky <code>(α, β)</code> shifts the native ROCS scale; only the shared <code>ETKDGv3 Butina K=4 C=20 fdef 1:1</code> Common Physical 3D Ruler gives an apples-to-apples comparison.',
      '<b>Tversky reference asymmetry:</b> Lowering colour <code>α</code> relaxes penalty on EGCG’s 8 phenolic −OH groups while keeping full penalty (<code>β = 1.0</code>) on unmatched candidate pharmacophores.',
    ],
    actions: [
      { label: '📏 2D Parity: Common 3D vs Native (All ROCS Weightings)', primary: true, cfg: { view: 'view-models', family: 'both', verdicts: ['clean', 'concentrated'], only3D: true, rocsWeightSlice: '', preset: 'common_vs_native' } },
      { label: '🎛️ C:S × Cα Interaction Matrix (Common 3D)', primary: true, cfg: { view: 'view-trends', family: 'both', trendMetric: 'common_rocs_mean', trendFactor: 'rocs_color_alpha', trendIncludeAll: false, hmRow: 'cs_ratio', hmCol: 'rocs_color_alpha' } },
      { label: '🧬 Cross-Model Overlap & Consensus Scaffolds', cfg: { view: 'view-crosseval', family: 'both', verdicts: ['clean', 'concentrated'] } },
    ],
    liveTitle: 'Loaded Non-1:1 ROCS Weighting & Tversky Runs',
    liveRender: () => {
      const tvRuns = DATA.runs.filter(r => _isTverskyRun(r) && r.verdict !== 'pilot' && r.verdict !== 'incomplete')
        .sort((a, b) => (COMMON3D(b).common_rocs_mean ?? -1) - (COMMON3D(a).common_rocs_mean ?? -1));
      return _meetingMiniTable(tvRuns, [
        { label: 'Run', render: r => `<a href="#" onclick="showRunModalById('${esc(r.run_id)}');return false;" style="color:var(--brand-blue);font-weight:700;text-decoration:none;">${esc(r.run_id)}</a>` },
        { label: 'ROCS C:S · α/β', render: r => `<b>${esc(_rocsWeightsTag(r))}</b>` },
        { label: 'Desired', num: true, render: r => num(STOP(r).desired_ratio, 3) },
        { label: '#Butina Des', num: true, render: r => STOPDIV(r).butina_desired ?? '—' },
        { label: '#Scaf@0.40', num: true, render: r => STOPDIV(r).scaffold_butina_desired ?? '—' },
        { label: 'Native Top-10', num: true, render: r => num(COMMON3D(r).native_rocs_mean, 3) },
        { label: 'Common 3D', num: true, render: r => `<b>${num(COMMON3D(r).common_rocs_mean, 3)}</b>` },
      ]);
    },
  },
];

function setMeetingPage(idx) {
  state.meetingPage = Math.max(0, Math.min(MEETING_PAGES.length - 1, idx));
  renderMeeting();
}

function launchMeetingAction(pageIdx, actIdx) {
  const page = MEETING_PAGES[pageIdx];
  if (!page || !page.actions || !page.actions[actIdx]) return;
  const cfg = page.actions[actIdx].cfg || {};
  if (cfg.modalRunId) {
    showRunModalById(cfg.modalRunId);
    return;
  }
  state.returnToMeetingPage = pageIdx;
  if (cfg.family) {
    state.globalFamily = cfg.family;
    if (cfg.family === 'qed' || cfg.family === 'rocs') {
      const f = DATA.families.find(x => x.key === cfg.family);
      if (f) { state.family = f; renderFamilyTabs(); }
    }
  }
  if (cfg.verdicts) {
    state.verdictsOn = new Set(cfg.verdicts);
    renderVerdictFilter();
  }
  state.paramFilters = cfg.paramFilters ? { ...cfg.paramFilters } : {};
  document.querySelectorAll('[id^="gf-"], [id^="mf-"]').forEach(el => {
    const k = el.id.slice(3);
    el.value = state.paramFilters[k] || '';
  });
  state.only3DScored = !!cfg.only3D;
  state.rocsWeightSlice = cfg.rocsWeightSlice || (cfg.onlyTversky ? 'tversky' : '');
  state.onlyTversky = state.rocsWeightSlice === 'tversky';
  state.dissimSlice = cfg.dissimSlice || (cfg.onlyPhase2 ? 'phase2' : '');
  state.onlyPhase2 = state.dissimSlice === 'phase2';
  state.anchorNeighborhoodOnly = false;
  state.searchQuery = '';
  if ($('search')) $('search').value = '';

  if (cfg.preset && MAP_PRESETS[cfg.preset]) {
    const p = MAP_PRESETS[cfg.preset];
    state.activeMapPreset = cfg.preset;
    if (p.mode) state.explorerMode = p.mode;
    state.mapX = p.x; state.mapY = p.y; state.mapZ = p.z || state.mapZ;
    state.mapColor = p.color; state.mapShape = p.shape; state.mapSize = p.size; state.mapPairBy = p.pair;
    if (p.refs !== undefined) state.mapOptRefs = p.refs;
    state.mapOptGrayDom = cfg.grayDom !== undefined ? !!cfg.grayDom : !!p.grayDom;
  } else {
    state.mapOptGrayDom = !!cfg.grayDom;
  }
  if ($('map-opt-gray-dom')) $('map-opt-gray-dom').checked = state.mapOptGrayDom;
  if (cfg.trendMetric) state.trendMetric = cfg.trendMetric;
  if (cfg.trendFactor) state.trendSelectedFactor = cfg.trendFactor;
  if (cfg.trendIncludeAll !== undefined) state.trendIncludeAll = cfg.trendIncludeAll;
  if (cfg.hmRow) state.trendHmRow = cfg.hmRow;
  if (cfg.hmCol) state.trendHmCol = cfg.hmCol;
  if (cfg.cmpA) state.cmpA = cfg.cmpA;
  if (cfg.cmpB) state.cmpB = cfg.cmpB;

  syncSliceButtons();
  computeDynamicRanks();
  switchToView(cfg.view || 'view-models');
}

function renderMeeting() {
  const host = $('meeting-shell');
  if (!host) return;
  const idx = Math.max(0, Math.min(MEETING_PAGES.length - 1, state.meetingPage));
  state.meetingPage = idx;
  const page = MEETING_PAGES[idx];

  const railHtml = `<aside class="meeting-rail" aria-label="Training roadmap">
    <div class="meeting-rail-head"><b>🗺️ Training Roadmap</b><span>${MEETING_PAGES.length} stages</span></div>
    ${MEETING_PAGES.map((p, i) => `
      <button type="button" class="meeting-nav-item ${i === idx ? 'active' : ''}" data-mpage="${i}">
        <span class="meeting-nav-num">${i + 1}</span>
        <span class="meeting-nav-body">
          <div class="meeting-nav-title">${esc(p.shortTitle)}</div>
          <div class="meeting-nav-meta">${esc(p.tag || '')} · ${(p.actions || []).length} preset${(p.actions || []).length === 1 ? '' : 's'}</div>
        </span>
      </button>`).join('')}
  </aside>`;

  const actionsHtml = (page.actions || []).map((a, ai) => `
    <button type="button" class="meeting-action-btn ${a.primary ? 'primary' : ''}" data-mact="${ai}">${esc(a.label)}</button>`).join('');

  const cardHtml = `<article class="meeting-card">
    <div class="meeting-card-top">
      <span class="meeting-pill">Roadmap · Stage ${idx + 1} / ${MEETING_PAGES.length}${page.tag ? ' · ' + esc(page.tag) : ''}</span>
      <div class="meeting-pager">
        <button type="button" class="btn sm" id="btn-meeting-prev" ${idx === 0 ? 'disabled' : ''}>← Prev</button>
        <button type="button" class="btn sm" id="btn-meeting-next" ${idx === MEETING_PAGES.length - 1 ? 'disabled' : ''}>Next →</button>
      </div>
    </div>
    <h2>${esc(page.title)}</h2>
    <div class="meeting-banner">${page.banner}</div>
    <ul class="meeting-points">${(page.points || []).map(pt => `<li>${pt}</li>`).join('')}</ul>
    <div class="meeting-actions-head">Live Interactive Presets (click to jump straight into the live Atlas)</div>
    <div class="meeting-actions">${actionsHtml}</div>
    <div class="meeting-live-box">
      <h3>${esc(page.liveTitle || 'Live Data')}</h3>
      ${page.liveRender ? page.liveRender() : ''}
    </div>
  </article>`;

  host.innerHTML = railHtml + cardHtml;
  host.querySelectorAll('[data-mpage]').forEach(btn => {
    btn.onclick = () => setMeetingPage(Number(btn.dataset.mpage));
  });
  host.querySelectorAll('[data-mact]').forEach(btn => {
    btn.onclick = () => launchMeetingAction(idx, Number(btn.dataset.mact));
  });
  if ($('btn-meeting-prev')) $('btn-meeting-prev').onclick = () => setMeetingPage(idx - 1);
  if ($('btn-meeting-next')) $('btn-meeting-next').onclick = () => setMeetingPage(idx + 1);
}

// ----------------------------------------------------------------------------- HYPERPARAMETER TRENDS (CONTROLLED MATCHED-PAIR)
const TREND_FACTORS = [
  { key: 'regime', label: 'Campaign Regime / Era', get: r => String(r.regime || 'active_butina'), order: ['active_butina', 'wave1_greedy', 'etkdg_mmff_ref', 'mmff94s', 'other_archive'] },
  { key: 'n_samples', label: 'Samples / Epoch (n_samples)', get: r => (r.axes || {}).n_samples == null ? '—' : `N=${Number((r.axes || {}).n_samples).toLocaleString()}`, order: ['N=1,000', 'N=2,500', 'N=5,000', 'N=10,000'] },
  { key: 'include_qed', label: 'Objective (QED)', get: r => (r.axes || {}).include_qed ? '+QED' : 'SA+ROCS', order: ['SA+ROCS', '+QED'] },
  { key: 'minimize', label: 'Minimization (MMFF94s)', get: r => (r.axes || {}).minimize ? 'opt' : 'raw', order: ['raw', 'opt'] },
  { key: 'epsilon', label: 'Exploration ε', get: r => (r.axes || {}).epsilon == null ? '—' : String((r.axes || {}).epsilon), order: ['0', '0.02', '0.05', '0.1', '0.15', '0.2'] },
  { key: 'reward', label: 'Reward Scheme', get: r => (r.factors || {}).reward || '—', order: ['WS', 'PRCD', 'PRTD (min)', 'PRTD (mean)', 'PRTD (mutual)', 'HARR'] },
  { key: 'reference_conformers', label: 'Ref Conformers K', get: r => (r.axes || {}).reference_conformers == null ? '—' : `K=${(r.axes || {}).reference_conformers}`, order: ['K=1', 'K=2', 'K=4', 'K=8', 'K=10', 'K=15', 'K=16'] },
  { key: 'max_conformers', label: 'Conformer Budget C', get: r => (r.axes || {}).max_conformers == null ? '—' : `C=${(r.axes || {}).max_conformers}`, order: ['C=5', 'C=10', 'C=20', 'C=30', 'C=40'] },
  { key: 'color_ff', label: 'Colour Force Field', get: r => String((r.axes || {}).color_ff || 'default'), order: ['default', 'fdef', 'oe_mills_dean'] },
  { key: 'alignment_shape_weight', label: 'Align Shape Weight w', get: r => String((r.axes || {}).alignment_shape_weight ?? 0.5), order: ['0.1', '0.2', '0.3', '0.4', '0.5', '0.7', '0.8'] },
  { key: 'cs_ratio', label: 'ROCS C:S Weight Ratio', get: r => {
      const cw = (r.axes || {}).rocs_color_weight ?? 1, sw = (r.axes || {}).rocs_shape_weight ?? 1;
      return `${Number(cw)}:${Number(sw)}`;
    }, order: ['0.8:1.2', '1:1', '1.2:0.8', '1.4:0.6'] },
  { key: 'rocs_color_alpha', label: 'ROCS Colour Tversky α', get: r => String(Number((r.axes || {}).rocs_color_alpha ?? 1)), order: ['0.2', '0.3', '0.5', '0.7', '1'] },
  { key: 'rocs_color_beta', label: 'ROCS Colour Tversky β', get: r => String(Number((r.axes || {}).rocs_color_beta ?? 1)), order: ['0.5', '0.7', '0.8', '1'] },
  { key: 'rocs_shape_alpha', label: 'ROCS Shape Tversky α', get: r => String(Number((r.axes || {}).rocs_shape_alpha ?? 1)), order: ['0.2', '0.3', '0.5', '0.7', '1'] },
  { key: 'rocs_shape_beta', label: 'ROCS Shape Tversky β', get: r => String(Number((r.axes || {}).rocs_shape_beta ?? 1)), order: ['0.5', '0.7', '0.8', '1'] },
  { key: 'dissim', label: '2D Dissim · β', get: r => (r.factors || {}).dissim || 'off', order: ['off'] },
];

const HM_FACTORS = [
  ...TREND_FACTORS,
  { key: 'geometry', label: 'Geometry (K · opt/raw)', get: r => (r.factors || {}).geometry || '—', order: ['K1 · raw', 'K1 · opt', 'K4 · raw', 'K4 · opt', 'K8 · raw', 'K16 · raw'] },
];

function _orderedLevels(vals, preferred) {
  const present = [...new Set(vals)];
  const out = (preferred || []).filter(v => present.includes(v));
  present.filter(v => !out.includes(v)).sort((a, b) => a.localeCompare(b, undefined, { numeric: true })).forEach(v => out.push(v));
  return out;
}

function renderTrends() {
  const mSel = $('trend-metric-select'), chkAll = $('chk-trend-include-all');
  if (mSel) {
    mSel.value = state.trendMetric;
    mSel.onchange = () => { state.trendMetric = mSel.value; renderTrends(); };
  }
  if (chkAll) {
    chkAll.checked = state.trendIncludeAll;
    chkAll.onchange = () => { state.trendIncludeAll = chkAll.checked; renderTrends(); };
  }

  const metricSpec = MAP_FIELDS[state.trendMetric] || MAP_FIELDS.butina_desired;
  const lowerBetter = metricSpec.dir === 'min';

  // Use global filters (except optionally include collapsed/unlearned so ε=0 collapse is visible!)
  const pool = DATA.runs.filter(r => {
    if (r.verdict === 'pilot' || r.verdict === 'incomplete') return false;
    return passesGlobalFilters(r, { ignoreVerdict: state.trendIncludeAll });
  });
  const scoredPool = pool.filter(r => {
    const v = metricSpec.get(r);
    return v != null && Number.isFinite(Number(v));
  });
  if ($('trend-scope-note')) {
    $('trend-scope-note').innerHTML = `Analyzing <b>${scoredPool.length}</b> full-scale runs (${state.globalFamily === 'both' ? 'All families' : (state.globalFamily === 'qed' ? '+QED' : 'SA+ROCS')}${state.trendIncludeAll ? ' · incl. collapsed' : ''})`;
  }

  // Helper: compute exact matched strata for one factor
  const analyzeFactor = factor => {
    // When globalFamily != 'both', ignore include_qed in strata only if factor === 'include_qed'
    const basePool = factor.key === 'include_qed'
      ? DATA.runs.filter(r => r.verdict !== 'pilot' && r.verdict !== 'incomplete' && passesGlobalFilters(r, { ignoreFamily: true, ignoreVerdict: state.trendIncludeAll }) && metricSpec.get(r) != null)
      : scoredPool;
    const otherFactors = TREND_FACTORS.filter(f => f.key !== factor.key);
    const strataMap = new Map();
    basePool.forEach(r => {
      const sig = otherFactors.map(f => f.get(r)).join(' · ');
      if (!strataMap.has(sig)) strataMap.set(sig, []);
      strataMap.get(sig).push(r);
    });

    const strata = [];
    strataMap.forEach((runsInStratum, sig) => {
      const byLevel = new Map();
      runsInStratum.forEach(r => {
        const lv = factor.get(r);
        if (!byLevel.has(lv)) byLevel.set(lv, []);
        byLevel.get(lv).push(r);
      });
      if (byLevel.size < 2) return;
      const levelStats = new Map();
      byLevel.forEach((rlist, lv) => {
        const vals = rlist.map(r => Number(metricSpec.get(r))).filter(Number.isFinite);
        const bestRun = rlist.slice().sort((a, b) => (Number(metricSpec.get(b)) - Number(metricSpec.get(a))) * (lowerBetter ? -1 : 1))[0];
        levelStats.set(lv, { med: _median(vals), n: rlist.length, col: rlist.filter(r => r.verdict === 'collapsed').length, repRun: bestRun });
      });
      strata.push({ sig, levelStats });
    });

    const allLevels = _orderedLevels(basePool.map(r => factor.get(r)), factor.order);
    const levelMedians = new Map();
    allLevels.forEach(lv => {
      const vals = strata.map(st => st.levelStats.get(lv)).filter(Boolean).map(x => x.med);
      if (vals.length) levelMedians.set(lv, _median(vals));
    });
    const rankedLevels = Array.from(levelMedians.entries())
      .sort((a, b) => lowerBetter ? a[1] - b[1] : b[1] - a[1]);
    const bestLv = rankedLevels.length ? rankedLevels[0][0] : null;
    const worstLv = rankedLevels.length > 1 ? rankedLevels[rankedLevels.length - 1][0] : null;

    // Pairwise delta across matched strata (ordered worst -> best by global rankedLevels)
    const rankOrder = rankedLevels.map(([lv]) => lv);
    const deltas = [];
    let wins = 0;
    const pairs = [];
    strata.forEach(st => {
      const rankedPresent = rankOrder.filter(lv => st.levelStats.has(lv));
      if (rankedPresent.length < 2) return;
      const aLv = (worstLv && st.levelStats.has(worstLv) && bestLv && st.levelStats.has(bestLv))
        ? worstLv
        : rankedPresent[rankedPresent.length - 1];
      const bLv = (worstLv && st.levelStats.has(worstLv) && bestLv && st.levelStats.has(bestLv))
        ? bestLv
        : rankedPresent[0];
      if (aLv === bLv) return;
      const sa = st.levelStats.get(aLv), sb = st.levelStats.get(bLv);
      const d = sb.med - sa.med;
      deltas.push(d);
      if ((lowerBetter && d < 0) || (!lowerBetter && d > 0)) wins++;
      pairs.push({ sig: st.sig, aLv, bLv, aVal: sa.med, bVal: sb.med, delta: d, runA: sa.repRun, runB: sb.repRun });
    });

    const medDelta = _median(deltas);
    const winRate = deltas.length ? (100 * wins / deltas.length) : null;
    return { factor, strata, allLevels, levelMedians, bestLv, worstLv, medDelta, winRate, nStrata: strata.length, pairs };
  };

  const results = TREND_FACTORS.map(analyzeFactor).filter(res => res.nStrata > 0);
  results.sort((a, b) => Math.abs(b.medDelta || 0) - Math.abs(a.medDelta || 0));
  if (!results.some(r => r.factor.key === state.trendSelectedFactor) && results.length) {
    state.trendSelectedFactor = results[0].factor.key;
  }

  // Panel A: Factor Effect Leaderboard
  const maxAbs = Math.max(1e-6, ...results.map(r => Math.abs(r.medDelta || 0)));
  const prec = metricSpec.prec != null ? metricSpec.prec : 2;
  $('trend-factor-table').innerHTML = results.length ? `
    <div class="scroll"><table class="data">
      <thead><tr><th>Hyperparameter</th><th>Best vs Baseline</th><th class="num">Strata</th><th class="num">Med Δ</th><th class="num">Win %</th></tr></thead>
      <tbody>${results.map(res => {
        const isAct = res.factor.key === state.trendSelectedFactor;
        const pctW = Math.max(4, Math.min(100, Math.abs(res.medDelta || 0) / maxAbs * 100));
        const good = (lowerBetter ? (res.medDelta || 0) < 0 : (res.medDelta || 0) > 0);
        const col = good ? '#10b981' : '#f43f5e';
        const dStr = res.medDelta != null ? `${res.medDelta >= 0 ? '+' : ''}${num(res.medDelta, prec)}` : '—';
        return `<tr class="factor-row${isAct ? ' active' : ''}" data-tfactor="${esc(res.factor.key)}">
          <td><b>${esc(res.factor.label)}</b></td>
          <td style="font-size:11px;color:var(--text-muted);">${esc(res.worstLv || '—')} → <b style="color:var(--text-main);">${esc(res.bestLv || '—')}</b></td>
          <td class="num">${res.nStrata}</td>
          <td class="num"><div class="delta-bar-wrap"><div class="delta-bar-track"><div class="delta-bar-fill" style="width:${pctW}%;background:${col};"></div></div><b style="color:${col};min-width:48px;text-align:right;">${dStr}</b></div></td>
          <td class="num">${res.winRate != null ? num(res.winRate, 0) + '%' : '—'}</td>
        </tr>`;
      }).join('')}</tbody>
    </table></div>` : '<p class="dim">No matched strata available under current filters.</p>';

  $('trend-factor-table').querySelectorAll('[data-tfactor]').forEach(tr => {
    tr.onclick = () => { state.trendSelectedFactor = tr.dataset.tfactor; renderTrends(); };
  });

  // Panel B: Slopegraph SVG + Pairs Table for selected factor
  const activeRes = results.find(r => r.factor.key === state.trendSelectedFactor);
  if (activeRes) {
    $('trend-slope-title').innerHTML = `<span>📉 ${esc(activeRes.factor.label)} → ${esc(metricSpec.short)}</span>
      <small style="font-size:11px;color:var(--text-muted);font-weight:normal;">${activeRes.nStrata} matched strata · click any line/pair to open in Compare</small>`;
    const lvs = activeRes.allLevels.filter(lv => activeRes.strata.some(st => st.levelStats.has(lv)));
    const allVals = activeRes.strata.flatMap(st => lvs.map(lv => st.levelStats.get(lv)).filter(Boolean).map(x => x.med));
    const W = 560, H = 260, m = { l: 58, r: 58, t: 22, b: 44 };
    const yLo = Math.min(...allVals), yHi = Math.max(...allVals);
    const yPad = (yHi - yLo) * 0.08 || 0.5;
    const yMin = yLo - yPad, yMax = yHi + yPad;
    const X = i => m.l + (lvs.length <= 1 ? (W - m.l - m.r) / 2 : i / (lvs.length - 1) * (W - m.l - m.r));
    const Y = v => H - m.b - (v - yMin) / (yMax - yMin || 1) * (H - m.t - m.b);

    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;background:var(--bg-page);border:1px solid var(--border-subtle);border-radius:8px;">`;
    [0, 0.25, 0.5, 0.75, 1].forEach(t => {
      const v = yMin + (yMax - yMin) * t;
      svg += `<line x1="${m.l}" y1="${Y(v)}" x2="${W - m.r}" y2="${Y(v)}" stroke="var(--border-subtle)"/>`;
      svg += `<text x="${m.l - 6}" y="${Y(v) + 3}" text-anchor="end" font-size="9" fill="var(--text-soft)">${num(v, prec)}</text>`;
    });

    // Individual matched strata trajectories
    activeRes.strata.forEach(st => {
      const pts = [];
      let firstRun = null, lastRun = null;
      lvs.forEach((lv, i) => {
        const cell = st.levelStats.get(lv);
        if (cell) {
          pts.push([X(i), Y(cell.med), lv, cell.med]);
          if (!firstRun) firstRun = cell.repRun;
          lastRun = cell.repRun;
        }
      });
      if (pts.length >= 2) {
        const up = pts[pts.length - 1][3] >= pts[0][3];
        const good = lowerBetter ? !up : up;
        const clickAttr = (firstRun && lastRun && firstRun.run_id !== lastRun.run_id)
          ? `onclick="comparePair('${esc(firstRun.run_id)}','${esc(lastRun.run_id)}')" style="cursor:pointer;"`
          : '';
        svg += `<polyline points="${pts.map(p => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ')}" fill="none" stroke="${good ? '#10b981' : '#f43f5e'}" stroke-width="1.35" opacity="0.34" ${clickAttr}>
          <title>Stratum: ${esc(st.sig)}\n${pts.map(p => `${p[2]}=${num(p[3], prec)}`).join(' → ')}\nClick to compare endpoints</title></polyline>`;
      }
    });

    // Per-level IQR band + bold median line
    const medPts = [], q25Pts = [], q75Pts = [];
    lvs.forEach((lv, i) => {
      const cells = activeRes.strata.map(st => st.levelStats.get(lv)).filter(Boolean);
      const q = _quantiles(cells.map(c => c.med));
      const nRuns = cells.reduce((acc, c) => acc + c.n, 0);
      const nCol = cells.reduce((acc, c) => acc + c.col, 0);
      const colPct = nRuns ? Math.round(100 * nCol / nRuns) : 0;
      if (q) {
        medPts.push([X(i), Y(q.med), q.med]);
        q25Pts.push([X(i), Y(q.q25)]);
        q75Pts.push([X(i), Y(q.q75)]);
      }
      svg += `<line x1="${X(i)}" y1="${m.t}" x2="${X(i)}" y2="${H - m.b}" stroke="var(--border-subtle)" stroke-dasharray="2 3"/>`;
      svg += `<text x="${X(i)}" y="${H - m.b + 14}" text-anchor="middle" font-size="10.5" font-weight="750" fill="var(--text-main)">${esc(lv)}</text>`;
      svg += `<text x="${X(i)}" y="${H - m.b + 26}" text-anchor="middle" font-size="8.5" fill="${colPct >= 25 ? '#dc2626' : 'var(--text-soft)'}">n=${cells.length}${colPct > 0 ? ` · ${colPct}% col` : ''}</text>`;
    });
    if (q25Pts.length >= 2) {
      const poly = q75Pts.concat(q25Pts.slice().reverse()).map(p => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ');
      svg += `<polygon points="${poly}" fill="var(--brand-blue)" opacity="0.14"/>`;
    }
    if (medPts.length >= 2) {
      svg += `<polyline points="${medPts.map(p => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ')}" fill="none" stroke="var(--brand-blue)" stroke-width="3"/>`;
    }
    medPts.forEach(([px, py, mv]) => {
      svg += `<circle cx="${px}" cy="${py}" r="5" fill="var(--brand-blue)" stroke="#fff" stroke-width="1.6"><title>Matched median: ${num(mv, prec)}</title></circle>`;
      svg += `<text x="${px}" y="${py - 9}" text-anchor="middle" font-size="9.5" font-weight="800" fill="var(--text-main)">${num(mv, prec)}</text>`;
    });
    svg += `</svg>`;
    $('trend-slope-svg').innerHTML = svg;

    // Matched pairs table
    const sortedPairs = activeRes.pairs.slice().sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta)).slice(0, 25);
    $('trend-pairs-table').innerHTML = sortedPairs.length ? `<table class="data">
      <thead><tr><th>Matched Background Config</th><th>Change</th><th class="num">A → B</th><th class="num">Δ</th><th></th></tr></thead>
      <tbody>${sortedPairs.map(pr => {
        const good = lowerBetter ? pr.delta < 0 : pr.delta > 0;
        return `<tr>
          <td style="font-size:10.5px;color:var(--text-muted);max-width:240px;overflow:hidden;text-overflow:ellipsis;" title="${esc(pr.sig)}">${esc(pr.sig)}</td>
          <td>${esc(pr.aLv)} → <b>${esc(pr.bLv)}</b></td>
          <td class="num">${num(pr.aVal, prec)} → <b>${num(pr.bVal, prec)}</b></td>
          <td class="num ${good ? 'cell-good' : 'cell-warn'}">${pr.delta >= 0 ? '+' : ''}${num(pr.delta, prec)}</td>
          <td><button type="button" class="btn sm" onclick="comparePair('${esc(pr.runA.run_id)}','${esc(pr.runB.run_id)}')">⚖️</button></td>
        </tr>`;
      }).join('')}</tbody></table>` : '';
  } else {
    $('trend-slope-svg').innerHTML = '<p class="dim">Select a factor on the left.</p>';
    $('trend-pairs-table').innerHTML = '';
  }

  // Panel C: 2D Hyperparameter Interaction Matrix
  const rowSel = $('trend-hm-row'), colSel = $('trend-hm-col');
  if (rowSel && !rowSel.options.length) {
    const opts = HM_FACTORS.map(f => `<option value="${esc(f.key)}">${esc(f.label)}</option>`).join('');
    rowSel.innerHTML = opts;
    colSel.innerHTML = opts;
  }
  if (rowSel) {
    rowSel.value = state.trendHmRow;
    colSel.value = state.trendHmCol;
    rowSel.onchange = () => { state.trendHmRow = rowSel.value; renderTrends(); };
    colSel.onchange = () => { state.trendHmCol = colSel.value; renderTrends(); };
  }
  document.querySelectorAll('[data-hm]').forEach(btn => {
    const [rk, ck] = btn.dataset.hm.split(',');
    btn.classList.toggle('active', state.trendHmRow === rk && state.trendHmCol === ck);
    btn.onclick = () => { state.trendHmRow = rk; state.trendHmCol = ck; renderTrends(); };
  });

  const rf = HM_FACTORS.find(f => f.key === state.trendHmRow) || HM_FACTORS[3];
  const cf = HM_FACTORS.find(f => f.key === state.trendHmCol) || HM_FACTORS[2];
  const hmPool = (rf.key === 'include_qed' || cf.key === 'include_qed')
    ? DATA.runs.filter(r => r.verdict !== 'pilot' && r.verdict !== 'incomplete' && passesGlobalFilters(r, { ignoreFamily: true, ignoreVerdict: state.trendIncludeAll }) && metricSpec.get(r) != null)
    : scoredPool;
  const rLevels = _orderedLevels(hmPool.map(r => rf.get(r)), rf.order);
  const cLevels = _orderedLevels(hmPool.map(r => cf.get(r)), cf.order);
  const cells = new Map();
  hmPool.forEach(r => {
    const k = `${rf.get(r)}|||${cf.get(r)}`;
    if (!cells.has(k)) cells.set(k, []);
    cells.get(k).push(r);
  });
  const cellMeds = [];
  cells.forEach(list => {
    const m = _median(list.map(r => Number(metricSpec.get(r))).filter(Number.isFinite));
    if (m != null) cellMeds.push(m);
  });
  const hmMin = cellMeds.length ? Math.min(...cellMeds) : 0;
  const hmMax = cellMeds.length ? Math.max(...cellMeds) : 1;

  let hmHtml = `<table class="hm-inter-table"><thead><tr><th>${esc(rf.label)} \\ ${esc(cf.label)}</th>${cLevels.map(c => `<th>${esc(c)}</th>`).join('')}</tr></thead><tbody>`;
  rLevels.forEach(rl => {
    hmHtml += `<tr><th style="text-align:left;">${esc(rl)}</th>`;
    cLevels.forEach(cl => {
      const list = cells.get(`${rl}|||${cl}`) || [];
      if (!list.length) { hmHtml += `<td style="color:var(--text-soft);">—</td>`; return; }
      const vals = list.map(r => Number(metricSpec.get(r))).filter(Number.isFinite);
      const med = _median(vals);
      const nClean = list.filter(r => r.verdict === 'clean').length;
      const nConc = list.filter(r => r.verdict === 'concentrated').length;
      const nCol = list.filter(r => r.verdict === 'collapsed').length;
      const best = list.slice().sort((a, b) => (Number(metricSpec.get(b)) - Number(metricSpec.get(a))) * (lowerBetter ? -1 : 1))[0];
      const normT = (med - hmMin) / (hmMax - hmMin || 1);
      const goodT = lowerBetter ? (1 - normT) : normT;
      const bg = `rgba(16,185,129,${(0.08 + 0.42 * goodT).toFixed(2)})`;
      hmHtml += `<td class="hm-inter-cell" style="background:${bg};" title="${esc(rl)} × ${esc(cl)} (n=${list.length})\nMedian ${esc(metricSpec.short)}: ${num(med, prec)}\nBest run: ${esc(best.run_id)} (click to inspect)" onclick="showRunModalById('${esc(best.run_id)}')">
        <div class="hm-cell-val">${num(med, prec)}</div>
        <div class="hm-cell-sub">n=${list.length}${nCol ? ` · ${nCol} col` : ''}</div>
        <div class="hm-cell-bar">
          <span style="width:${100 * nClean / list.length}%;background:#16a34a;"></span>
          <span style="width:${100 * nConc / list.length}%;background:#d97706;"></span>
          <span style="width:${100 * nCol / list.length}%;background:#dc2626;"></span>
        </div>
      </td>`;
    });
    hmHtml += `</tr>`;
  });
  hmHtml += `</tbody></table>`;
  $('trend-heatmap').innerHTML = hmHtml;
}

