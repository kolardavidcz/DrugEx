const DATA = JSON.parse(document.getElementById('atlas-data').textContent);
const $ = id => document.getElementById(id);
const esc = v => String(v ?? '—').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const num = (v, d=2) => (v == null || Number.isNaN(v)) ? '—' : Number(v).toFixed(d);
const VERDICTS = ['collapsed','concentrated','clean','unlearned','pilot','incomplete'];
const VCOLOR = { collapsed:'#dc2626', concentrated:'#d97706', clean:'#16a34a', unlearned:'#4f46e5', pilot:'#94a3b8', incomplete:'#94a3b8' };

// The stop arm is the live policy and the only thing judged; every metric below reads it.
const STOP = r => (r.arms || {}).stop || {};
const PRIOR = r => (r.arms || {}).prior || {};
const BEST = r => (r.arms || {}).best || {};
const STOPDIV = r => ((r.diversity || {}).arms || {}).stop || {};
const PRIORDIV = r => ((r.diversity || {}).arms || {}).prior || {};
const MEDCHEM = r => r.medchem || {};
const COMMON3D = r => r.common_3d || {};
const SCAF_VOCAB = DATA.scaffold_vocab || [];
const SVG_BY_SMILES = smi => (smi && DATA.svgs && DATA.svgs[smi]) || '';
const MOL_SVG = m => (m && (SVG_BY_SMILES(m.smiles) || m.svg)) || '';
const ROCS_GAIN = r => {
  const s = STOP(r).rocs_median, p = PRIOR(r).rocs_median;
  return (s != null && p != null) ? (s - p) : null;
};
const DESIRED_GAIN = r => {
  const s = STOP(r).desired_ratio, p = PRIOR(r).desired_ratio;
  return (s != null && p != null) ? (s - p) : null;
};

const RANK_CRITERIA = {
  butina_desired: {
    label: '#Butina Desired (Tc≥0.40)',
    get: r => STOPDIV(r).butina_desired,
    fmt: v => v == null ? '—' : Math.round(v).toLocaleString(),
  },
  scaffold_butina_desired: {
    label: '#Scaf-Butina@0.40',
    get: r => STOPDIV(r).scaffold_butina_desired,
    fmt: v => v == null ? '—' : Math.round(v).toLocaleString(),
  },
  csk_desired: {
    label: '#CSK Desired (Generic)',
    get: r => STOPDIV(r).csk_desired,
    fmt: v => v == null ? '—' : Math.round(v).toLocaleString(),
  },
  sed_csk_desired: {
    label: 'SED CSK (Desired)',
    get: r => STOPDIV(r).sed_csk_desired,
    fmt: v => num(v, 3),
  },
  rocs_median: {
    label: 'ROCS Median',
    get: r => STOP(r).rocs_median,
    fmt: v => num(v, 3),
  },
  rocs_gain: {
    label: 'ROCS Improvement (Stop − Prior)',
    get: r => ROCS_GAIN(r),
    fmt: v => (v >= 0 ? '+' : '') + num(v, 3),
  },
  desired: {
    label: 'Desired Ratio (stop)',
    get: r => STOP(r).desired_ratio,
    fmt: v => num(v, 3),
  },
  common_rocs_mean: {
    label: 'Common 3D ROCS (Top-10 Mean)',
    get: r => COMMON3D(r).common_rocs_mean,
    fmt: v => num(v, 3),
  },
  butina_all: {
    label: '#Butina All (Tc≥0.40)',
    get: r => STOPDIV(r).butina_all,
    fmt: v => v == null ? '—' : Math.round(v).toLocaleString(),
  },
  butina_unfolded_desired: {
    label: '#Butina Unf@0.30',
    get: r => STOPDIV(r).butina_unfolded_desired,
    fmt: v => v == null ? '—' : Math.round(v).toLocaleString(),
  },
  eff_scaffolds: {
    label: 'Effective Scaffolds',
    get: r => STOPDIV(r).effective_scaffolds,
    fmt: v => v == null ? '—' : Math.round(v).toLocaleString(),
  },
  desired_gain: {
    label: 'Desired Improvement (Stop − Prior)',
    get: r => DESIRED_GAIN(r),
    fmt: v => (v >= 0 ? '+' : '') + num(v, 3),
  },
};

const AXES_KEYS = [
  'n_samples', 'scheme', 'prtd_distance_metric', 'epsilon', 'minimize',
  'reference_conformers', 'max_conformers', 'color_ff',
  'alignment_shape_weight', 'rocs_shape_weight', 'rocs_color_weight',
  'rocs_shape_alpha', 'rocs_shape_beta', 'rocs_color_alpha', 'rocs_color_beta',
  'beta', 'dissim_fp',
];
const BASELINE_ANCHOR = {
  reference_conformers: 1,
  minimize: false,
  max_conformers: 20,
  epsilon: 0.1,
  color_ff: 'default',
  alignment_shape_weight: 0.5,
};

function _csRatio(r) {
  const ax = r.axes || {};
  const cw = Number(ax.rocs_color_weight ?? 1);
  const sw = Number(ax.rocs_shape_weight ?? 1);
  return `${cw}:${sw}`;
}

function _isTverskyRun(r) {
  const ax = r.axes || {};
  return (
    Number(ax.rocs_color_weight ?? 1) !== 1
    || Number(ax.rocs_shape_weight ?? 1) !== 1
    || Number(ax.rocs_shape_alpha ?? 1) !== 1
    || Number(ax.rocs_shape_beta ?? 1) !== 1
    || Number(ax.rocs_color_alpha ?? 1) !== 1
    || Number(ax.rocs_color_beta ?? 1) !== 1
  );
}

function _rocsWeightsTag(r) {
  const ax = r.axes || {};
  const cw = Number(ax.rocs_color_weight ?? 1), sw = Number(ax.rocs_shape_weight ?? 1);
  const sa = Number(ax.rocs_shape_alpha ?? 1), sb = Number(ax.rocs_shape_beta ?? 1);
  const ca = Number(ax.rocs_color_alpha ?? 1), cb = Number(ax.rocs_color_beta ?? 1);
  if (cw === 1 && sw === 1 && sa === 1 && sb === 1 && ca === 1 && cb === 1) return '1:1 · Tanimoto';
  const bits = [`CS ${cw}:${sw}`];
  if (sa !== 1 || sb !== 1) bits.push(`S(${sa},${sb})`);
  if (ca !== 1 || cb !== 1) bits.push(`C(${ca},${cb})`);
  return bits.join(' · ');
}

function _hasDissim(r) {
  const fp = (r.axes || {}).dissim_fp;
  return !!(fp && fp !== 'off' && fp !== 'None' && fp !== 'none');
}

function _isPhase2Run(r) {
  return _hasDissim(r) || Number((r.axes || {}).beta || 0) > 0;
}

function _dissimHaloColor(r) {
  const fp = (r.axes || {}).dissim_fp;
  if (fp === 'murcko_ecfp4') return '#0d9488';
  if (fp === 'gen_murcko_ecfp4') return '#0284c7';
  if (fp === 'murcko_ecfp6') return '#059669';
  if (fp === 'gen_murcko_ecfp6') return '#2563eb';
  if (fp === 'gen_murcko_mcs') return '#d97706';
  if (fp === 'rdkfp') return '#7c3aed';
  return '#f59e0b';
}

function _dissimBadgeHtml(r) {
  const ax = r.axes || {};
  const out = [];
  if (ax.dissim_fp === 'murcko_ecfp4') out.push('<span class="dissim-pill dp-mur" title="2D dissimilarity reward: murcko_ecfp4">2D:murcko</span>');
  else if (ax.dissim_fp === 'rdkfp') out.push('<span class="dissim-pill dp-rdk" title="2D dissimilarity reward: rdkfp">2D:rdkfp</span>');
  else if (_hasDissim(r)) out.push(`<span class="dissim-pill dp-mur">2D:${esc(ax.dissim_fp)}</span>`);
  if (Number(ax.beta || 0) > 0) out.push(`<span class="dissim-pill dp-beta" title="DrugEx reward baseline shift β">β=${esc(ax.beta)}</span>`);
  return out.join(' ');
}

function _normAxis(ax, k) {
  const a = ax || {};
  const v = a[k];
  if (k === 'prtd_distance_metric') return a.scheme === 'PRTD' ? String(v || 'min') : '—';
  if (
    k === 'rocs_shape_weight' || k === 'rocs_color_weight'
    || k === 'rocs_shape_alpha' || k === 'rocs_shape_beta'
    || k === 'rocs_color_alpha' || k === 'rocs_color_beta'
  ) {
    return String(v == null ? 1 : Number(v));
  }
  if (k === 'beta') return String(v == null ? 0 : Number(v));
  if (k === 'dissim_fp') return (!v || v === 'off' || v === 'None') ? 'none' : String(v);
  return String(v);
}

function _axesDiff(axA, axB) {
  const diffs = [];
  for (const k of AXES_KEYS) {
    if (_normAxis(axA, k) !== _normAxis(axB, k)) diffs.push(k);
  }
  return diffs;
}

function getOneHopNeighbors(run) {
  if (!run) return [];
  const ax = run.axes || {};
  const out = [];
  for (const r2 of DATA.runs) {
    if (r2.run_id === run.run_id || r2.family_key !== run.family_key) continue;
    if ((r2.regime || 'active_butina') !== (run.regime || 'active_butina')) continue;
    if (r2.verdict === 'pilot' || r2.verdict === 'incomplete') continue;
    const diffs = _axesDiff(ax, r2.axes);
    if (diffs.length === 1) {
      const axis = diffs[0];
      out.push({ run: r2, axis, fromVal: ax[axis], toVal: (r2.axes || {})[axis] });
    }
  }
  return out;
}

function computeDynamicRanks() {
  const unmedallable = new Set(['collapsed', 'pilot', 'incomplete']);
  const filtered = DATA.runs.filter(r => passesGlobalFilters(r));
  const eligible = filtered.filter(r => !unmedallable.has(r.verdict));

  DATA.runs.forEach(r => {
    delete r.rank;
    delete r.rankScore;
    r.criteriaRanks = {};
  });

  state.top5ByCriterion = {};
  for (const [critKey, critSpec] of Object.entries(RANK_CRITERIA)) {
    const byFamily = new Map();
    eligible.forEach(r => {
      const score = critSpec.get(r);
      if (score == null || Number.isNaN(score)) return;
      const fk = r.family_key || 'rocs';
      if (!byFamily.has(fk)) byFamily.set(fk, []);
      byFamily.get(fk).push({ run: r, score });
    });
    const famTop = {};
    byFamily.forEach((list, fk) => {
      list.sort((a, b) => b.score - a.score);
      famTop[fk] = list.slice(0, 5).map((entry, idx) => {
        const rank = idx + 1;
        entry.run.criteriaRanks[critKey] = rank;
        return { rank, run: entry.run, score: entry.score };
      });
    });
    state.top5ByCriterion[critKey] = famTop;
  }

  const activeKey = RANK_CRITERIA[state.rankCriterion] ? state.rankCriterion : 'desired';
  const activeSpec = RANK_CRITERIA[activeKey];
  eligible.forEach(r => {
    const score = activeSpec.get(r);
    if (score != null && !Number.isNaN(score)) r.rankScore = score;
  });
  const activeTop = state.top5ByCriterion[activeKey] || {};
  Object.values(activeTop).forEach(entries => {
    entries.forEach(({ rank, run, score }) => {
      run.rank = rank;
      run.rankScore = score;
    });
  });
}

function computeRunInsights() {
  const crit = RANK_CRITERIA[state.rankCriterion] || RANK_CRITERIA.desired;
  const anchorKeys = Object.keys(BASELINE_ANCHOR);
  DATA.runs.forEach(r => {
    const ax = r.axes || {};
    const bDiffs = anchorKeys.filter(k => String(ax[k]) !== String(BASELINE_ANCHOR[k]));
    r.baselineDist = (ax.scheme === 'WS' || ax.scheme === 'PRCD') ? bDiffs.length : 99;
    r.isBaselineAnchor = r.baselineDist === 0;
    delete r.beatenByOne;
    r.isLocalOptimum = false;
  });

  const active = DATA.runs.filter(r => r.verdict !== 'pilot' && r.verdict !== 'incomplete');
  for (const r of active) {
    const score = crit.get(r);
    if (score == null || Number.isNaN(score)) continue;
    let bestImp = null;
    for (const r2 of active) {
      if (r2.run_id === r.run_id || r2.family_key !== r.family_key || r2.verdict === 'collapsed') continue;
      if ((r2.regime || 'active_butina') !== (r.regime || 'active_butina')) continue;
      const s2 = crit.get(r2);
      if (s2 == null || Number.isNaN(s2) || s2 <= score + 1e-9) continue;
      const diffs = _axesDiff(r.axes, r2.axes);
      if (diffs.length === 1) {
        const delta = s2 - score;
        if (!bestImp || delta > bestImp.delta) {
          const axis = diffs[0];
          bestImp = {
            axis,
            fromVal: (r.axes || {})[axis],
            toVal: (r2.axes || {})[axis],
            betterRunId: r2.run_id,
            betterScore: s2,
            delta,
          };
        }
      }
    }
    if (bestImp) r.beatenByOne = bestImp;
    else if (r.verdict !== 'collapsed') r.isLocalOptimum = true;
  }
}

// Application state
const state = {
  view: 'view-models',
  meetingPage: 0,
  returnToMeetingPage: null,
  layerOrder: [...DATA.default_layers],
  activeLayers: new Set(DATA.default_layers),
  collapsedPaths: new Set(),
  treeCompact: false,
  treeSort: 'param',
  treeEdgeColor: 'instability',
  treePinAnchorId: null,
  layout: 'lr',
  family: DATA.families.find(f => f.key === 'qed') || DATA.families[0],
  globalFamily: 'both',
  zoom: 1, pan: {x:0, y:0},
  searchQuery: '',
  // Default to all full-scale judged runs (clean, concentrated, collapsed, unlearned — excludes pilot & incomplete)
  verdictsOn: new Set(['clean', 'concentrated', 'collapsed', 'unlearned']),
  rankCriterion: 'butina_desired',
  top5ByCriterion: {},
  highlightGrayLow: false,
  highlightBlackAnchor: true,
  anchorNeighborhoodOnly: false,
  only3DScored: false,
  onlyTversky: false,
  rocsWeightSlice: '',
  onlyPhase2: false,
  dissimSlice: '',
  showArchived: false,
  regimeSlice: 'active',
  paramFilters: {},
  tableKey: 'butina_desired', tableDesc: true,
  // 2D / 3D Explorer state (defaults to 2D #Butina Desired × ROCS Median; 3D Cube optional)
  explorerMode: '2d',
  activeMapPreset: 'tradeoff_2d_rocs_circ',
  mapX: 'butina_desired', mapY: 'rocs', mapZ: 'desired',
  mapColor: 'epsilon',
  mapShape: 'family',
  mapSize: 'desired',
  mapPairBy: 'none',
  mapOptFrontier: true,
  mapOptGrayDom: false,
  mapOptHiDissim: true,
  mapOptRefs: true,
  mapOptCentroids: false,
  mapOptJitter: true,
  mapPinA: null, mapPinB: null,
  rotYaw: -0.68, rotPitch: 0.44, zoom3d: 1.0, show3dStems: true,
  // Hyperparameter Trends state
  trendMetric: 'butina_desired',
  trendIncludeAll: true,
  trendSelectedFactor: 'n_samples',
  trendHmRow: 'n_samples',
  trendHmCol: 'epsilon',
  // Cross-Model & Scaffolds state
  ceScafTab: 'consensus',
  // Comparator state
  cmpA: null, cmpB: null,
  // Modal state
  modalScafMode: 'rocs',
};

function passesRegimeFilter(r) {
  if (!state.showArchived && r.archived) return false;
  const reg = state.regimeSlice || (state.showArchived ? 'all' : 'active');
  if (reg === 'active') return !r.archived;
  if (reg !== 'all') return (r.regime || 'active_butina') === reg;
  return true;
}

function passesGlobalFilters(r, { ignoreFamily = false, ignoreVerdict = false } = {}) {
  if (!passesRegimeFilter(r)) return false;
  if (!ignoreVerdict && !state.verdictsOn.has(r.verdict)) return false;
  if (!ignoreFamily && state.globalFamily !== 'both' && r.family_key !== state.globalFamily) return false;
  if (state.anchorNeighborhoodOnly && r.baselineDist > 1) return false;
  if (state.only3DScored && COMMON3D(r).common_rocs_mean == null) return false;
  const rws = state.rocsWeightSlice || (state.onlyTversky ? 'tversky' : '');
  if (rws === 'std' && _isTverskyRun(r)) return false;
  if (rws === 'tversky' && !_isTverskyRun(r)) return false;
  if (rws === 'cs:1.2:0.8' && _csRatio(r) !== '1.2:0.8') return false;
  if (rws === 'cs:1.4:0.6' && _csRatio(r) !== '1.4:0.6') return false;
  if (rws === 'ca:0.7' && Number((r.axes || {}).rocs_color_alpha ?? 1) !== 0.7) return false;
  if (rws === 'ca:0.5' && Number((r.axes || {}).rocs_color_alpha ?? 1) !== 0.5) return false;
  if (rws === 'ca:0.3' && Number((r.axes || {}).rocs_color_alpha ?? 1) !== 0.3) return false;
  if (rws === 'ca:0.2' && Number((r.axes || {}).rocs_color_alpha ?? 1) !== 0.2) return false;
  const ds = state.dissimSlice || (state.onlyPhase2 ? 'phase2' : '');
  if (ds === 'any_dissim' && !_hasDissim(r)) return false;
  if (ds === 'off' && _isPhase2Run(r)) return false;
  if (ds === 'phase2' && !_isPhase2Run(r)) return false;
  if (ds === 'beta20' && !(Number((r.axes || {}).beta || 0) > 0)) return false;
  if (ds && !['any_dissim', 'off', 'phase2', 'beta20'].includes(ds) && (r.axes || {}).dissim_fp !== ds) return false;
  for (const [k, v] of Object.entries(state.paramFilters)) {
    if (!v) continue;
    if (ignoreFamily && k === 'include_qed') continue;
    const normVal = (
      k === 'rocs_shape_weight' || k === 'rocs_color_weight'
      || k === 'rocs_shape_alpha' || k === 'rocs_shape_beta'
      || k === 'rocs_color_alpha' || k === 'rocs_color_beta'
    ) ? String(Number((r.axes || {})[k] ?? 1)) : String((r.axes || {})[k]);
    if (normVal !== v) return false;
  }
  return true;
}

function syncSliceButtons() {
  const tog = (id, on) => { const el = $(id); if (el) el.classList.toggle('active', !!on); };
  const isFullJudged = state.verdictsOn.has('clean') && state.verdictsOn.has('concentrated')
    && state.verdictsOn.has('collapsed') && state.verdictsOn.has('unlearned')
    && !state.verdictsOn.has('pilot') && !state.verdictsOn.has('incomplete');
  tog('btn-slice-cleanconc', isFullJudged);
  const nArch = DATA.runs.filter(r => r.archived).length;
  const archBtn = $('btn-toggle-archived');
  const regEl = $('slice-regime');
  if (archBtn) {
    archBtn.style.display = nArch > 0 ? '' : 'none';
    archBtn.classList.toggle('active', !!state.showArchived);
    archBtn.textContent = state.showArchived ? `📦 Archived ON (${nArch})` : `📦 + Archived (${nArch})`;
  }
  if (regEl) {
    regEl.style.display = nArch > 0 ? '' : 'none';
    regEl.value = state.regimeSlice || (state.showArchived ? 'all' : 'active');
    regEl.classList.toggle('active', state.regimeSlice !== 'active');
  }
  tog('btn-slice-fdef', state.paramFilters.color_ff === 'fdef');
  tog('btn-slice-raw', state.paramFilters.minimize === 'false');
  tog('btn-slice-opt', state.paramFilters.minimize === 'true');
  tog('btn-slice-k4', state.paramFilters.reference_conformers === '4');
  tog('btn-slice-c20', state.paramFilters.max_conformers === '20');
  tog('btn-slice-prtd', state.paramFilters.scheme === 'PRTD');
  tog('btn-slice-3d', state.only3DScored);
  tog('btn-slice-tversky', state.rocsWeightSlice === 'tversky' || state.onlyTversky);
  const rwsEl = $('slice-rocs-weights');
  if (rwsEl) {
    rwsEl.value = state.rocsWeightSlice || '';
    rwsEl.classList.toggle('active', !!state.rocsWeightSlice);
  }
  tog('btn-slice-phase2', state.dissimSlice === 'phase2' || state.onlyPhase2);
  const dsEl = $('slice-dissim');
  if (dsEl) {
    dsEl.value = state.dissimSlice || (state.onlyPhase2 ? 'phase2' : '');
    dsEl.classList.toggle('active', !!dsEl.value);
  }
  tog('btn-slice-anchor-nbhd', state.anchorNeighborhoodOnly);
  document.querySelectorAll('#global-family-seg .seg-btn').forEach(b => {
    b.classList.toggle('active', b.dataset.gfam === state.globalFamily);
  });
}

function updateHeaderCounts() {
  const pool = DATA.runs.filter(r => passesRegimeFilter(r));
  const nQed = pool.filter(r => r.family_key === 'qed').length;
  const nRocs = pool.filter(r => r.family_key === 'rocs').length;
  document.querySelectorAll('#global-family-seg .seg-btn').forEach(b => {
    if (b.dataset.gfam === 'qed') b.textContent = `+QED (${nQed})`;
    else if (b.dataset.gfam === 'rocs') b.textContent = `SA+ROCS (${nRocs})`;
    else if (b.dataset.gfam === 'both') b.textContent = `All (${pool.length})`;
  });
  renderKPIs(pool);
}

function refreshActiveView() {
  syncSliceButtons();
  updateHeaderCounts();
  computeDynamicRanks();
  if (state.view === 'view-meeting') renderMeeting();
  if (state.view === 'view-models') renderModelsView();
  if (state.view === 'view-trends') renderTrends();
  if (state.view === 'view-crosseval') renderCrossEval();
  if (state.view === 'view-table') renderTable();
  if (state.view === 'view-compare') renderComparator();
  if (state.view === 'view-tree') renderTree();
}

function renderGlobalFilters() {
  const axesList = [
    'n_samples', 'scheme', 'epsilon', 'minimize', 'reference_conformers', 'max_conformers',
    'color_ff', 'alignment_shape_weight', 'rocs_color_weight', 'rocs_shape_weight',
    'rocs_color_alpha', 'rocs_color_beta', 'rocs_shape_alpha', 'rocs_shape_beta',
    'dissim_fp', 'beta', 'include_qed',
  ];
  const labels = {
    n_samples: 'n_samples', scheme: 'scheme', epsilon: 'ε', minimize: 'min', reference_conformers: 'K',
    max_conformers: 'C', color_ff: 'color_ff', alignment_shape_weight: 'w',
    rocs_color_weight: 'C_w', rocs_shape_weight: 'S_w',
    rocs_color_alpha: 'Cα', rocs_color_beta: 'Cβ',
    rocs_shape_alpha: 'Sα', rocs_shape_beta: 'Sβ',
    dissim_fp: '2D dissim', beta: 'β', include_qed: 'QED',
  };
  const rocsDefaultOne = new Set([
    'rocs_color_weight', 'rocs_shape_weight',
    'rocs_color_alpha', 'rocs_color_beta',
    'rocs_shape_alpha', 'rocs_shape_beta',
  ]);
  const container = $('global-param-filters');
  if (!container) return;
  container.innerHTML = axesList.map(a =>
    `<label>${labels[a]}: <select id="gf-${a}"><option value="">all</option></select></label>`
  ).join('');
  axesList.forEach(a => {
    const sel = $('gf-' + a);
    const rawVals = DATA.runs.map(r => rocsDefaultOne.has(a) ? Number((r.axes || {})[a] ?? 1) : (r.axes || {})[a]);
    const vals = [...new Set(rawVals)].filter(v => v != null)
      .sort((x, y) => {
        const nx = parseFloat(x), ny = parseFloat(y);
        return (!Number.isNaN(nx) && !Number.isNaN(ny)) ? nx - ny : String(x).localeCompare(String(y));
      });
    vals.forEach(v => {
      const opt = document.createElement('option'); opt.value = String(v);
      opt.textContent = a === 'include_qed' ? (v ? 'True (+QED)' : 'False (ROCS)') : String(v);
      sel.appendChild(opt);
    });
    sel.value = state.paramFilters[a] || '';
    sel.onchange = () => {
      state.paramFilters[a] = sel.value;
      const mf = $('mf-' + a);
      if (mf) mf.value = sel.value;
      refreshActiveView();
    };
  });
}

function collapseTreeToDepth(targetDepth) {
  state.collapsedPaths.clear();
  if (targetDepth >= 99) return;
  const activeLayers = state.layerOrder.filter(id => state.activeLayers.has(id));
  const runs = DATA.runs.filter(r => r.family_key === state.family.key && passesGlobalFilters(r, { ignoreFamily: true }));
  (function walkCollapse(subRuns, idx, prefix) {
    if (idx >= activeLayers.length) return;
    const lid = activeLayers[idx];
    const vals = [...new Set(subRuns.map(r => (r.factors && r.factors[lid]) ?? '—'))];
    vals.forEach(v => {
      const p = `${prefix}/${lid}=${v}`;
      if (idx + 1 >= targetDepth) state.collapsedPaths.add(p);
      else walkCollapse(subRuns.filter(r => ((r.factors && r.factors[lid]) ?? '—') === v), idx + 1, p);
    });
  })(runs, 0, state.family.key);
}

function init() {
  computeDynamicRanks();
  computeRunInsights();
  updateHeaderCounts();
  renderFloorControls();
  renderVerdictFilter();
  renderGlobalFilters();
  renderFamilyTabs();
  renderConstants();
  collapseTreeToDepth(2);
  setupNavigation();
  setupEvents();
  syncSliceButtons();
  renderModelsView();
  syncReturnPill();
  renderFooter();
}

// ----------------------------------------------------------------------------- Navigation
function syncReturnPill() {
  const pill = $('btn-back-meeting');
  if (!pill) return;
  if (state.returnToMeetingPage != null && state.view !== 'view-meeting') {
    pill.textContent = `← Back to Roadmap (Stage ${state.returnToMeetingPage + 1}/${MEETING_PAGES.length})`;
    pill.style.display = 'inline-flex';
  } else {
    pill.style.display = 'none';
  }
}

function switchToView(targetView) {
  state.view = targetView;
  document.querySelectorAll('.nav-tab').forEach(t => {
    t.classList.toggle('active', t.getAttribute('data-view') === targetView);
  });
  document.querySelectorAll('section.view').forEach(s => {
    s.classList.toggle('active', s.id === targetView);
  });
  syncReturnPill();
  if (targetView === 'view-meeting') renderMeeting();
  else if (targetView === 'view-models') renderModelsView();
  else if (targetView === 'view-trends') renderTrends();
  else if (targetView === 'view-crosseval') renderCrossEval();
  else if (targetView === 'view-compare') renderComparator();
  else if (targetView === 'view-table') renderTable();
  else if (targetView === 'view-tree') renderTree({ center: true });
  else if (targetView === 'view-rebuild') renderRebuild();
}

function setupNavigation() {
  const nRebuild = DATA.runs.filter(r => r.missing && r.missing.length).length;
  const rbBtn = $('nav-rebuild-btn');
  if (rbBtn) {
    if (nRebuild === 0) rbBtn.style.display = 'none';
    else rbBtn.textContent = `🛠️ Rebuild (${nRebuild})`;
  }
  document.querySelectorAll('.nav-tab').forEach(tab => {
    tab.onclick = () => {
      const targetView = tab.getAttribute('data-view');
      if (targetView === 'view-meeting') state.returnToMeetingPage = null;
      switchToView(targetView);
    };
  });

  // Dark/Light toggle
  $('btn-theme-toggle').onclick = () => {
    const root = document.documentElement;
    const current = root.getAttribute('data-theme');
    const next = current === 'dark' ? 'light' : 'dark';
    root.setAttribute('data-theme', next);
    if (state.view === 'view-models' && state.explorerMode === '3d') drawScatter3D();
  };
}

// ----------------------------------------------------------------------------- KPIs & Header
function renderKPIs(pool) {
  const runs = pool || DATA.runs.filter(r => passesRegimeFilter(r));
  const nClean = runs.filter(r => r.verdict === 'clean').length;
  const n3d = runs.filter(r => COMMON3D(r).common_rocs_mean != null).length;
  const nFrontier = runs.filter(r => r.frontier).length;
  const pills = [
    [`${runs.length}`, state.showArchived ? 'runs (incl. arch)' : 'active runs', ''],
    [`${nClean}`, 'clean', 'green'],
    [`${n3d}`, '3D-scored', 'indigo'],
    [`${nFrontier}`, 'Pareto ★', 'amber'],
  ];
  $('kpis').innerHTML = pills.map(([val, label, cls]) =>
    `<span class="kpi-pill"><b class="${cls}">${val}</b> ${label}</span>`
  ).join('');
}

