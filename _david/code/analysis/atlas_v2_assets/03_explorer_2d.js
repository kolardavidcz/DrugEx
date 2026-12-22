// ----------------------------------------------------------------------------- COLLAPSE MAP VIEW
const PARAM_ORDERS = {
  n_samples: [1000, 2500, 5000, 10000],
  epsilon: [0, 0.02, 0.05, 0.1, 0.15, 0.2],
  scheme: ['PRCD', 'WS', 'HARR', 'PRTD'],
  max_conformers: [5, 10, 20, 30, 40],
  reference_conformers: [1, 4, 8, 10, 15, 16],
  minimize: ['false', 'true'],
  include_qed: ['false', 'true'],
  color_ff: ['default', 'fdef', 'oe_mills_dean'],
  alignment_shape_weight: [0.1, 0.2, 0.3, 0.5],
};

const MAP_FIELDS = {
  // Performance (Stop Arm)
  desired: {
    group: 'Performance (Stop Arm)', label: 'Stop-arm Desired Ratio', short: 'desired',
    get: r => STOP(r).desired_ratio, priorGet: r => PRIOR(r).desired_ratio, peakGet: r => BEST(r).desired_ratio,
    fixed: [0, 1], dir: 'max',
    refs: [{ val: 0.131, label: 'prior ~0.13', color: '#64748b' }],
  },
  unique: {
    group: 'Performance (Stop Arm)', label: 'Stop-arm Uniqueness Ratio', short: 'unique',
    get: r => STOP(r).unique_ratio, priorGet: r => PRIOR(r).unique_ratio, peakGet: r => BEST(r).unique_ratio,
    fixed: [0, 1], dir: 'max',
    refs: [
      { val: 0.35, label: 'collapsed <0.35', color: '#dc2626' },
      { val: 0.70, label: 'conc <0.70', color: '#d97706' },
      { val: 0.954, label: 'prior 0.95', color: '#64748b' },
    ],
  },
  rocs: {
    group: 'Performance (Stop Arm)', label: 'ROCS Median (stop)', short: 'ROCS med',
    get: r => STOP(r).rocs_median, priorGet: r => PRIOR(r).rocs_median, peakGet: r => BEST(r).rocs_median,
    dir: 'max', includeZero: false, prec: 3,
  },
  rocs_max: {
    group: 'Performance (Stop Arm)', label: 'ROCS Max (stop)', short: 'ROCS max',
    get: r => STOP(r).rocs_max, priorGet: r => PRIOR(r).rocs_max, peakGet: r => BEST(r).rocs_max,
    dir: 'max', includeZero: false, prec: 3,
  },
  valid: {
    group: 'Performance (Stop Arm)', label: 'Validity Ratio (stop)', short: 'valid',
    get: r => STOP(r).valid_ratio, priorGet: r => PRIOR(r).valid_ratio, peakGet: r => BEST(r).valid_ratio,
    fixed: [0, 1], dir: 'max',
    refs: [{ val: 0.85, label: 'floor 0.85', color: '#dc2626' }],
  },
  qed_median: {
    group: 'Performance (Stop Arm)', label: 'Stop QED Median (Desired)', short: 'QED med',
    get: r => MEDCHEM(r).qed_median, fixed: [0, 1], dir: 'max', prec: 3,
  },
  sa_median: {
    group: 'Performance (Stop Arm)', label: 'Stop SA Median (Desired)', short: 'SA med',
    get: r => MEDCHEM(r).sa_median, dir: 'min', includeZero: false, prec: 2,
  },
  // Gain & Collapse Dynamics
  rocs_gain: {
    group: 'Gain & Collapse Dynamics', label: 'ROCS Improvement (Stop − Prior)', short: 'ΔROCS',
    get: ROCS_GAIN, dir: 'max', includeZero: true, prec: 3,
    refs: [{ val: 0, label: 'prior parity (0)', color: '#64748b' }],
  },
  desired_gain: {
    group: 'Gain & Collapse Dynamics', label: 'Desired Improvement (Stop − Prior)', short: 'Δdesired',
    get: DESIRED_GAIN, dir: 'max', includeZero: true, prec: 3,
    refs: [{ val: 0, label: 'prior parity (0)', color: '#64748b' }],
  },
  unique_delta: {
    group: 'Gain & Collapse Dynamics', label: 'Uniqueness Shift (Stop − Prior)', short: 'Δunique',
    get: r => {
      const s = STOP(r).unique_ratio, p = PRIOR(r).unique_ratio;
      return (s != null && p != null) ? (s - p) : null;
    },
    dir: 'max', includeZero: true, prec: 3,
    refs: [{ val: 0, label: 'prior parity (0)', color: '#64748b' }],
  },
  postpeak_decay: {
    group: 'Gain & Collapse Dynamics', label: 'Post-Peak Uniqueness Decay', short: 'decay',
    get: r => r.postpeak_decay, dir: 'min', includeZero: true, prec: 3,
    refs: [{ val: 0, label: 'no decay (0)', color: '#64748b' }],
  },
  top1_share: {
    group: 'Gain & Collapse Dynamics', label: 'Top-1 Molecule Share', short: 'top1',
    get: r => STOP(r).top1_share, fixed: [0, 1], dir: 'min', prec: 3,
  },
  top10_share: {
    group: 'Gain & Collapse Dynamics', label: 'Top-10 Molecule Share', short: 'top10',
    get: r => STOP(r).top10_share, fixed: [0, 1], dir: 'min', prec: 3,
    refs: [{ val: 0.60, label: 'series lock 0.60', color: '#dc2626' }],
  },
  hac_drift: {
    group: 'Gain & Collapse Dynamics', label: 'HAC Drift vs Prior', short: 'ΔHAC',
    get: r => r.hac_drift, dir: 'none', includeZero: true, prec: 1,
    refs: [{ val: 0, label: 'prior HAC (0)', color: '#64748b' }],
  },
  hac_median: {
    group: 'Gain & Collapse Dynamics', label: 'Stop HAC Median', short: 'HAC',
    get: r => ((r.chemistry || {}).stop || {}).hac_median,
    priorGet: r => ((r.chemistry || {}).prior || {}).hac_median,
    dir: 'none', includeZero: false, prec: 1,
  },
  // Chemical Diversity (Taylor-Butina)
  butina_desired: {
    group: 'Chemical Diversity (Taylor-Butina)', label: '#Butina Desired (Tc≥0.40)', short: '#but.des',
    get: r => STOPDIV(r).butina_desired, priorGet: r => PRIORDIV(r).butina_desired,
    dir: 'max', includeZero: true, prec: 0,
  },
  butina_all: {
    group: 'Chemical Diversity (Taylor-Butina)', label: '#Butina All (Tc≥0.40)', short: '#but.all',
    get: r => STOPDIV(r).butina_all, priorGet: r => PRIORDIV(r).butina_all,
    dir: 'max', includeZero: true, prec: 0,
  },
  scaffold_butina_desired: {
    group: 'Chemical Diversity (Taylor-Butina)', label: '#Scaf-Butina@0.40 Desired', short: '#scaf@0.40',
    get: r => STOPDIV(r).scaffold_butina_desired, priorGet: r => PRIORDIV(r).scaffold_butina_desired,
    dir: 'max', includeZero: true, prec: 0,
  },
  csk_desired: {
    group: 'Chemical Diversity (Taylor-Butina)', label: '#CSK Desired (Generic Skeleton)', short: '#csk.des',
    get: r => STOPDIV(r).csk_desired, priorGet: r => PRIORDIV(r).csk_desired,
    dir: 'max', includeZero: true, prec: 0,
  },
  sed_murcko: {
    group: 'Chemical Diversity (Taylor-Butina)', label: 'SED MURCKO (Fil 2026)', short: 'SED.mur',
    get: r => STOPDIV(r).sed_murcko, priorGet: r => PRIORDIV(r).sed_murcko,
    fixed: [0, 1], dir: 'max', prec: 3,
  },
  sed_csk: {
    group: 'Chemical Diversity (Taylor-Butina)', label: 'SED CSK (Fil 2026)', short: 'SED.csk',
    get: r => STOPDIV(r).sed_csk, priorGet: r => PRIORDIV(r).sed_csk,
    fixed: [0, 1], dir: 'max', prec: 3,
  },
  sed_csk_desired: {
    group: 'Chemical Diversity (Taylor-Butina)', label: 'SED CSK Desired (Fil 2026)', short: 'SED.csk.des',
    get: r => STOPDIV(r).sed_csk_desired, priorGet: r => PRIORDIV(r).sed_csk_desired,
    fixed: [0, 1], dir: 'max', prec: 3,
  },
  butina_unfolded_desired: {
    group: 'Chemical Diversity (Taylor-Butina)', label: '#Butina Unf@0.30 Desired', short: '#unf@0.30',
    get: r => STOPDIV(r).butina_unfolded_desired, priorGet: r => PRIORDIV(r).butina_unfolded_desired,
    dir: 'max', includeZero: true, prec: 0,
  },
  eff: {
    group: 'Chemical Diversity (Taylor-Butina)', label: 'Effective Scaffolds (log scale)', short: 'eff.scaf',
    get: r => STOPDIV(r).effective_scaffolds, priorGet: r => PRIORDIV(r).effective_scaffolds,
    log: true, dir: 'max', prec: 0,
  },
  entropy: {
    group: 'Chemical Diversity (Taylor-Butina)', label: 'Scaffold Entropy Ratio', short: 'scaf entropy',
    get: r => STOPDIV(r).scaffold_entropy_ratio, priorGet: r => PRIORDIV(r).scaffold_entropy_ratio,
    fixed: [0, 1], dir: 'max', prec: 3, hideInDropdown: true,
  },
  // Common 3D Ruler
  common_rocs_mean: {
    group: 'Common 3D Ruler', label: 'Common Physical 3D ROCS (Mean Top-10)', short: '3D mean',
    get: r => COMMON3D(r).common_rocs_mean, dir: 'max', includeZero: false, prec: 3,
  },
  native_rocs_mean: {
    group: 'Common 3D Ruler', label: 'Native Scoring-Function ROCS (Mean Top-10)', short: 'nat mean',
    get: r => COMMON3D(r).native_rocs_mean, dir: 'max', includeZero: false, prec: 3,
  },
  rocs_inflation_gap: {
    group: 'Common 3D Ruler', label: '3D Scoring Inflation Gap (Native − Common)', short: 'inflation',
    get: r => COMMON3D(r).rocs_inflation_gap, dir: 'min', includeZero: true, prec: 3,
    refs: [{ val: 0, label: 'zero inflation (0)', color: '#64748b' }],
  },
  // Compute & Schedule
  hours: {
    group: 'Compute & Schedule', label: 'Walltime (hours)', short: 'hours',
    get: r => r.hours, dir: 'min', includeZero: true, prec: 1,
  },
  epochs: {
    group: 'Compute & Schedule', label: 'Epochs Run', short: 'epochs',
    get: r => r.epochs_run, dir: 'none', includeZero: true, prec: 0,
  },
  // Configuration Parameters
  p_n_samples: {
    group: 'Configuration Parameters', label: 'Param: Samples / Epoch (n_samples)', short: 'n_samples',
    get: r => (r.axes || {}).n_samples, discrete: PARAM_ORDERS.n_samples, dir: 'none',
    fmtCat: v => `N=${Number(v).toLocaleString()}`,
  },
  p_epsilon: {
    group: 'Configuration Parameters', label: 'Param: Exploration ε', short: 'ε',
    get: r => (r.axes || {}).epsilon, discrete: PARAM_ORDERS.epsilon, dir: 'none',
    fmtCat: v => `ε=${v}`,
  },
  p_scheme: {
    group: 'Configuration Parameters', label: 'Param: Reward Scheme', short: 'scheme',
    get: r => (r.axes || {}).scheme, discrete: PARAM_ORDERS.scheme, dir: 'none',
  },
  p_reward: {
    group: 'Configuration Parameters', label: 'Param: Reward (PRTD split)', short: 'reward',
    get: r => (r.factors || {}).reward || (r.axes || {}).scheme,
    discrete: ['PRCD', 'WS', 'PRTD (min)', 'PRTD (mean)', 'PRTD (mutual)', 'HARR'], dir: 'none',
  },
  p_dissim: {
    group: 'Configuration Parameters', label: 'Param: 2D Dissim · β', short: 'dissim',
    get: r => (r.factors || {}).dissim || 'off',
    discrete: ['off'], dir: 'none',
  },
  p_max_conformers: {
    group: 'Configuration Parameters', label: 'Param: Max Conformers C', short: 'C',
    get: r => (r.axes || {}).max_conformers, discrete: PARAM_ORDERS.max_conformers, dir: 'none',
    fmtCat: v => `C=${v}`,
  },
  p_ref_conformers: {
    group: 'Configuration Parameters', label: 'Param: Reference Conformers K', short: 'K',
    get: r => (r.axes || {}).reference_conformers, discrete: PARAM_ORDERS.reference_conformers, dir: 'none',
    fmtCat: v => `K=${v}`,
  },
  p_minimize: {
    group: 'Configuration Parameters', label: 'Param: Minimize (raw vs opt)', short: 'min',
    get: r => (r.axes || {}).minimize == null ? null : String((r.axes || {}).minimize),
    discrete: PARAM_ORDERS.minimize, dir: 'none',
    fmtCat: v => v === 'true' ? 'opt (True)' : 'raw (False)',
  },
  p_include_qed: {
    group: 'Configuration Parameters', label: 'Param: Objective Family (QED)', short: 'QED',
    get: r => (r.axes || {}).include_qed == null ? null : String((r.axes || {}).include_qed),
    discrete: PARAM_ORDERS.include_qed, dir: 'none',
    fmtCat: v => v === 'true' ? 'SA+ROCS+QED' : 'SA+ROCS',
  },
  p_color_ff: {
    group: 'Configuration Parameters', label: 'Param: Colour Force Field', short: 'color_ff',
    get: r => (r.axes || {}).color_ff, discrete: PARAM_ORDERS.color_ff, dir: 'none',
  },
  p_shape_weight: {
    group: 'Configuration Parameters', label: 'Param: Shape Weight w', short: 'w',
    get: r => (r.axes || {}).alignment_shape_weight, discrete: PARAM_ORDERS.alignment_shape_weight, dir: 'none',
    fmtCat: v => `w=${v}`,
  },
  p_cs_ratio: {
    group: 'Configuration Parameters', label: 'Param: ROCS C:S Weight Ratio', short: 'C:S',
    get: _csRatio, discrete: ['1:1', '1.2:0.8', '1.4:0.6'], dir: 'none',
  },
  p_rocs_color_alpha: {
    group: 'Configuration Parameters', label: 'Param: ROCS Colour Tversky α', short: 'Cα',
    get: r => String(Number((r.axes || {}).rocs_color_alpha ?? 1)), discrete: ['0.2', '0.3', '0.5', '0.7', '1'], dir: 'none',
    fmtCat: v => `Cα=${v}`,
  },
  p_rocs_weights: {
    group: 'Configuration Parameters', label: 'Param: ROCS C:S · α/β', short: 'ROCS α/β',
    get: _rocsWeightsTag, discrete: ['1:1 · Tanimoto'], dir: 'none',
  },
};

function populateMapAxisSelect(sel) {
  const groups = new Map();
  Object.entries(MAP_FIELDS).forEach(([key, spec]) => {
    if (spec.hideInDropdown) return;
    if (!groups.has(spec.group)) groups.set(spec.group, []);
    groups.get(spec.group).push([key, spec.label]);
  });
  sel.innerHTML = Array.from(groups.entries()).map(([grp, opts]) =>
    `<optgroup label="${esc(grp)}">${opts.map(([k, lbl]) => `<option value="${k}">${esc(lbl)}</option>`).join('')}</optgroup>`
  ).join('');
}

const MAP_PRESETS = {
  tradeoff_2d_rocs_circ: {
    mode: '2d', x: 'butina_desired', y: 'rocs', z: 'desired',
    color: 'epsilon', shape: 'family', size: 'desired', pair: 'none', refs: true, grayDom: false,
    desc: '2D trade-off: #Butina Desired (Tc≥0.40) vs ROCS Median (size = Desired Ratio)',
  },
  tradeoff_2d_des_circ: {
    mode: '2d', x: 'butina_desired', y: 'desired', z: 'rocs',
    color: 'epsilon', shape: 'family', size: 'rocs', pair: 'none', refs: true, grayDom: false,
    desc: '2D trade-off: #Butina Desired (Tc≥0.40) vs Desired Ratio (size = ROCS Median)',
  },
  tradeoff_2d_gain_circ: {
    mode: '2d', x: 'butina_desired', y: 'rocs_gain', z: 'desired',
    color: 'epsilon', shape: 'family', size: 'desired', pair: 'none', refs: true, grayDom: false,
    desc: '2D gain trade-off: #Butina Desired vs ROCS Improvement (Stop − Prior)',
  },
  tradeoff_2d_scaf: {
    mode: '2d', x: 'scaffold_butina_desired', y: 'rocs', z: 'desired',
    color: 'epsilon', shape: 'family', size: 'desired', pair: 'none', refs: true, grayDom: false,
    desc: 'Murcko ring-core 2D trade-off: #Scaf-Butina@0.40 vs ROCS Median',
  },
  tradeoff_2d_nsamples: {
    mode: '2d', x: 'p_n_samples', y: 'butina_desired', z: 'rocs',
    color: 'epsilon', shape: 'family', size: 'desired', pair: 'none', refs: true, grayDom: false,
    desc: 'Training budget sweep: samples/epoch (n_samples) vs #Butina Desired, colored by ε',
  },
  tradeoff_2d_gray: {
    mode: '2d', x: 'butina_desired', y: 'rocs', z: 'desired',
    color: 'epsilon', shape: 'family', size: 'desired', pair: 'none', refs: true, grayDom: true,
    desc: 'Gray 2D Pareto focus: dominated runs faded to neutral gray so Pareto ★ winners pop',
  },
  dissim_2d_focus: {
    mode: '2d', x: 'butina_desired', y: 'rocs', z: 'desired',
    color: 'dissim', shape: 'family', size: 'desired', pair: 'none', refs: true, grayDom: false, hiDissim: true,
    desc: 'Runs colored & halo-highlighted by 2D dissimilarity reward',
  },
  common_vs_native: {
    mode: '2d', x: 'native_rocs_mean', y: 'common_rocs_mean', z: 'butina_desired',
    color: 'rocs_weights', shape: 'scheme', size: 'butina_desired', pair: 'none', refs: true, grayDom: false,
    desc: 'Native scoring-function ROCS vs Common Physical 3D Ruler (below y=x = inflated)',
  },
  collapse_map: {
    mode: '2d', x: 'unique', y: 'desired', z: 'butina_desired',
    color: 'verdict', shape: 'family', size: 'butina_desired', pair: 'none', refs: true, grayDom: false,
    desc: 'Mode-collapse landscape: stop uniqueness vs desired ratio (size = #Butina Desired)',
  },
  main_3d_rocs: {
    mode: '3d', x: 'desired', y: 'rocs', z: 'butina_desired',
    color: 'epsilon', shape: 'family', size: 'desired', pair: 'none', refs: true, grayDom: false,
    desc: 'Optional 3D Cube: Desired Ratio (X) × ROCS Median (Y) × #Butina Desired (Z)',
  },
  main_3d_rocs_gain: {
    mode: '3d', x: 'desired', y: 'rocs_gain', z: 'butina_desired',
    color: 'epsilon', shape: 'family', size: 'desired', pair: 'none', refs: true, grayDom: false,
    desc: 'Optional 3D Cube: Desired Ratio (X) × ΔROCS Improvement (Y) × #Butina Desired (Z)',
  },
  main_3d_scaf: {
    mode: '3d', x: 'desired', y: 'rocs', z: 'scaffold_butina_desired',
    color: 'epsilon', shape: 'family', size: 'desired', pair: 'none', refs: true, grayDom: false,
    desc: 'Optional 3D Cube: Desired Ratio (X) × ROCS Median (Y) × #Scaf-Butina@0.40 (Z)',
  },
};

function renderModelsView() {
  renderMap();
  renderBestModelsShortlist();
}

function renderMap() {
  const xSel = $('map-x-metric'), ySel = $('map-y-metric'), zSel = $('map-z-metric');
  if (!xSel.options.length) populateMapAxisSelect(xSel);
  if (!ySel.options.length) populateMapAxisSelect(ySel);
  if (zSel && !zSel.options.length) populateMapAxisSelect(zSel);

  const syncControls = () => {
    xSel.value = state.mapX;
    ySel.value = state.mapY;
    if (zSel) zSel.value = state.mapZ;
    $('map-color-by').value = state.mapColor;
    $('map-shape-by').value = state.mapShape;
    $('map-size-by').value = state.mapSize;
    $('map-pair-by').value = state.mapPairBy;
    $('map-opt-frontier').checked = state.mapOptFrontier;
    if ($('map-opt-gray-dom')) $('map-opt-gray-dom').checked = state.mapOptGrayDom;
    if ($('map-opt-hi-dissim')) $('map-opt-hi-dissim').checked = state.mapOptHiDissim;
    $('map-opt-refs').checked = state.mapOptRefs;
    if ($('chk-3d-stems')) $('chk-3d-stems').checked = state.show3dStems;
    const is3d = state.explorerMode === '3d';
    $('lbl-map-z').style.display = is3d ? 'inline-flex' : 'none';
    $('controls-3d').style.display = is3d ? 'inline-flex' : 'none';
    $('lbl-map-shape').style.display = is3d ? 'none' : 'inline-flex';
    $('lbl-map-pair').style.display = is3d ? 'none' : 'inline-flex';
    $('scatter-box').style.display = is3d ? 'none' : 'block';
    $('scatter-3d-wrap').style.display = is3d ? 'block' : 'none';
    document.querySelectorAll('#explorer-mode-seg .seg-btn').forEach(b => {
      b.classList.toggle('active', b.dataset.emode === state.explorerMode);
    });
    document.querySelectorAll('[data-preset]').forEach(b => {
      b.classList.toggle('active', b.dataset.preset === state.activeMapPreset);
    });
  };
  syncControls();

  const redraw = () => {
    if (state.explorerMode === '3d') drawScatter3D();
    else drawScatter();
  };
  const clearPreset = () => {
    state.activeMapPreset = null;
    document.querySelectorAll('[data-preset]').forEach(b => b.classList.remove('active'));
  };

  document.querySelectorAll('#explorer-mode-seg .seg-btn').forEach(btn => {
    btn.onclick = () => {
      const prevMode = state.explorerMode;
      const nextMode = btn.dataset.emode;
      const butinaAxes = new Set(['butina_desired', 'scaffold_butina_desired', 'butina_all']);
      if (prevMode === '2d' && nextMode === '3d' && butinaAxes.has(state.mapX) && !butinaAxes.has(state.mapZ)) {
        [state.mapX, state.mapZ] = [state.mapZ, state.mapX];
      } else if (prevMode === '3d' && nextMode === '2d' && butinaAxes.has(state.mapZ) && !butinaAxes.has(state.mapX)) {
        [state.mapX, state.mapZ] = [state.mapZ, state.mapX];
      }
      state.explorerMode = nextMode;
      syncControls();
      redraw();
    };
  });
  xSel.onchange = () => { clearPreset(); state.mapX = xSel.value; redraw(); };
  ySel.onchange = () => { clearPreset(); state.mapY = ySel.value; redraw(); };
  if (zSel) zSel.onchange = () => { clearPreset(); state.mapZ = zSel.value; redraw(); };
  $('btn-map-swap-axes').onclick = () => {
    clearPreset();
    [state.mapX, state.mapY] = [state.mapY, state.mapX];
    syncControls();
    redraw();
  };
  $('map-color-by').onchange = () => { clearPreset(); state.mapColor = $('map-color-by').value; redraw(); };
  $('map-shape-by').onchange = () => { clearPreset(); state.mapShape = $('map-shape-by').value; redraw(); };
  $('map-size-by').onchange = () => { clearPreset(); state.mapSize = $('map-size-by').value; redraw(); };
  $('map-pair-by').onchange = () => { clearPreset(); state.mapPairBy = $('map-pair-by').value; redraw(); };
  $('map-opt-frontier').onchange = () => { state.mapOptFrontier = $('map-opt-frontier').checked; redraw(); };
  if ($('map-opt-gray-dom')) {
    $('map-opt-gray-dom').onchange = () => { state.mapOptGrayDom = $('map-opt-gray-dom').checked; redraw(); };
  }
  if ($('map-opt-hi-dissim')) {
    $('map-opt-hi-dissim').onchange = () => { state.mapOptHiDissim = $('map-opt-hi-dissim').checked; redraw(); };
  }
  $('map-opt-refs').onchange = () => { state.mapOptRefs = $('map-opt-refs').checked; redraw(); };
  if ($('chk-3d-stems')) {
    $('chk-3d-stems').onchange = () => { state.show3dStems = $('chk-3d-stems').checked; redraw(); };
  }
  document.querySelectorAll('[data-cam3d]').forEach(btn => {
    btn.onclick = () => {
      const m = btn.dataset.cam3d;
      if (m === 'iso') { state.rotYaw = -0.68; state.rotPitch = 0.44; state.zoom3d = 1.0; }
      else if (m === 'xy') { state.rotYaw = 0; state.rotPitch = 1.56; state.zoom3d = 1.0; }
      else if (m === 'xz') { state.rotYaw = 0; state.rotPitch = 0.02; state.zoom3d = 1.0; }
      else if (m === 'yz') { state.rotYaw = -1.57; state.rotPitch = 0.02; state.zoom3d = 1.0; }
      redraw();
    };
  });

  document.querySelectorAll('[data-preset]').forEach(btn => {
    btn.onclick = () => {
      const key = btn.dataset.preset;
      const p = MAP_PRESETS[key];
      if (!p) return;
      state.activeMapPreset = key;
      if (p.mode) state.explorerMode = p.mode;
      state.mapX = p.x; state.mapY = p.y; state.mapZ = p.z || state.mapZ;
      state.mapColor = p.color; state.mapShape = p.shape; state.mapSize = p.size; state.mapPairBy = p.pair;
      if (p.refs !== undefined) state.mapOptRefs = p.refs;
      state.mapOptGrayDom = !!p.grayDom;
      if (p.hiDissim !== undefined) state.mapOptHiDissim = !!p.hiDissim;
      syncControls();
      redraw();
    };
  });

  redraw();
}

function _hashJitter(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 16777619); }
  return ((h >>> 0) % 1000) / 1000 - 0.5; // [-0.5, 0.5)
}

function _median(arr) {
  if (!arr.length) return null;
  const s = arr.slice().sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function _quantiles(arr) {
  if (!arr.length) return null;
  const s = arr.slice().sort((a, b) => a - b);
  const q = p => {
    const pos = (s.length - 1) * p;
    const lo = Math.floor(pos), hi = Math.ceil(pos);
    return s[lo] + (s[hi] - s[lo]) * (pos - lo);
  };
  return { q25: q(0.25), med: q(0.5), q75: q(0.75) };
}

function _viridisColor(t) {
  const stops = ['#3b0f70', '#8c2981', '#de4968', '#fe9f6d', '#fcfdbf'];
  const clamped = Math.max(0, Math.min(1, t));
  const scaled = clamped * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(scaled));
  const f = scaled - i;
  const hex = h => [parseInt(h.slice(1,3), 16), parseInt(h.slice(3,5), 16), parseInt(h.slice(5,7), 16)];
  const [r1, g1, b1] = hex(stops[i]), [r2, g2, b2] = hex(stops[i + 1]);
  return `rgb(${Math.round(r1 + (r2 - r1) * f)},${Math.round(g1 + (g2 - g1) * f)},${Math.round(b1 + (b2 - b1) * f)})`;
}

function _computePareto2D(items, getValX, getValY, dirX, dirY) {
  if (dirX === 'none' || dirY === 'none') return [];
  const sx = dirX === 'max' ? 1 : -1;
  const sy = dirY === 'max' ? 1 : -1;
  const eligible = items.filter(it => it.run.verdict !== 'pilot' && it.run.verdict !== 'incomplete');
  const front = [];
  for (let i = 0; i < eligible.length; i++) {
    const a = eligible[i];
    const ax = getValX(a) * sx, ay = getValY(a) * sy;
    let dominated = false;
    for (let j = 0; j < eligible.length; j++) {
      if (i === j) continue;
      const b = eligible[j];
      const bx = getValX(b) * sx, by = getValY(b) * sy;
      if (bx >= ax && by >= ay && (bx > ax || by > ay)) {
        dominated = true;
        break;
      }
    }
    if (!dominated) front.push(a);
  }
  return front;
}

function _shapePath(shape, cx, cy, r) {
  if (shape === 'diamond') {
    const d = r * 1.25;
    return `<polygon points="${cx},${cy - d} ${cx + d},${cy} ${cx},${cy + d} ${cx - d},${cy}"`;
  }
  if (shape === 'triangle') {
    const h = r * 1.3;
    return `<polygon points="${cx},${cy - h} ${cx + h * 0.95},${cy + h * 0.78} ${cx - h * 0.95},${cy + h * 0.78}"`;
  }
  if (shape === 'square') {
    const s = r * 0.95;
    return `<rect x="${cx - s}" y="${cy - s}" width="${s * 2}" height="${s * 2}" rx="1.5"`;
  }
  return `<circle cx="${cx}" cy="${cy}" r="${r}"`;
}

function _computePareto3D(items, dirX, dirY, dirZ) {
  if (dirX === 'none' || dirY === 'none' || dirZ === 'none') return new Set();
  const sx = dirX === 'max' ? 1 : -1;
  const sy = dirY === 'max' ? 1 : -1;
  const sz = dirZ === 'max' ? 1 : -1;
  const eligible = items.filter(it => it.run.verdict !== 'pilot' && it.run.verdict !== 'incomplete');
  const out = new Set();
  for (let i = 0; i < eligible.length; i++) {
    const a = eligible[i];
    const ax = a.xv * sx, ay = a.yv * sy, az = a.zv * sz;
    let dominated = false;
    for (let j = 0; j < eligible.length; j++) {
      if (i === j) continue;
      const b = eligible[j];
      const bx = b.xv * sx, by = b.yv * sy, bz = b.zv * sz;
      if (bx >= ax && by >= ay && bz >= az && (bx > ax || by > ay || bz > az)) {
        dominated = true;
        break;
      }
    }
    if (!dominated) out.add(a.run.run_id);
  }
  return out;
}

function _tooltipHtml(r) {
  const s = STOP(r), p = PRIOR(r), div = STOPDIV(r), lead = r.lead || {};
  const mc = MEDCHEM(r), c3 = COMMON3D(r), rg = ROCS_GAIN(r);
  const nSamp = (r.axes || {}).n_samples;
  return `
    <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
      <b style="font-size:11.5px;word-break:break-all;">${esc(r.run_id)}</b>
      <span class="verdict-pill vp-${r.verdict}">${esc(r.verdict)}</span>
    </div>
    <div style="color:var(--text-muted);margin-top:2px;">
      ${nSamp != null ? `<b>N=${Number(nSamp).toLocaleString()}</b> · ` : ''}${esc((r.factors||{}).reward)} · ε=${esc((r.axes||{}).epsilon)} · K${esc((r.axes||{}).reference_conformers)} · C${esc((r.axes||{}).max_conformers)} · ${esc((r.axes||{}).color_ff)}${_isTverskyRun(r) ? ' · <b>' + esc(_rocsWeightsTag(r)) + '</b>' : ''}${_isPhase2Run(r) ? ' · ' + _dissimBadgeHtml(r) : ''}
    </div>
    <div style="margin-top:4px;display:grid;grid-template-columns:1fr 1fr;gap:2px 8px;">
      <span>desired: <b>${num(s.desired_ratio, 3)}</b></span>
      <span>unique: <b>${num(s.unique_ratio, 3)}</b></span>
      <span>#Butina des: <b>${div.butina_desired != null ? Math.round(div.butina_desired).toLocaleString() : '—'}</b></span>
      <span>#Scaf@0.40: <b>${div.scaffold_butina_desired != null ? Math.round(div.scaffold_butina_desired).toLocaleString() : '—'}</b></span>
      <span>ROCS med: <b>${num(s.rocs_median, 3)}</b> <small>(prior ${num(p.rocs_median, 3)})</small></span>
      <span>${c3.common_rocs_mean != null ? `3D ruler: <b>${num(c3.common_rocs_mean, 3)}</b> <small>(${c3.rocs_inflation_gap >= 0 ? '+' : ''}${num(c3.rocs_inflation_gap, 3)})</small>` : `ΔROCS: <b>${rg != null ? ((rg >= 0 ? '+' : '') + num(rg, 3)) : '—'}</b>`}</span>
      <span>QED / SA: <b>${num(mc.qed_median, 2)}</b> / <b>${num(mc.sa_median, 2)}</b></span>
      <span>epochs: <b>${r.epochs_run ?? '—'}</b> <small>(${num(r.hours, 1)} h)</small></span>
    </div>
    ${r.isBaselineAnchor ? '<div style="margin-top:3px;"><span class="anchor-pill">BASELINE ANCHOR</span></div>' : ''}
    ${MOL_SVG(lead)}
    <div style="margin-top:4px;font-size:10px;color:var(--text-soft);">Click: open details · <b>Shift+Click</b>: pin to Compare</div>`;
}

function drawScatter() {
  const runs = DATA.runs.filter(r => passesGlobalFilters(r));

  const specX = MAP_FIELDS[state.mapX] || MAP_FIELDS.butina_desired;
  const specY = MAP_FIELDS[state.mapY] || MAP_FIELDS.desired;
  const getRawX = specX.get, getRawY = specY.get;

  const validRuns = runs.filter(r => {
    const xv = getRawX(r), yv = getRawY(r);
    return xv != null && yv != null && !Number.isNaN(Number(specX.discrete ? 0 : xv)) && !Number.isNaN(Number(specY.discrete ? 0 : yv));
  });

  if (!validRuns.length) {
    const activeHints = [];
    if (state.only3DScored) activeHints.push('3D-scored (+QED only)');
    if (state.onlyTversky) activeHints.push('Tversky / C:S (+QED only)');
    if (state.onlyPhase2) activeHints.push('Phase 2 (+QED only)');
    if (state.mapX === 'native_rocs_mean' || state.mapY === 'common_rocs_mean') activeHints.push('Common 3D Ruler axes (+QED only)');
    const hintText = activeHints.length ? `Active filters/axes: <b>${esc(activeHints.join(', '))}</b>.` : 'No runs match the current filters and axes.';
    $('scatter-box').innerHTML = `<div class="constants-card" style="margin:24px 0;text-align:center;">
      <div style="font-size:13px;font-weight:700;margin-bottom:6px;">0 runs plotted on ${esc(specX.short)} × ${esc(specY.short)}</div>
      <div style="font-size:12px;color:var(--text-muted);margin-bottom:10px;">${hintText}</div>
      <button type="button" class="btn sm active" onclick="document.getElementById('btn-global-reset-filters').click()">Reset Filters (Show All Runs)</button>
    </div>`;
    $('map-summary-banner').innerHTML = `<span>Showing <b>0</b> runs</span>`;
    $('map-legend').innerHTML = '';
    renderPinBar();
    return;
  }

  // Discrete axis encoding maps categories to indices 0..K-1
  const buildDiscreteMap = (spec, getter) => {
    if (!spec.discrete) return null;
    const present = new Set(validRuns.map(r => String(getter(r))));
    const ordered = spec.discrete.map(String).filter(v => present.has(v));
    [...present].filter(v => !ordered.includes(v)).sort().forEach(v => ordered.push(v));
    const idx = new Map(ordered.map((v, i) => [v, i]));
    return { ordered, idx };
  };
  const discX = buildDiscreteMap(specX, getRawX);
  const discY = buildDiscreteMap(specY, getRawY);

  const numX = r => discX ? discX.idx.get(String(getRawX(r))) : Number(getRawX(r));
  const numY = r => discY ? discY.idx.get(String(getRawY(r))) : Number(getRawY(r));
  const jitX = r => (discX && state.mapOptJitter) ? numX(r) + _hashJitter(r.run_id + ':x') * 0.46 : numX(r);
  const jitY = r => (discY && state.mapOptJitter) ? numY(r) + _hashJitter(r.run_id + ':y') * 0.46 : numY(r);

  // Include prior/peak endpoints when trajectory arrows are active
  const extraX = [], extraY = [];
  if (state.mapPairBy === 'prior_to_stop' && specX.priorGet && specY.priorGet) {
    validRuns.forEach(r => {
      const px = discX ? discX.idx.get(String(specX.priorGet(r))) : specX.priorGet(r);
      const py = discY ? discY.idx.get(String(specY.priorGet(r))) : specY.priorGet(r);
      if (px != null && py != null) { extraX.push(px); extraY.push(py); }
    });
  } else if (state.mapPairBy === 'peak_to_stop' && specX.peakGet && specY.peakGet) {
    validRuns.forEach(r => {
      const px = discX ? discX.idx.get(String(specX.peakGet(r))) : specX.peakGet(r);
      const py = discY ? discY.idx.get(String(specY.peakGet(r))) : specY.peakGet(r);
      if (px != null && py != null) { extraX.push(px); extraY.push(py); }
    });
  }

  const computeBounds = (values, extras, spec, disc) => {
    if (disc) return [-0.5, Math.max(0.5, disc.ordered.length - 0.5)];
    const all = values.concat(extras).filter(v => v != null && Number.isFinite(v));
    if (spec.log) {
      const pos = all.filter(v => v > 0);
      if (!pos.length) return [1, 100];
      const lo = Math.max(1, Math.min(...pos) * 0.72);
      const hi = Math.max(lo * 10, Math.max(...pos) * 1.18);
      return [lo, hi];
    }
    if (spec.fixed) return spec.fixed;
    if (!all.length) return [0, 1];
    let lo = Math.min(...all), hi = Math.max(...all);
    if (spec.includeZero) { lo = Math.min(0, lo); hi = Math.max(0, hi); }
    const span = hi - lo || Math.abs(hi) || 1;
    const padLo = (spec.includeZero && lo === 0) ? 0 : span * 0.07;
    const padHi = (spec.includeZero && hi === 0) ? 0 : span * 0.08;
    return [lo - padLo, hi + padHi];
  };
  const [xmin, xmax] = computeBounds(validRuns.map(numX), extraX, specX, discX);
  const [ymin, ymax] = computeBounds(validRuns.map(numY), extraY, specY, discY);

  // Color encoding
  const CAT_PALETTE = {
    n_samples: { '1000': '#0ea5e9', '2500': '#10b981', '5000': '#f59e0b', '10000': '#e11d48' },
    epsilon: { '0': '#dc2626', '0.02': '#ea580c', '0.05': '#eab308', '0.1': '#10b981', '0.15': '#0ea5e9', '0.2': '#2563eb' },
    scheme: { PRCD: '#2563eb', WS: '#16a34a', HARR: '#dc2626', PRTD: '#9333ea' },
    reward: {
      PRCD: '#2563eb', WS: '#16a34a', HARR: '#dc2626',
      'PRTD (min)': '#9333ea', 'PRTD (mean)': '#ec4899', 'PRTD (mutual)': '#f59e0b',
    },
    include_qed: { false: '#2563eb', true: '#f59e0b' },
    color_ff: { default: '#64748b', fdef: '#16a34a', oe_mills_dean: '#9333ea' },
    cs_ratio: { '1:1': '#cbd5e1', '1.2:0.8': '#2563eb', '1.4:0.6': '#ec4899' },
    rocs_color_alpha: { '1': '#cbd5e1', '0.7': '#0ea5e9', '0.5': '#f59e0b', '0.3': '#ea580c', '0.2': '#dc2626' },
    rocs_weights: {
      '1:1 · Tanimoto': '#cbd5e1',
      'CS 1:1 · C(0.7,1)': '#0ea5e9', 'CS 1:1 · C(0.5,1)': '#0284c7',
      'CS 1.2:0.8': '#2563eb', 'CS 1.2:0.8 · C(0.7,1)': '#10b981', 'CS 1.2:0.8 · C(0.5,1)': '#059669',
      'CS 1.4:0.6': '#9333ea', 'CS 1.4:0.6 · C(0.7,1)': '#ec4899', 'CS 1.4:0.6 · C(0.5,1)': '#e11d48',
    },
    max_conformers: { '5': '#06b6d4', '10': '#0ea5e9', '20': '#8b5cf6', '30': '#ec4899', '40': '#e11d48' },
    alignment_shape_weight: { '0.1': '#0ea5e9', '0.2': '#10b981', '0.3': '#f59e0b', '0.5': '#6366f1' },
    geometry: { 'K1 · raw': '#0ea5e9', 'K1 · opt': '#2563eb', 'K4 · raw': '#f59e0b', 'K4 · opt': '#dc2626', 'K8 · raw': '#10b981', 'K16 · raw': '#7c3aed' },
    dissim: { off: '#cbd5e1', 'β=0.2': '#f59e0b', murcko_ecfp4: '#0d9488', 'murcko_ecfp4 · β=0.2': '#ea580c', murcko_ecfp6: '#0f766e', gen_murcko_ecfp6: '#2563eb', gen_murcko_mcs: '#059669', rdkfp: '#7c3aed', 'rdkfp · β=0.2': '#dc2626' },
  };
  const contGetters = {
    common_rocs_mean: r => COMMON3D(r).common_rocs_mean,
    rocs_inflation_gap: r => COMMON3D(r).rocs_inflation_gap,
    butina_desired: r => STOPDIV(r).butina_desired,
    butina_unfolded_desired: r => STOPDIV(r).butina_unfolded_desired,
    scaffold_butina_desired: r => STOPDIV(r).scaffold_butina_desired,
    csk_desired: r => STOPDIV(r).csk_desired,
    sed_csk: r => STOPDIV(r).sed_csk,
    sed_csk_desired: r => STOPDIV(r).sed_csk_desired,
    rocs: r => STOP(r).rocs_median,
    rocs_gain: ROCS_GAIN,
    desired: r => STOP(r).desired_ratio,
    eff: r => STOPDIV(r).effective_scaffolds ? Math.log10(Math.max(STOPDIV(r).effective_scaffolds, 1)) : null,
  };
  const isContColor = !!contGetters[state.mapColor];
  let contMin = 0, contMax = 1;
  if (isContColor) {
    const cvals = validRuns.map(contGetters[state.mapColor]).filter(v => v != null);
    if (cvals.length) { contMin = Math.min(...cvals); contMax = Math.max(...cvals); }
  }
  const getColorCategory = r => {
    if (state.mapColor === 'verdict') return r.verdict;
    if (state.mapColor === 'geometry') return (r.factors || {}).geometry || '—';
    if (state.mapColor === 'reward') return (r.factors || {}).reward || '—';
    if (state.mapColor === 'dissim') return (r.factors || {}).dissim || 'off';
    if (state.mapColor === 'cs_ratio') return _csRatio(r);
    if (state.mapColor === 'rocs_color_alpha') return String(Number((r.axes || {}).rocs_color_alpha ?? 1));
    if (state.mapColor === 'rocs_weights') return _rocsWeightsTag(r);
    return String((r.axes || {})[state.mapColor] ?? '—');
  };
  const getColor = r => {
    if (state.mapColor === 'verdict') return VCOLOR[r.verdict] || '#94a3b8';
    if (isContColor) {
      const v = contGetters[state.mapColor](r);
      if (v == null) return '#94a3b8';
      return _viridisColor((v - contMin) / (contMax - contMin || 1));
    }
    const cat = getColorCategory(r);
    return (CAT_PALETTE[state.mapColor] || {})[cat] || '#64748b';
  };

  // Shape & Size encoding
  const getShape = r => {
    if (state.mapShape === 'family') return r.family_key === 'qed' ? 'diamond' : 'circle';
    if (state.mapShape === 'scheme') {
      const sc = (r.axes || {}).scheme;
      if (sc === 'WS') return 'triangle';
      if (sc === 'PRTD') return 'diamond';
      if (sc === 'HARR') return 'square';
      return 'circle';
    }
    if (state.mapShape === 'minimize') return (r.axes || {}).minimize ? 'circle' : 'square';
    return 'circle';
  };
  const sizeGetters = {
    common_rocs_mean: r => COMMON3D(r).common_rocs_mean,
    butina_desired: r => STOPDIV(r).butina_desired,
    butina_unfolded_desired: r => STOPDIV(r).butina_unfolded_desired,
    scaffold_butina_desired: r => STOPDIV(r).scaffold_butina_desired,
    csk_desired: r => STOPDIV(r).csk_desired,
    sed_csk_desired: r => STOPDIV(r).sed_csk_desired,
    rocs: r => STOP(r).rocs_median,
    desired: r => STOP(r).desired_ratio,
    eff: r => STOPDIV(r).effective_scaffolds ? Math.log10(Math.max(STOPDIV(r).effective_scaffolds, 1)) : null,
    hours: r => r.hours,
  };
  let sizeMin = 0, sizeMax = 1;
  if (state.mapSize !== 'uniform' && sizeGetters[state.mapSize]) {
    const svals = validRuns.map(sizeGetters[state.mapSize]).filter(v => v != null);
    if (svals.length) { sizeMin = Math.min(...svals); sizeMax = Math.max(...svals); }
  }
  const getRadius = (r, isFront) => {
    if (state.mapSize === 'uniform') return isFront ? 6.5 : 4.6;
    const v = sizeGetters[state.mapSize](r);
    if (v == null) return 3.8;
    const t = Math.max(0, Math.min(1, (v - sizeMin) / (sizeMax - sizeMin || 1)));
    return 3.5 + t * 5.2 + (isFront ? 1.0 : 0);
  };

  const tickFmt = (v, lo, hi, spec) => {
    if (spec && spec.prec != null) return Number(v).toFixed(spec.prec);
    const span = Math.abs(hi - lo);
    if (span >= 10) return Math.round(v).toLocaleString();
    if (span >= 0.1) return v.toFixed(2);
    if (span >= 0.01) return v.toFixed(3);
    return v.toFixed(4);
  };

  // Compute Paired Arrows across filtered runs
  let pairArrowCount = 0;
  const pairDx = [], pairDy = [];

  const renderPanelSVG = (panelRuns, panelTitle, W, H) => {
    const m = { l: discY ? 92 : 62, r: 24, t: panelTitle ? 32 : 24, b: 48 };
    const logX = !!specX.log && !discX, logY = !!specY.log && !discY;
    const sx = v => logX ? Math.log10(Math.max(v, 1)) : v;
    const sy = v => logY ? Math.log10(Math.max(v, 1)) : v;
    const X = v => m.l + (sx(v) - sx(xmin)) / (sx(xmax) - sx(xmin) || 1) * (W - m.l - m.r);
    const Y = v => H - m.b - (sy(v) - sy(ymin)) / (sy(ymax) - sy(ymin) || 1) * (H - m.t - m.b);

    const linTicks = (lo, hi, n) => Array.from({ length: n + 1 }, (_, i) => lo + (hi - lo) * i / n);
    const logTicksFor = (lo, hi, pxFn, minGap) => {
      const cands = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000].filter(v => v >= lo * 0.99 && v <= hi * 1.01);
      const out = [];
      cands.forEach(v => {
        if (!out.length || Math.abs(pxFn(v) - pxFn(out[out.length - 1])) >= minGap) out.push(v);
      });
      return out;
    };
    const xTicks = discX ? discX.ordered.map((_, i) => i) : (logX ? logTicksFor(xmin, xmax, X, 40) : linTicks(xmin, xmax, 5));
    const yTicks = discY ? discY.ordered.map((_, i) => i) : (logY ? logTicksFor(ymin, ymax, Y, 26) : linTicks(ymin, ymax, 5));

    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;max-height:560px;">
      <defs>
        <marker id="map-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--text-main)" opacity="0.65"/>
        </marker>
      </defs>`;
    if (panelTitle) {
      svg += `<text x="${(m.l + W - m.r) / 2}" y="16" text-anchor="middle" font-size="12" font-weight="700" fill="var(--text-main)">${esc(panelTitle)} (n=${panelRuns.length})</text>`;
    }

    // Gridlines & tick labels
    xTicks.forEach(v => {
      const label = discX ? (specX.fmtCat ? specX.fmtCat(discX.ordered[v]) : discX.ordered[v]) : (logX ? Math.round(v).toLocaleString() : tickFmt(v, xmin, xmax, specX));
      svg += `<line x1="${X(v)}" y1="${m.t}" x2="${X(v)}" y2="${H - m.b}" stroke="var(--border-subtle)"/>
        <text x="${X(v)}" y="${H - m.b + 16}" text-anchor="middle" font-size="10.5" fill="var(--text-soft)">${esc(label)}</text>`;
    });
    yTicks.forEach(v => {
      const label = discY ? (specY.fmtCat ? specY.fmtCat(discY.ordered[v]) : discY.ordered[v]) : (logY ? Math.round(v).toLocaleString() : tickFmt(v, ymin, ymax, specY));
      svg += `<line x1="${m.l}" y1="${Y(v)}" x2="${W - m.r}" y2="${Y(v)}" stroke="var(--border-subtle)"/>
        <text x="${m.l - 8}" y="${Y(v) + 4}" text-anchor="end" font-size="10.5" fill="var(--text-soft)">${esc(label)}</text>`;
    });

    // Axis titles
    svg += `<text x="${(m.l + W - m.r) / 2}" y="${H - 10}" text-anchor="middle" font-size="12" font-weight="600" fill="var(--text-main)">${esc(specX.label)}</text>
      <text x="16" y="${(m.t + H - m.b) / 2}" text-anchor="middle" font-size="12" font-weight="600" fill="var(--text-main)" transform="rotate(-90 16 ${(m.t + H - m.b) / 2})">${esc(specY.label)}</text>`;

    // Reference threshold & prior lines
    if (state.mapOptRefs) {
      (specX.refs || []).forEach(ref => {
        if (ref.val < xmin || ref.val > xmax) return;
        const rx = X(ref.val);
        svg += `<line x1="${rx}" y1="${m.t}" x2="${rx}" y2="${H - m.b}" stroke="${ref.color}" stroke-width="1.2" stroke-dasharray="4 3" opacity="0.7"/>
          <text x="${rx + 3}" y="${m.t + 11}" font-size="9" font-weight="650" fill="${ref.color}" opacity="0.9">${esc(ref.label)}</text>`;
      });
      (specY.refs || []).forEach(ref => {
        if (ref.val < ymin || ref.val > ymax) return;
        const ry = Y(ref.val);
        svg += `<line x1="${m.l}" y1="${ry}" x2="${W - m.r}" y2="${ry}" stroke="${ref.color}" stroke-width="1.2" stroke-dasharray="4 3" opacity="0.7"/>
          <text x="${W - m.r - 4}" y="${ry - 3}" text-anchor="end" font-size="9" font-weight="650" fill="${ref.color}" opacity="0.9">${esc(ref.label)}</text>`;
      });
      if ((state.mapX === 'native_rocs_mean' && state.mapY === 'common_rocs_mean')
        || (state.mapX === 'common_rocs_mean' && state.mapY === 'native_rocs_mean')) {
        const dLo = Math.max(xmin, ymin), dHi = Math.min(xmax, ymax);
        if (dHi > dLo) {
          svg += `<line x1="${X(dLo)}" y1="${Y(dLo)}" x2="${X(dHi)}" y2="${Y(dHi)}" stroke="#64748b" stroke-width="1.6" stroke-dasharray="5 3" opacity="0.85"/>
            <text x="${X(dLo) + 8}" y="${Y(dLo) - 6}" text-anchor="start" font-size="9" font-weight="700" fill="#64748b">y = x (zero inflation)</text>`;
        }
      }
    }

    const items = panelRuns.map(r => ({
      run: r,
      x: jitX(r),
      y: jitY(r),
      rawNumX: numX(r),
      rawNumY: numY(r),
    }));
    const itemById = new Map(items.map(it => [it.run.run_id, it]));

    // Dynamic per-family Pareto frontiers (staircase)
    const frontIds = new Set();
    if (state.mapOptFrontier && specX.dir !== 'none' && specY.dir !== 'none') {
      const famSpecs = [
        { key: 'rocs', color: '#2563eb', dash: '5 4', label: 'SA+ROCS frontier' },
        { key: 'qed', color: '#d97706', dash: '2 3', label: '+QED frontier' },
      ];
      famSpecs.forEach(fs => {
        const sub = items.filter(it => (it.run.family_key || 'rocs') === fs.key);
        const front = _computePareto2D(sub, it => it.rawNumX, it => it.rawNumY, specX.dir, specY.dir);
        front.forEach(it => frontIds.add(it.run.run_id));
        if (front.length > 1) {
          front.sort((a, b) => X(a.x) - X(b.x));
          let d = `M ${X(front[0].x)},${Y(front[0].y)}`;
          for (let i = 0; i < front.length - 1; i++) {
            const px1 = X(front[i].x), py1 = Y(front[i].y);
            const px2 = X(front[i + 1].x), py2 = Y(front[i + 1].y);
            if (specX.dir === 'max') d += ` L ${px1},${py2} L ${px2},${py2}`;
            else d += ` L ${px2},${py1} L ${px2},${py2}`;
          }
          svg += `<path d="${d}" fill="none" stroke="${fs.color}" stroke-width="1.8" stroke-dasharray="${fs.dash}" opacity="0.72"/>`;
        }
      });
    }

    // Paired Arrows layer
    if (state.mapPairBy !== 'none') {
      if (state.mapPairBy === 'prior_to_stop' || state.mapPairBy === 'peak_to_stop') {
        const isPrior = state.mapPairBy === 'prior_to_stop';
        const gx = isPrior ? specX.priorGet : specX.peakGet;
        const gy = isPrior ? specY.priorGet : specY.peakGet;
        if (gx && gy) {
          items.forEach(it => {
            const ox = discX ? discX.idx.get(String(gx(it.run))) : gx(it.run);
            const oy = discY ? discY.idx.get(String(gy(it.run))) : gy(it.run);
            if (ox == null || oy == null) return;
            const x1 = X(ox), y1 = Y(oy), x2 = X(it.x), y2 = Y(it.y);
            if (Math.hypot(x2 - x1, y2 - y1) < 2) return;
            svg += `<circle cx="${x1}" cy="${y1}" r="2.2" fill="var(--text-soft)" opacity="0.55"/>
              <line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="var(--text-main)" stroke-width="1.1" opacity="0.38" marker-end="url(#map-arrow)"/>`;
            pairArrowCount++;
            pairDx.push(it.rawNumX - ox);
            pairDy.push(it.rawNumY - oy);
          });
        }
      } else {
        const pairKey = state.mapPairBy;
        const allAxes = [
          'scheme', 'prtd_distance_metric', 'epsilon', 'n_samples', 'minimize',
          'reference_conformers', 'max_conformers', 'include_qed', 'color_ff',
          'alignment_shape_weight', 'rocs_shape_weight', 'rocs_color_weight',
          'rocs_shape_alpha', 'rocs_shape_beta', 'rocs_color_alpha', 'rocs_color_beta',
          'dissim_fp', 'beta',
        ];
        const fixedAxes = allAxes.filter(a => a !== pairKey);
        const order = PARAM_ORDERS[pairKey] || [];
        const groups = new Map();
        items.forEach(it => {
          const ax = it.run.axes || {};
          if (ax[pairKey] == null) return;
          const sig = fixedAxes.map(k => String(ax[k])).join('|');
          if (!groups.has(sig)) groups.set(sig, []);
          groups.get(sig).push(it);
        });
        groups.forEach(list => {
          list.sort((a, b) => {
            const va = String((a.run.axes || {})[pairKey]), vb = String((b.run.axes || {})[pairKey]);
            const ia = order.map(String).indexOf(va), ib = order.map(String).indexOf(vb);
            if (ia >= 0 && ib >= 0) return ia - ib;
            return va.localeCompare(vb);
          });
          // Deduplicate same step level if repeated, take first representative per level
          const byLevel = [];
          const seenLvl = new Set();
          list.forEach(it => {
            const lv = String((it.run.axes || {})[pairKey]);
            if (!seenLvl.has(lv)) { seenLvl.add(lv); byLevel.push(it); }
          });
          for (let i = 0; i < byLevel.length - 1; i++) {
            const a = byLevel[i], b = byLevel[i + 1];
            const x1 = X(a.x), y1 = Y(a.y), x2 = X(b.x), y2 = Y(b.y);
            if (Math.hypot(x2 - x1, y2 - y1) >= 2) {
              svg += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="var(--text-main)" stroke-width="1.25" opacity="0.48" marker-end="url(#map-arrow)"/>`;
            }
            pairArrowCount++;
            pairDx.push(b.rawNumX - a.rawNumX);
            pairDy.push(b.rawNumY - a.rawNumY);
          }
        });
      }
    }

    // Group median & IQR crosshairs
    if (state.mapOptCentroids) {
      const grpMap = new Map();
      items.forEach(it => {
        const key = !isContColor ? getColorCategory(it.run)
          : (discX ? String(getRawX(it.run)) : (discY ? String(getRawY(it.run)) : String((it.run.axes || {}).scheme || 'all')));
        if (!grpMap.has(key)) grpMap.set(key, []);
        grpMap.get(key).push(it);
      });
      grpMap.forEach((list, key) => {
        if (list.length < 2) return;
        const qx = _quantiles(list.map(i => i.rawNumX)), qy = _quantiles(list.map(i => i.rawNumY));
        const mx = X(qx.med), my = Y(qy.med);
        const col = !isContColor ? ((CAT_PALETTE[state.mapColor] || {})[key] || VCOLOR[key] || 'var(--text-main)') : 'var(--text-main)';
        svg += `<line x1="${X(qx.q25)}" y1="${my}" x2="${X(qx.q75)}" y2="${my}" stroke="${col}" stroke-width="2.2" opacity="0.85"/>
          <line x1="${mx}" y1="${Y(qy.q25)}" x2="${mx}" y2="${Y(qy.q75)}" stroke="${col}" stroke-width="2.2" opacity="0.85"/>
          <circle cx="${mx}" cy="${my}" r="5.5" fill="${col}" stroke="#fff" stroke-width="2"/>`;
      });
    }

    // Points (sorted so muted gray background points draw first and Pareto ★ / 2D-dissim / winners draw on top)
    const drawItems = items.map(it => {
      const r = it.run;
      const isFront = frontIds.has(r.run_id);
      const isMedal = !!(r.rank && r.rank <= 5);
      const isPinned = r.run_id === state.mapPinA || r.run_id === state.mapPinB;
      const isAnchor = !!(state.highlightBlackAnchor && r.isBaselineAnchor);
      const isDissimHi = !!(state.mapOptHiDissim && _hasDissim(r));
      const isTverskyColorFocus = (state.mapColor === 'rocs_weights' || state.mapColor === 'cs_ratio' || state.mapColor === 'rocs_color_alpha');
      const isTverskyHi = isTverskyColorFocus && _isTverskyRun(r);
      const isFadedBg = (state.mapColor === 'dissim' && !_isPhase2Run(r)) || (isTverskyColorFocus && !_isTverskyRun(r));
      const isPriority = isFront || isMedal || isPinned || isAnchor || isDissimHi || isTverskyHi;
      const isGrayDom = state.mapOptGrayDom && !isPriority;
      const isGrayLow = state.highlightGrayLow && !!r.beatenByOne && !isPriority;
      const isMutedGray = isGrayDom || isGrayLow;
      const layer = isPinned ? 5 : ((isDissimHi || isTverskyHi) ? 4 : (isAnchor ? 3 : (isFront || isMedal ? 2 : (isMutedGray || isFadedBg ? 0 : 1))));
      return { it, isFront, isMedal, isPinned, isAnchor, isDissimHi, isTverskyHi, isFadedBg, isMutedGray, layer };
    }).sort((a, b) => a.layer - b.layer);

    drawItems.forEach(({ it: { run: r, x, y }, isFront, isMedal, isPinned, isAnchor, isDissimHi, isTverskyHi, isFadedBg, isMutedGray }) => {
      const cx = X(x), cy = Y(y);
      const matched = matchSearch(r);
      const baseRadius = getRadius(r, isFront || isMedal || isAnchor || isDissimHi || isTverskyHi);
      const radius = isMutedGray ? Math.max(3.0, baseRadius * 0.82) : baseRadius;
      const col = isMutedGray ? '#94a3b8' : getColor(r);
      const shape = getShape(r);
      const opacity = !matched ? 0.10 : (isMutedGray ? 0.28 : (isFadedBg ? 0.34 : (isFront || isMedal || isPinned || isAnchor || isDissimHi || isTverskyHi ? 0.96 : 0.84)));
      const stroke = isPinned ? '#ec4899' : (isAnchor ? '#000000' : (isTverskyHi ? '#0f172a' : (isMedal ? '#f59e0b' : (isFront ? 'var(--text-main)' : (isMutedGray ? '#cbd5e1' : '#ffffff')))));
      const strokeW = isPinned ? 2.8 : (isAnchor ? 3.2 : (isTverskyHi ? 1.8 : (isMedal ? 2.4 : (isFront ? 1.8 : (isMutedGray ? 0.7 : 0.9)))));
      svg += `<g class="map-pt" data-run-id="${esc(r.run_id)}" style="cursor:pointer;">`;
      if (isDissimHi && matched) {
        svg += `<circle cx="${cx}" cy="${cy}" r="${radius + 3.8}" fill="none" stroke="${_dissimHaloColor(r)}" stroke-width="2.2" opacity="0.92" pointer-events="none"/>`;
      }
      svg += `${_shapePath(shape, cx, cy, radius)} fill="${col}" fill-opacity="${opacity}" stroke="${stroke}" stroke-width="${strokeW}"/>`;
      if (isFront && matched) {
        svg += `<text x="${cx}" y="${cy - radius - 3}" text-anchor="middle" font-size="10" font-weight="800" fill="#f59e0b" pointer-events="none">★</text>`;
      }
      if (isMedal && matched) {
        svg += `<text x="${cx + radius + 3}" y="${cy + 3}" font-size="9.5" font-weight="800" fill="var(--text-main)" pointer-events="none">#${r.rank}</text>`;
      }
      svg += `</g>`;
    });

    svg += `</svg>`;
    return { svg, frontCount: frontIds.size, itemById };
  };

  const p = renderPanelSVG(validRuns, '', 960, 490);
  const totalFront = p.frontCount;
  $('scatter-box').innerHTML = p.svg;

  // Interactive Tooltip + Click / Shift+Click Pinning
  const tip = $('map-tooltip');
  const runMap = new Map(validRuns.map(r => [r.run_id, r]));
  $('scatter-box').querySelectorAll('.map-pt').forEach(el => {
    const rid = el.getAttribute('data-run-id');
    const r = runMap.get(rid);
    if (!r) return;
    el.addEventListener('mouseenter', e => {
      tip.innerHTML = _tooltipHtml(r);
      tip.style.display = 'block';
      tip.style.left = Math.min(window.innerWidth - 340, e.clientX + 14) + 'px';
      tip.style.top = Math.min(window.innerHeight - 260, Math.max(10, e.clientY - 20)) + 'px';
    });
    el.addEventListener('mousemove', e => {
      tip.style.left = Math.min(window.innerWidth - 340, e.clientX + 14) + 'px';
      tip.style.top = Math.min(window.innerHeight - 260, Math.max(10, e.clientY - 20)) + 'px';
    });
    el.addEventListener('mouseleave', () => { tip.style.display = 'none'; });
    el.addEventListener('click', e => {
      if (e.shiftKey || e.altKey) {
        if (!state.mapPinA || (state.mapPinA && state.mapPinB)) {
          state.mapPinA = rid; state.mapPinB = null;
        } else if (state.mapPinA !== rid) {
          state.mapPinB = rid;
        }
        renderPinBar();
        drawScatter();
      } else {
        showRunModalById(rid);
      }
    });
  });

  // Summary Banner
  const droppedCount = runs.length - validRuns.length;
  const critLabel = (RANK_CRITERIA[state.rankCriterion] || {}).label || state.rankCriterion;
  const presetMeta = state.activeMapPreset ? MAP_PRESETS[state.activeMapPreset] : null;
  let banner = `<span>Showing <b>${validRuns.length}</b> runs</span>
    <span>Pareto ★: <b>${totalFront}</b></span>
    <span>Medals (#1–5): <b>${esc(critLabel)}</b></span>`;
  if (presetMeta && presetMeta.desc) {
    banner += `<span style="color:var(--brand-blue);font-weight:600;">· ${esc(presetMeta.desc)}</span>`;
  }
  if (droppedCount > 0) {
    banner += `<span style="color:var(--v-concentrated);"><b>${droppedCount}</b> hidden (missing ${esc(specX.short)} or ${esc(specY.short)})</span>`;
    if (state.showArchived && state.mapX !== 'eff') {
      banner += `<button type="button" class="btn sm" id="btn-map-use-effscaf" style="margin-left:4px;">Plot all via Effective Scaffolds</button>`;
    }
  }
  if (state.mapPairBy !== 'none') {
    const mx = _median(pairDx), my = _median(pairDy);
    const fmtD = (v, spec) => v == null ? '—' : ((v >= 0 ? '+' : '') + num(v, spec && spec.prec != null ? spec.prec : 3));
    banner += `<span>Matched arrows (<b>${pairArrowCount}</b>): median ΔX=<b>${fmtD(mx, specX)}</b>, ΔY=<b>${fmtD(my, specY)}</b></span>`;
  }
  $('map-summary-banner').innerHTML = banner;
  if ($('btn-map-use-effscaf')) {
    $('btn-map-use-effscaf').onclick = () => {
      state.mapX = 'eff';
      if ($('map-x-metric')) $('map-x-metric').value = 'eff';
      drawScatter();
    };
  }

  // Legend
  let legendHtml = '';
  if (state.mapColor === 'verdict') {
    legendHtml += Object.entries(VCOLOR).filter(([k]) => state.verdictsOn.has(k)).map(([k, c]) =>
      `<span><span class="map-dot-sample" style="background:${c}"></span>${k}</span>`).join('');
  } else if (isContColor) {
    legendHtml += `<span>Color (${esc(state.mapColor)}): ${num(contMin, 3)}
      <span style="display:inline-block;width:72px;height:9px;border-radius:4px;vertical-align:middle;margin:0 4px;background:linear-gradient(90deg,#3b0f70,#8c2981,#de4968,#fe9f6d,#fcfdbf);"></span>
      ${num(contMax, 3)}</span>`;
  } else {
    const pal = CAT_PALETTE[state.mapColor] || {};
    const cats = [...new Set(validRuns.map(getColorCategory))].sort();
    const fmtCat = c => state.mapColor === 'include_qed' ? (c === 'true' ? '+QED' : 'SA+ROCS') : c;
    legendHtml += cats.map(c => `<span><span class="map-dot-sample" style="background:${pal[c] || '#64748b'}"></span>${esc(fmtCat(c))}</span>`).join('');
  }
  if (state.mapOptGrayDom || state.highlightGrayLow) {
    legendHtml += `<span><span class="map-dot-sample" style="background:#94a3b8;opacity:0.45;"></span>Dominated / gray</span>`;
  }
  if (state.mapOptHiDissim && validRuns.some(_hasDissim)) {
    legendHtml += `<span style="font-weight:650;"><span style="display:inline-block;width:10px;height:10px;border-radius:50%;border:2px solid #0d9488;vertical-align:middle;margin-right:3px;"></span>2D:murcko <span style="display:inline-block;width:10px;height:10px;border-radius:50%;border:2px solid #7c3aed;vertical-align:middle;margin:0 3px 0 6px;"></span>2D:rdkfp halo</span>`;
  }
  if (state.mapShape === 'family') legendHtml += `<span style="margin-left:8px;">● SA+ROCS · ◆ +QED</span>`;
  else if (state.mapShape === 'scheme') legendHtml += `<span style="margin-left:8px;">● PRCD · ▲ WS · ◆ PRTD · ■ HARR</span>`;
  else if (state.mapShape === 'minimize') legendHtml += `<span style="margin-left:8px;">● opt · ■ raw</span>`;
  legendHtml += `<span style="margin-left:8px;font-weight:650;">★ = active Pareto frontier · #1–5 = top ranked · <i>Shift+Click two dots to compare</i></span>`;
  $('map-legend').innerHTML = legendHtml;
  renderPinBar();
}

function renderPinBar() {
  const bar = $('map-pin-bar');
  if (!bar) return;
  if (!state.mapPinA && !state.mapPinB) { bar.classList.remove('active'); bar.innerHTML = ''; return; }
  bar.classList.add('active');
  bar.innerHTML = `<b>Pinned for Compare:</b>
    <span>A: <code>${esc(state.mapPinA || '—')}</code></span>
    <span>B: <code>${esc(state.mapPinB || 'Shift+Click 2nd run')}</code></span>
    ${state.mapPinA && state.mapPinB ? `<button class="btn sm active" id="btn-map-open-cmp">⚖️ Open in Comparator</button>` : ''}
    <button class="btn sm" id="btn-map-clear-pins">Clear</button>`;
  if ($('btn-map-open-cmp')) {
    $('btn-map-open-cmp').onclick = () => {
      state.cmpA = state.mapPinA;
      state.cmpB = state.mapPinB;
      const tab = document.querySelector('.nav-tab[data-view="view-compare"]');
      if (tab) tab.click();
    };
  }
  $('btn-map-clear-pins').onclick = () => {
    state.mapPinA = null; state.mapPinB = null;
    renderPinBar();
    if (state.explorerMode === '3d') drawScatter3D();
    else drawScatter();
  };
}

