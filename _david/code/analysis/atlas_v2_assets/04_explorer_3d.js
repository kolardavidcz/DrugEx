// ----------------------------------------------------------------------------- INTERACTIVE 3D CUBE EXPLORER
let _pts3dScreen = [];
let _canvas3dBound = false;

function _resolveExplorerColorAndSize(validRuns) {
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
    geometry: { 'K1 · raw': '#0ea5e9', 'K1 · opt': '#2563eb', 'K4 · raw': '#f59e0b', 'K4 · opt': '#dc2626', 'K8 · raw': '#10b981', 'K16 · raw': '#7c3aed' },
    dissim: { off: '#cbd5e1', 'β=0.2': '#f59e0b', murcko_ecfp4: '#0d9488', 'murcko_ecfp4 · β=0.2': '#ea580c', rdkfp: '#7c3aed', 'rdkfp · β=0.2': '#dc2626' },
  };
  const contGetters = {
    common_rocs_mean: r => COMMON3D(r).common_rocs_mean,
    rocs_inflation_gap: r => COMMON3D(r).rocs_inflation_gap,
    desired: r => STOP(r).desired_ratio,
    butina_desired: r => STOPDIV(r).butina_desired,
    scaffold_butina_desired: r => STOPDIV(r).scaffold_butina_desired,
    csk_desired: r => STOPDIV(r).csk_desired,
    sed_csk_desired: r => STOPDIV(r).sed_csk_desired,
    rocs: r => STOP(r).rocs_median,
    rocs_gain: ROCS_GAIN,
  };
  const isCont = !!contGetters[state.mapColor];
  let cMin = 0, cMax = 1;
  if (isCont) {
    const vals = validRuns.map(contGetters[state.mapColor]).filter(v => v != null);
    if (vals.length) { cMin = Math.min(...vals); cMax = Math.max(...vals); }
  }
  const getCat = r => {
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
    if (isCont) {
      const v = contGetters[state.mapColor](r);
      return v == null ? '#94a3b8' : _viridisColor((v - cMin) / (cMax - cMin || 1));
    }
    return (CAT_PALETTE[state.mapColor] || {})[getCat(r)] || '#64748b';
  };
  let sMin = 0, sMax = 1;
  const sGet = contGetters[state.mapSize];
  if (state.mapSize !== 'uniform' && sGet) {
    const svals = validRuns.map(sGet).filter(v => v != null);
    if (svals.length) { sMin = Math.min(...svals); sMax = Math.max(...svals); }
  }
  const getRadius = (r, isFront) => {
    if (state.mapSize === 'uniform' || !sGet) return isFront ? 7 : 5;
    const v = sGet(r);
    if (v == null) return 4;
    const t = Math.max(0, Math.min(1, (v - sMin) / (sMax - sMin || 1)));
    return 3.8 + t * 5.2 + (isFront ? 1.2 : 0);
  };
  return { CAT_PALETTE, isCont, cMin, cMax, getCat, getColor, getRadius };
}

function drawScatter3D() {
  const canvas = $('scatter-3d-canvas');
  if (!canvas) return;
  const runs = DATA.runs.filter(r => passesGlobalFilters(r));
  const withDynamicDiscrete = baseSpec => {
    if (!baseSpec || !baseSpec.discrete) return baseSpec;
    const list = baseSpec.discrete.map(String);
    runs.forEach(r => {
      const v = baseSpec.get(r);
      if (v != null && !list.includes(String(v))) list.push(String(v));
    });
    return { ...baseSpec, discrete: list };
  };
  const specX = withDynamicDiscrete(MAP_FIELDS[state.mapX] || MAP_FIELDS.desired);
  const specY = withDynamicDiscrete(MAP_FIELDS[state.mapY] || MAP_FIELDS.rocs);
  const specZ = withDynamicDiscrete(MAP_FIELDS[state.mapZ] || MAP_FIELDS.butina_desired);

  const toNum = (spec, r) => {
    const v = spec.get(r);
    if (v == null) return null;
    if (spec.discrete) {
      const idx = spec.discrete.indexOf(String(v));
      return idx >= 0 ? idx : null;
    }
    const n = Number(v);
    return Number.isFinite(n) ? (spec.log ? Math.log10(Math.max(n, 1)) : n) : null;
  };
  const rawPts = runs.map(r => ({
    run: r, xv: toNum(specX, r), yv: toNum(specY, r), zv: toNum(specZ, r),
  })).filter(p => p.xv != null && p.yv != null && p.zv != null);

  const validRuns = rawPts.map(p => p.run);
  const { CAT_PALETTE, isCont, cMin, cMax, getCat, getColor, getRadius } = _resolveExplorerColorAndSize(validRuns);
  const frontSet = state.mapOptFrontier ? _computePareto3D(rawPts, specX.dir, specY.dir, specZ.dir) : new Set();

  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(320, Math.round(rect.width || 960));
  const cssH = 520;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== cssW * dpr || canvas.height !== cssH * dpr) {
    canvas.width = cssW * dpr;
    canvas.height = cssH * dpr;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const cs = getComputedStyle(document.documentElement);
  const colText = (cs.getPropertyValue('--text-main') || '#0f172a').trim();
  const colMuted = (cs.getPropertyValue('--text-muted') || '#64748b').trim();
  const colGrid = (cs.getPropertyValue('--border-strong') || '#cbd5e1').trim();
  const colBg = (cs.getPropertyValue('--bg-page') || '#f8fafc').trim();
  ctx.fillStyle = colBg;
  ctx.fillRect(0, 0, cssW, cssH);

  if (!rawPts.length) {
    ctx.fillStyle = colMuted;
    ctx.font = '600 13px system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('No runs have finite X, Y, and Z values under current filters.', cssW / 2, cssH / 2);
    _pts3dScreen = [];
    $('map-summary-banner').innerHTML = `<span>Showing <b>0</b> runs in 3D</span>`;
    return;
  }

  const boundsFor = (arr, spec) => {
    if (spec.fixed) return [spec.fixed[0], spec.fixed[1]];
    let lo = Math.min(...arr), hi = Math.max(...arr);
    if (spec.includeZero) { lo = Math.min(0, lo); hi = Math.max(0, hi); }
    const span = hi - lo || Math.abs(hi) || 1;
    const padLo = (spec.includeZero && lo === 0) ? 0 : span * 0.05;
    const padHi = (spec.includeZero && hi === 0) ? 0 : span * 0.06;
    return [lo - padLo, hi + padHi];
  };
  const [x0, x1] = boundsFor(rawPts.map(p => p.xv), specX);
  const [y0, y1] = boundsFor(rawPts.map(p => p.yv), specY);
  const [z0, z1] = boundsFor(rawPts.map(p => p.zv), specZ);
  const norm = (v, lo, hi) => -1 + 2 * (v - lo) / (hi - lo || 1);

  const cy = Math.cos(state.rotYaw), sy = Math.sin(state.rotYaw);
  const cp = Math.cos(state.rotPitch), sp = Math.sin(state.rotPitch);
  const scale = Math.min(cssW, cssH) * 0.285 * state.zoom3d;
  const cx0 = cssW * 0.5, cy0 = cssH * 0.52;

  const project = (nx, ny, nz) => {
    // Rotate around vertical Z-up axis (yaw), then tilt (pitch); map Z to screen up
    const rx = nx * cy - ny * sy;
    const ry = nx * sy + ny * cy;
    const rz = nz;
    const ty = ry * cp - rz * sp;
    const tz = ry * sp + rz * cp;
    const persp = 4.6 / (4.6 - ty * 0.85);
    return { sx: cx0 + rx * scale * persp, sy: cy0 - tz * scale * persp, depth: ty, persp };
  };

  // Floor grid (z = -1)
  ctx.strokeStyle = colGrid;
  ctx.lineWidth = 0.7;
  ctx.globalAlpha = 0.45;
  for (let i = 0; i <= 4; i++) {
    const t = -1 + 0.5 * i;
    const a1 = project(t, -1, -1), a2 = project(t, 1, -1);
    ctx.beginPath(); ctx.moveTo(a1.sx, a1.sy); ctx.lineTo(a2.sx, a2.sy); ctx.stroke();
    const b1 = project(-1, t, -1), b2 = project(1, t, -1);
    ctx.beginPath(); ctx.moveTo(b1.sx, b1.sy); ctx.lineTo(b2.sx, b2.sy); ctx.stroke();
  }
  // Cube bounding edges
  ctx.globalAlpha = 0.58;
  ctx.lineWidth = 1.0;
  const edges = [
    [[1,-1,-1],[1,1,-1]], [[1,-1,-1],[1,-1,1]], [[-1,1,-1],[1,1,-1]],
    [[-1,1,-1],[-1,1,1]], [[-1,-1,1],[1,-1,1]], [[-1,-1,1],[-1,1,1]],
    [[1,1,-1],[1,1,1]], [[1,-1,1],[1,1,1]], [[-1,1,1],[1,1,1]],
  ];
  edges.forEach(([a, b]) => {
    const pa = project(a[0], a[1], a[2]), pb = project(b[0], b[1], b[2]);
    ctx.beginPath(); ctx.moveTo(pa.sx, pa.sy); ctx.lineTo(pb.sx, pb.sy); ctx.stroke();
  });
  // Primary X, Y, Z axes radiating from origin (-1, -1, -1)
  ctx.strokeStyle = colText;
  ctx.lineWidth = 1.9;
  ctx.globalAlpha = 0.72;
  [
    [[-1,-1,-1],[1,-1,-1]],
    [[-1,-1,-1],[-1,1,-1]],
    [[-1,-1,-1],[-1,-1,1]],
  ].forEach(([a, b]) => {
    const pa = project(a[0], a[1], a[2]), pb = project(b[0], b[1], b[2]);
    ctx.beginPath(); ctx.moveTo(pa.sx, pa.sy); ctx.lineTo(pb.sx, pb.sy); ctx.stroke();
  });
  // Origin marker dot at (-1, -1, -1)
  const pOrig = project(-1, -1, -1);
  ctx.globalAlpha = 0.85;
  ctx.fillStyle = colText;
  ctx.beginPath(); ctx.arc(pOrig.sx, pOrig.sy, 3.2, 0, Math.PI * 2); ctx.fill();
  ctx.globalAlpha = 1;

  // Project and depth-sort points back-to-front
  const projected = rawPts.map(p => {
    const nx = norm(p.xv, x0, x1), ny = norm(p.yv, y0, y1), nz = norm(p.zv, z0, z1);
    const pr = project(nx, ny, nz);
    const fl = project(nx, ny, -1);
    const isFront = frontSet.has(p.run.run_id);
    const isMedal = !!(p.run.rank && p.run.rank <= 5);
    const isPinned = p.run.run_id === state.mapPinA || p.run.run_id === state.mapPinB;
    const isAnchor = !!(state.highlightBlackAnchor && p.run.isBaselineAnchor);
    const isTverskyColorFocus = (state.mapColor === 'rocs_weights' || state.mapColor === 'cs_ratio' || state.mapColor === 'rocs_color_alpha');
    const isTverskyHi = isTverskyColorFocus && _isTverskyRun(p.run);
    const isDissimHi = !!(state.mapOptHiDissim && _hasDissim(p.run));
    const isPriority = isFront || isMedal || isPinned || isAnchor || isDissimHi || isTverskyHi;
    const isPhase2ColorFocus = (state.mapColor === 'dissim' && !_isPhase2Run(p.run)) || (isTverskyColorFocus && !_isTverskyRun(p.run));
    const isMutedGray = (state.mapOptGrayDom && !isPriority) || (state.highlightGrayLow && !!p.run.beatenByOne && !isPriority);
    const matched = matchSearch(p.run);
    const radius = getRadius(p.run, isFront || isDissimHi) * (0.85 + 0.15 * pr.persp) * (isMutedGray ? 0.82 : 1.0);
    return { run: p.run, pr, fl, isFront, isPinned, isDissimHi, isPhase2ColorFocus, isMutedGray, matched, radius, col: isMutedGray ? '#94a3b8' : getColor(p.run) };
  }).sort((a, b) => a.pr.depth - b.pr.depth);

  // Drop stems first
  if (state.show3dStems) {
    ctx.lineWidth = 0.85;
    projected.forEach(item => {
      ctx.strokeStyle = item.isDissimHi ? _dissimHaloColor(item.run) : (item.isFront ? '#f59e0b' : item.col);
      ctx.globalAlpha = !item.matched ? 0.04 : (item.isMutedGray || item.isPhase2ColorFocus ? 0.08 : (item.isDissimHi ? 0.72 : (item.isFront ? 0.55 : 0.25)));
      ctx.beginPath();
      ctx.moveTo(item.fl.sx, item.fl.sy);
      ctx.lineTo(item.pr.sx, item.pr.sy);
      ctx.stroke();
    });
  }

  // Draw spheres/dots back-to-front
  projected.forEach(item => {
    const isPinned = item.isPinned;
    if (item.isDissimHi && item.matched) {
      ctx.globalAlpha = 0.92;
      ctx.beginPath();
      ctx.arc(item.pr.sx, item.pr.sy, item.radius + 3.5, 0, Math.PI * 2);
      ctx.lineWidth = 2.2;
      ctx.strokeStyle = _dissimHaloColor(item.run);
      ctx.stroke();
    }
    ctx.globalAlpha = !item.matched ? 0.10 : (item.isMutedGray ? 0.24 : (item.isPhase2ColorFocus ? 0.34 : (item.isFront || isPinned || item.isDissimHi ? 0.96 : 0.84)));
    ctx.beginPath();
    ctx.arc(item.pr.sx, item.pr.sy, item.radius, 0, Math.PI * 2);
    ctx.fillStyle = item.col;
    ctx.fill();
    ctx.lineWidth = isPinned ? 2.8 : (item.isFront ? 2.2 : (item.isMutedGray ? 0.7 : 0.9));
    ctx.strokeStyle = isPinned ? '#ec4899' : (item.isFront ? '#f59e0b' : (item.isMutedGray ? '#cbd5e1' : '#ffffff'));
    ctx.stroke();
    if (item.isFront && item.matched) {
      ctx.globalAlpha = 1;
      ctx.fillStyle = '#f59e0b';
      ctx.font = '800 10px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('★', item.pr.sx, item.pr.sy - item.radius - 3);
    }
  });

  // Axis tick labels (min / mid / max) + axis titles + ideal corner marker
  const fmtTick3d = (v, spec) => {
    if (spec.discrete) {
      const idx = Math.round(v);
      return spec.discrete[idx] != null ? String(spec.discrete[idx]) : '';
    }
    if (Math.abs(v) < 1e-9) return '0';
    if (spec.prec === 0) return Math.round(v).toLocaleString();
    const p = spec.prec != null ? Math.min(2, spec.prec) : (Math.abs(v) >= 10 ? 0 : 2);
    return Number(v).toFixed(p);
  };
  const drawPill = (txt, pt, { font = '600 9.5px system-ui, sans-serif', fg = colMuted, bgAlpha = 0.80, h = 14 } = {}) => {
    if (!txt) return;
    ctx.font = font;
    ctx.textAlign = 'center';
    const tw = ctx.measureText(txt).width;
    const padX = 4;
    const bx = Math.max(4, Math.min(cssW - tw - padX * 2 - 4, pt.sx - tw / 2 - padX));
    const by = Math.max(4, Math.min(cssH - h - 4, pt.sy - h * 0.65));
    ctx.globalAlpha = bgAlpha;
    ctx.fillStyle = colBg;
    ctx.fillRect(bx, by, tw + padX * 2, h);
    ctx.globalAlpha = 1;
    ctx.fillStyle = fg;
    ctx.fillText(txt, bx + (tw + padX * 2) / 2, by + h - 3.5);
  };
  const tickStops = [-1, 0, 1];
  const drawTickMark = (a, b) => {
    const pa = project(a[0], a[1], a[2]), pb = project(b[0], b[1], b[2]);
    ctx.strokeStyle = colText; ctx.lineWidth = 1.1; ctx.globalAlpha = 0.65;
    ctx.beginPath(); ctx.moveTo(pa.sx, pa.sy); ctx.lineTo(pb.sx, pb.sy); ctx.stroke();
  };
  tickStops.forEach(t => {
    const frac = (t + 1) / 2;
    drawTickMark([t, -1, -1], [t, -1.07, -1]);
    drawPill(fmtTick3d(x0 + (x1 - x0) * frac, specX), project(t, -1.16, -1.06));
    drawTickMark([-1, t, -1], [-1.07, t, -1]);
    drawPill(fmtTick3d(y0 + (y1 - y0) * frac, specY), project(-1.17, t, -1.06));
    drawTickMark([-1, -1, t], [-1.07, -1.07, t]);
    drawPill(fmtTick3d(z0 + (z1 - z0) * frac, specZ), project(-1.17, -1.17, t === -1 ? -0.84 : t));
  });
  drawPill(`X: ${specX.short} →`, project(0, -1.40, -1.15), { font: '700 11px system-ui, sans-serif', fg: colText, bgAlpha: 0.88, h: 16 });
  drawPill(`Y: ${specY.short} →`, project(-1.42, 0, -1.15), { font: '700 11px system-ui, sans-serif', fg: colText, bgAlpha: 0.88, h: 16 });
  drawPill(`↑ Z: ${specZ.short}`, project(-1.26, -1.26, 1.18), { font: '700 11px system-ui, sans-serif', fg: colText, bgAlpha: 0.88, h: 16 });
  if (specX.dir !== 'none' && specY.dir !== 'none' && specZ.dir !== 'none') {
    const ix = specX.dir === 'max' ? 1 : -1;
    const iy = specY.dir === 'max' ? 1 : -1;
    const iz = specZ.dir === 'max' ? 1 : -1;
    drawPill('★ ideal', project(ix * 1.08, iy * 1.08, iz * 1.08), { font: '800 9.5px system-ui, sans-serif', fg: '#d97706', bgAlpha: 0.86, h: 14 });
  }
  ctx.globalAlpha = 1;
  _pts3dScreen = projected;

  // Bind mouse drag / zoom / hover / click once
  if (!_canvas3dBound) {
    _canvas3dBound = true;
    let dragging = false, moved = false, lx0 = 0, ly0 = 0;
    const tip = $('map-tooltip');
    const hitAt = (mx, my) => {
      for (let i = _pts3dScreen.length - 1; i >= 0; i--) {
        const it = _pts3dScreen[i];
        const dx = mx - it.pr.sx, dy = my - it.pr.sy;
        if (dx * dx + dy * dy <= Math.pow(it.radius + 4, 2)) return it;
      }
      return null;
    };
    canvas.addEventListener('pointerdown', e => {
      dragging = true; moved = false; lx0 = e.clientX; ly0 = e.clientY;
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener('pointermove', e => {
      const r = canvas.getBoundingClientRect();
      if (dragging) {
        const dx = e.clientX - lx0, dy = e.clientY - ly0;
        if (Math.abs(dx) + Math.abs(dy) > 2) moved = true;
        lx0 = e.clientX; ly0 = e.clientY;
        state.rotYaw += dx * 0.008;
        state.rotPitch = Math.max(-1.55, Math.min(1.56, state.rotPitch + dy * 0.008));
        tip.style.display = 'none';
        drawScatter3D();
        return;
      }
      const hit = hitAt(e.clientX - r.left, e.clientY - r.top);
      if (hit) {
        canvas.style.cursor = 'pointer';
        tip.innerHTML = _tooltipHtml(hit.run);
        tip.style.display = 'block';
        tip.style.left = Math.min(window.innerWidth - 340, e.clientX + 14) + 'px';
        tip.style.top = Math.min(window.innerHeight - 260, Math.max(10, e.clientY - 20)) + 'px';
      } else {
        canvas.style.cursor = 'grab';
        tip.style.display = 'none';
      }
    });
    canvas.addEventListener('pointerup', e => {
      if (!dragging) return;
      dragging = false;
      if (!moved) {
        const r = canvas.getBoundingClientRect();
        const hit = hitAt(e.clientX - r.left, e.clientY - r.top);
        if (hit) {
          tip.style.display = 'none';
          const rid = hit.run.run_id;
          if (e.shiftKey || e.altKey) {
            if (!state.mapPinA || (state.mapPinA && state.mapPinB)) { state.mapPinA = rid; state.mapPinB = null; }
            else if (state.mapPinA !== rid) state.mapPinB = rid;
            renderPinBar();
            drawScatter3D();
          } else {
            showRunModalById(rid);
          }
        }
      }
    });
    canvas.addEventListener('pointerleave', () => { tip.style.display = 'none'; });
    canvas.addEventListener('wheel', e => {
      e.preventDefault();
      state.zoom3d = Math.max(0.55, Math.min(2.2, state.zoom3d * (e.deltaY < 0 ? 1.1 : 0.91)));
      drawScatter3D();
    }, { passive: false });
  }

  // Banner & Legend
  const presetMeta = state.activeMapPreset ? MAP_PRESETS[state.activeMapPreset] : null;
  const dropped = runs.length - rawPts.length;
  let banner = `<span><b>3D Cube:</b> showing <b>${rawPts.length}</b> runs</span>
    <span>3D Pareto ★: <b>${frontSet.size}</b></span>`;
  if (presetMeta && presetMeta.desc) banner += `<span style="color:var(--brand-blue);font-weight:600;">· ${esc(presetMeta.desc)}</span>`;
  if (dropped > 0) banner += `<span style="color:var(--v-concentrated);"><b>${dropped}</b> hidden (missing X/Y/Z)</span>`;
  $('map-summary-banner').innerHTML = banner;

  let legendHtml = '';
  if (state.mapColor === 'verdict') {
    legendHtml += Object.entries(VCOLOR).filter(([k]) => state.verdictsOn.has(k)).map(([k, c]) =>
      `<span><span class="map-dot-sample" style="background:${c}"></span>${k}</span>`).join('');
  } else if (isCont) {
    legendHtml += `<span>Color (${esc(state.mapColor)}): ${num(cMin, 2)}
      <span style="display:inline-block;width:72px;height:9px;border-radius:4px;vertical-align:middle;margin:0 4px;background:linear-gradient(90deg,#3b0f70,#8c2981,#de4968,#fe9f6d,#fcfdbf);"></span>
      ${num(cMax, 2)}</span>`;
  } else {
    const pal = CAT_PALETTE[state.mapColor] || {};
    const cats = [...new Set(validRuns.map(getCat))].sort();
    const fmtCat = c => state.mapColor === 'include_qed' ? (c === 'true' ? '+QED' : 'SA+ROCS') : c;
    legendHtml += cats.map(c => `<span><span class="map-dot-sample" style="background:${pal[c] || '#64748b'}"></span>${esc(fmtCat(c))}</span>`).join('');
  }
  if (state.mapOptGrayDom || state.highlightGrayLow) {
    legendHtml += `<span><span class="map-dot-sample" style="background:#94a3b8;opacity:0.45;"></span>Dominated / gray</span>`;
  }
  if (state.mapOptHiDissim && validRuns.some(_hasDissim)) {
    legendHtml += `<span style="font-weight:650;"><span style="display:inline-block;width:10px;height:10px;border-radius:50%;border:2px solid #0d9488;vertical-align:middle;margin-right:3px;"></span>2D:murcko <span style="display:inline-block;width:10px;height:10px;border-radius:50%;border:2px solid #7c3aed;vertical-align:middle;margin:0 3px 0 6px;"></span>2D:rdkfp halo</span>`;
  }
  legendHtml += `<span style="margin-left:8px;font-weight:650;">★ = 3D Pareto non-dominated</span>`;
  $('map-legend').innerHTML = legendHtml;
  renderPinBar();
}

// ----------------------------------------------------------------------------- BEST MODELS SHORTLIST
function renderBestModelsShortlist() {
  const crit = RANK_CRITERIA[state.rankCriterion] || RANK_CRITERIA.butina_desired;
  const grid = $('best-models-grid');
  if (!grid) return;
  const eligible = DATA.runs
    .filter(r => passesGlobalFilters(r) && matchSearch(r) && r.verdict !== 'pilot' && r.verdict !== 'incomplete' && r.verdict !== 'collapsed')
    .map(r => ({ run: r, score: crit.get(r) }))
    .filter(x => x.score != null && Number.isFinite(x.score))
    .sort((a, b) => b.score - a.score)
    .slice(0, 8);

  if (!eligible.length) {
    grid.innerHTML = '<div class="constants-card">No eligible runs match current filters for this ranking metric.</div>';
    return;
  }
  grid.innerHTML = eligible.map(({ run: r, score }, idx) => {
    const s = STOP(r), div = STOPDIV(r), c3 = COMMON3D(r), lead = (r.best_desired && r.best_desired[0]) || r.lead || {}, leadSvg = MOL_SVG(lead);
    const rank = idx + 1;
    const medalCls = rank <= 5 ? `m${rank}` : 'm5';
    return `<div class="model-card${state.highlightBlackAnchor && r.isBaselineAnchor ? ' is-baseline-anchor' : ''}">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:5px;flex-wrap:wrap;">
        <span style="display:flex;gap:5px;align-items:center;">
          <span class="medal ${medalCls}">#${rank}</span>
          <span class="fam-pill fp-${r.family_key === 'qed' ? 'qed' : 'rocs'}">${r.family_key === 'qed' ? '+QED' : 'SA+ROCS'}</span>
          <span class="verdict-pill vp-${r.verdict}">${esc(r.verdict)}</span>
          ${_dissimBadgeHtml(r)}
          ${r.frontier ? '<span class="star" title="Pareto frontier">★</span>' : ''}
          ${c3.common_rocs_mean != null ? `<span class="c3d-pill">3D ${num(c3.common_rocs_mean, 3)}</span>` : ''}
        </span>
        <span style="display:flex;gap:4px;">
          <button type="button" class="btn sm" onclick="showRunModalById('${esc(r.run_id)}')">Inspect</button>
          <button type="button" class="btn sm" onclick="compareRun('${esc(r.run_id)}')">Compare</button>
        </span>
      </div>
      <h3 title="${esc(r.run_id)}">${esc(r.run_id)}</h3>
      <div class="m-cfg">${r.factors.n_samples && r.factors.n_samples !== '—' ? esc(r.factors.n_samples) + ' · ' : ''}${esc(r.factors.reward)} · ε=${esc(r.factors.epsilon)} · ${esc(r.factors.geometry)} · ${esc(r.factors.budget)} · ${esc(r.factors.color)}${_isTverskyRun(r) ? ' · ' + esc(_rocsWeightsTag(r)) : ''}${r.factors.dissim && r.factors.dissim !== 'off' ? ' · ' + esc(r.factors.dissim) : ''}</div>
      <div class="m-kpis">
        <div class="m-kpi"><span>${esc(crit.label.split(' ')[0])}</span><b>${esc(crit.fmt(score))}</b></div>
        <div class="m-kpi"><span>#Butina Des</span><b>${div.butina_desired != null ? Math.round(div.butina_desired).toLocaleString() : '—'}</b></div>
        <div class="m-kpi"><span>#Scaf@0.40</span><b>${div.scaffold_butina_desired != null ? Math.round(div.scaffold_butina_desired).toLocaleString() : '—'}</b></div>
        <div class="m-kpi"><span>ROCS / Des</span><b>${num(s.rocs_median, 2)} / ${num(s.desired_ratio, 2)}</b></div>
      </div>
      ${leadSvg ? `<div class="mol-lead">${leadSvg}<div style="font-size:10px;color:var(--text-muted);margin-top:4px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">Top desired · ROCS <b>${num(lead.rocs, 3)}</b>${lead.qed != null ? ` · QED ${num(lead.qed, 2)}` : ''}${lead.sa != null ? ` · SA ${num(lead.sa, 2)}` : ''}</div></div>` : ''}
    </div>`;
  }).join('');
}

function locateOnMap(runId) {
  state.searchQuery = runId;
  if ($('search')) $('search').value = runId;
  const tab = document.querySelector('.nav-tab[data-view="view-models"]');
  if (tab) tab.click();
}

function comparePair(idA, idB) {
  state.cmpA = idA; state.cmpB = idB;
  const tab = document.querySelector('.nav-tab[data-view="view-compare"]');
  if (tab) tab.click();
}

