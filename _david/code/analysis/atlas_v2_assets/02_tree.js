// ----------------------------------------------------------------------------- Tree Floors & Filters
function renderFloorControls() {
  $('floor-controls').innerHTML = state.layerOrder.map((layerId, idx) => {
    const meta = DATA.available_layers.find(l => l.id === layerId) || { id: layerId, label: layerId };
    const active = state.activeLayers.has(layerId);
    return `<div class="floor-chip ${active ? '' : 'inactive'}">
      <input type="checkbox" class="floor-toggle" data-id="${layerId}" ${active ? 'checked' : ''} title="Include floor in tree">
      <b>${idx + 1}</b> ${esc(meta.label)}
      <button class="up" data-idx="${idx}" title="Move up">↑</button>
      <button class="down" data-idx="${idx}" title="Move down">↓</button>
    </div>`;
  }).join('');

  $('floor-controls').querySelectorAll('input.floor-toggle').forEach(cb => {
    cb.onchange = () => {
      const id = cb.dataset.id;
      if (cb.checked) state.activeLayers.add(id);
      else state.activeLayers.delete(id);
      renderFloorControls(); renderTree();
    };
  });
  $('floor-controls').querySelectorAll('button.up').forEach(b => {
    b.onclick = e => {
      e.stopPropagation();
      const idx = Number(b.dataset.idx);
      if (idx > 0) {
        [state.layerOrder[idx-1], state.layerOrder[idx]] = [state.layerOrder[idx], state.layerOrder[idx-1]];
        renderFloorControls(); renderTree();
      }
    };
  });
  $('floor-controls').querySelectorAll('button.down').forEach(b => {
    b.onclick = e => {
      e.stopPropagation();
      const idx = Number(b.dataset.idx);
      if (idx < state.layerOrder.length - 1) {
        [state.layerOrder[idx+1], state.layerOrder[idx]] = [state.layerOrder[idx], state.layerOrder[idx+1]];
        renderFloorControls(); renderTree();
      }
    };
  });
}

function renderVerdictFilter() {
  $('verdict-filter').innerHTML = VERDICTS.map(v => `
    <label class="vf-${v} ${state.verdictsOn.has(v) ? '' : 'off'}" data-v="${v}">
      <span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${VCOLOR[v]}"></span>
      ${v}
    </label>`).join('');
  $('verdict-filter').querySelectorAll('label').forEach(lbl => {
    lbl.onclick = () => {
      const v = lbl.dataset.v;
      if (state.verdictsOn.has(v)) state.verdictsOn.delete(v);
      else state.verdictsOn.add(v);
      renderVerdictFilter();
      refreshActiveView();
    };
  });
}

function renderFamilyTabs() {
  $('family-tabs').innerHTML = DATA.families.map(f =>
    `<button class="btn ${f.key === state.family.key ? 'active' : ''}" data-k="${f.key}">${esc(f.label)}</button>`
  ).join('');
  $('family-tabs').querySelectorAll('button').forEach(btn => {
    btn.onclick = () => {
      state.family = DATA.families.find(f => f.key === btn.dataset.k);
      state.globalFamily = state.family.key;
      state.paramFilters.include_qed = '';
      if ($('gf-include_qed')) $('gf-include_qed').value = '';
      if (![...state.collapsedPaths].some(p => p.startsWith(state.family.key + '/'))) {
        collapseTreeToDepth(2);
      }
      syncSliceButtons();
      renderFamilyTabs(); renderConstants(); renderTree({ center: true });
    };
  });
}

function renderConstants() {
  const activeFilters = Object.entries(state.paramFilters).filter(([, v]) => v);
  const filterNote = activeFilters.length
    ? ` · <b>Active Filters:</b> ${activeFilters.map(([k, v]) => `${esc(k)}=${esc(v)}`).join(', ')}`
    : '';
  const nbhdNote = state.anchorNeighborhoodOnly ? ' · <b>Slice:</b> Baseline Anchor + 1-hop' : '';
  const extraSlice = [
    state.only3DScored ? '3D-scored only' : '',
    state.onlyPhase2 ? 'Phase 2 (2D dissim/β)' : '',
  ].filter(Boolean).join(', ');
  const extraNote = extraSlice ? ` · <b>Slice:</b> ${extraSlice}` : '';
  $('constants').innerHTML = `<b>Family baseline:</b> ${esc(state.family.constants)}${filterNote}${nbhdNote}${extraNote}`;
}

// ----------------------------------------------------------------------------- Tree Logic & Layout
function _treeStats(runs) {
  const judged = runs.filter(r => r.verdict !== 'pilot' && r.verdict !== 'incomplete');
  const clean = judged.filter(r => r.verdict === 'clean').length;
  const concentrated = judged.filter(r => r.verdict === 'concentrated').length;
  const collapsed = judged.filter(r => r.verdict === 'collapsed').length;
  const unlearned = judged.filter(r => r.verdict === 'unlearned').length;
  const crit = RANK_CRITERIA[state.rankCriterion] || RANK_CRITERIA.desired;
  const scores = judged.map(r => crit.get(r)).filter(v => v != null && !Number.isNaN(v));
  const desVals = judged.map(r => STOP(r).desired_ratio).filter(v => v != null);
  const scafVals = judged.map(r => STOPDIV(r).effective_scaffolds).filter(v => v != null);
  const butinaVals = judged.map(r => STOPDIV(r).butina_desired).filter(v => v != null);
  const medals = runs.map(r => r.rank).filter(Boolean).sort((a, b) => a - b);
  return {
    runsCount: runs.length,
    judged: judged.length,
    clean, concentrated, collapsed, unlearned,
    instability: judged.length ? (collapsed + 0.6 * concentrated + 0.35 * unlearned) / judged.length : null,
    collapseRate: judged.length ? collapsed / judged.length : null,
    frontierCount: runs.filter(r => r.frontier).length,
    medDesired: _median(desVals),
    medEffScaf: _median(scafVals),
    medButina: _median(butinaVals),
    bestCrit: scores.length ? Math.max(...scores) : -Infinity,
    medals,
    hasSearchMatch: runs.some(matchSearch),
  };
}

function buildHierarchy(runs, activeLayers, layerIndex, pathPrefix, trail) {
  const crit = RANK_CRITERIA[state.rankCriterion] || RANK_CRITERIA.desired;
  if (layerIndex >= activeLayers.length) {
    const sorted = runs.slice().sort((a, b) => {
      const sa = crit.get(a) ?? -Infinity, sb = crit.get(b) ?? -Infinity;
      return sb - sa;
    });
    return sorted.map(r => ({
      type: 'leaf', run: r, medal: r.rank,
      path: pathPrefix + '/' + r.run_id,
      trail,
      ..._treeStats([r]),
    }));
  }
  const layerId = activeLayers[layerIndex];
  const groups = new Map();
  runs.forEach(r => {
    const val = (r.factors && r.factors[layerId]) ?? '—';
    if (!groups.has(val)) groups.set(val, []);
    groups.get(val).push(r);
  });
  const nodes = Array.from(groups.entries()).map(([val, grpRuns]) => {
    const path = `${pathPrefix}/${layerId}=${val}`;
    const nodeTrail = [...trail, { factorId: layerId, value: val, stats: _treeStats(grpRuns) }];
    const isCollapsed = state.collapsedPaths.has(path);
    const children = isCollapsed ? [] : buildHierarchy(grpRuns, activeLayers, layerIndex + 1, path, nodeTrail);
    const stats = _treeStats(grpRuns);
    return {
      type: 'group', factorId: layerId, value: val, path, trail: nodeTrail,
      isCollapsed, children, ...stats,
    };
  });
  nodes.sort((a, b) => {
    if (state.treeSort === 'criterion') return (b.bestCrit ?? -Infinity) - (a.bestCrit ?? -Infinity);
    if (state.treeSort === 'instability') return (b.instability ?? -1) - (a.instability ?? -1);
    const na = parseFloat(a.value), nb = parseFloat(b.value);
    if (!Number.isNaN(na) && !Number.isNaN(nb)) return na - nb;
    return String(a.value).localeCompare(String(b.value));
  });
  return nodes;
}

const CARD_W = 246, NODE_W = 190, NODE_H = 82;
function layout(root, activeCols) {
  const cardH = state.treeCompact ? 46 : 136;
  const colGap = 54, rowGap = state.treeCompact ? 8 : 16;
  let rows = 0;
  const place = (node) => {
    if (node.type === 'leaf' || !node.children || !node.children.length) {
      node.row = rows++;
    } else {
      node.children.forEach(place);
      node.row = (node.children[0].row + node.children[node.children.length - 1].row) / 2;
    }
  };
  place(root);
  const cols = activeCols + 1;
  const isLR = state.layout === 'lr';
  const width = isLR ? cols * (CARD_W + colGap) + 60 : Math.max(1, rows) * (CARD_W + 20) + 60;
  const height = isLR ? Math.max(1, rows) * (cardH + rowGap) + 60 : cols * (NODE_H + 92) + 60;
  const placePx = (node, depth) => {
    const colX = 30 + depth * (isLR ? CARD_W + colGap : 0);
    const rowY = 20 + node.row * (isLR ? cardH + rowGap : CARD_W + 20);
    if (node.type === 'leaf') {
      node.w = CARD_W; node.h = cardH;
      node.x = isLR ? colX : rowY; node.y = isLR ? rowY : 30 + depth * (NODE_H + 92);
    } else {
      node.w = NODE_W; node.h = NODE_H;
      node.x = isLR ? colX + (CARD_W - NODE_W) / 2 : rowY + (CARD_W - NODE_W) / 2;
      node.y = isLR ? rowY + (cardH - NODE_H) / 2 : 30 + depth * (NODE_H + 92);
    }
    (node.children || []).forEach(c => placePx(c, depth + 1));
  };
  placePx(root, 0);
  return { width, height };
}

function shareColor(share) {
  if (share == null) return '#94a3b8';
  const stops = [[0,'#16a34a'],[.5,'#f59e0b'],[1,'#dc2626']];
  const t = Math.max(0, Math.min(1, share));
  const i = t < .5 ? 0 : 1, f = (t - i * .5) / .5;
  const a = stops[i][1], b = stops[i+1][1];
  const mix = (x, y) => Math.round(x + (y - x) * f);
  const hx = h => [parseInt(h.slice(1,3),16), parseInt(h.slice(3,5),16), parseInt(h.slice(5,7),16)];
  const [r1,g1,b1] = hx(a), [r2,g2,b2] = hx(b);
  return `rgb(${mix(r1,r2)},${mix(g1,g2)},${mix(b1,b2)})`;
}

function edgeMetricColor(child) {
  if (state.treeEdgeColor === 'collapsed') return shareColor(child.collapseRate);
  if (state.treeEdgeColor === 'butina') {
    const v = child.medButina;
    return v == null ? '#94a3b8' : _viridisColor(Math.min(1, v / 1500));
  }
  if (state.treeEdgeColor === 'desired') {
    const v = child.medDesired;
    return v == null ? '#94a3b8' : _viridisColor(Math.min(1, v / 0.85));
  }
  return shareColor(child.instability);
}

function updateBreadcrumb(trail, leafRun, neighborMap) {
  const bar = $('tree-breadcrumb');
  if (!bar) return;
  const parts = [`<b>${esc(state.family.label)}</b>`];
  (trail || []).forEach(step => {
    const des = step.stats.medDesired != null ? `des ${num(step.stats.medDesired, 2)}` : '';
    const but = step.stats.medButina != null ? `#B ${Math.round(step.stats.medButina)}` : '';
    parts.push(`<span>▸ <b>${esc(step.value)}</b> <small>(n=${step.stats.runsCount}${des ? ' · ' + des : ''}${but ? ' · ' + but : ''})</small></span>`);
  });
  if (leafRun) {
    parts.push(`<span>▸ <b>${esc(leafRun.run_id)}</b></span>`);
    if (leafRun.isBaselineAnchor) parts.push(`<span class="anchor-pill">ANCHOR</span>`);
    if (leafRun.beatenByOne) {
      parts.push(`<span class="gray-low-tag">↑ 1-step: ${esc(leafRun.beatenByOne.axis)}=${esc(leafRun.beatenByOne.toVal)} (+${num(leafRun.beatenByOne.delta, 3)})</span>`);
    }
    if (state.treePinAnchorId === leafRun.run_id && neighborMap) {
      parts.push(`<span class="neighbor-delta-tag">1-hop halo active: ${neighborMap.size} neighbor(s)</span>
        <button class="btn sm" id="btn-clear-1hop">Clear 1-hop</button>`);
    }
  }
  bar.innerHTML = parts.join(' ');
  if ($('btn-clear-1hop')) {
    $('btn-clear-1hop').onclick = () => { state.treePinAnchorId = null; renderTree(); };
  }
}

function renderTree({ center = false } = {}) {
  const runs = DATA.runs.filter(r => r.family_key === state.family.key && passesGlobalFilters(r, { ignoreFamily: true }));
  const nodes = $('nodes'), svg = $('edges');
  nodes.innerHTML = ''; svg.innerHTML = '';
  renderConstants();
  if (!runs.length) {
    nodes.innerHTML = '<div style="padding:40px;color:var(--text-muted)">No runs match current family, verdict, and parameter filters.</div>';
    return;
  }

  const activeLayers = state.layerOrder.filter(id => state.activeLayers.has(id));
  const neighborMap = new Map();
  if (state.treePinAnchorId) {
    const anchor = DATA.runs.find(r => r.run_id === state.treePinAnchorId);
    getOneHopNeighbors(anchor).forEach(nb => neighborMap.set(nb.run.run_id, nb));
  }

  const rootPath = state.family.key;
  const children = buildHierarchy(runs, activeLayers, 0, rootPath, []);
  const rootStats = _treeStats(runs);
  const root = {
    type: 'group', factorId: 'root', value: state.family.label, path: rootPath,
    trail: [], isCollapsed: false, children, ...rootStats,
  };
  const dims = layout(root, activeLayers.length);
  const canvas = $('canvas');
  canvas.style.width = dims.width + 'px'; canvas.style.height = dims.height + 'px';
  svg.setAttribute('width', dims.width); svg.setAttribute('height', dims.height);

  const frag = document.createDocumentFragment(), svgFrag = document.createDocumentFragment();
  (function walk(node) {
    (node.children || []).forEach(child => { drawEdge(svgFrag, node, child); walk(child); });
    drawNode(frag, node, neighborMap);
  })(root);
  svg.appendChild(svgFrag); nodes.appendChild(frag);
  applyTransform();

  const vp = $('viewport');
  if (vp) {
    const rx = (root.x + root.w / 2) * state.zoom + state.pan.x;
    const ry = (root.y + root.h / 2) * state.zoom + state.pan.y;
    const offscreen = (ry < vp.scrollTop + 20) || (ry > vp.scrollTop + vp.clientHeight - 20);
    if (center || offscreen) {
      if (state.layout === 'lr') {
        vp.scrollTop = Math.max(0, Math.round(ry - vp.clientHeight / 2));
        if (center) vp.scrollLeft = 0;
      } else {
        vp.scrollLeft = Math.max(0, Math.round(rx - vp.clientWidth / 2));
        if (center) vp.scrollTop = 0;
      }
    }
  }
}

function drawEdge(svgContainer, parent, child) {
  const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
  const isLR = state.layout === 'lr';
  let sx, sy, ex, ey;
  if (isLR) { sx = parent.x + parent.w; sy = parent.y + parent.h / 2; ex = child.x; ey = child.y + child.h / 2; }
  else { sx = parent.x + parent.w / 2; sy = parent.y + parent.h; ex = child.x + child.w / 2; ey = child.y; }
  const mx = (sx + ex) / 2;
  path.setAttribute('d', isLR
    ? `M ${sx} ${sy} C ${mx} ${sy}, ${mx} ${ey}, ${ex} ${ey}`
    : `M ${sx} ${sy} C ${sx} ${(sy+ey)/2}, ${ex} ${(sy+ey)/2}, ${ex} ${ey}`);
  path.setAttribute('fill', 'none'); path.setAttribute('stroke-linecap', 'round');
  path.setAttribute('vector-effect', 'non-scaling-stroke');
  path.setAttribute('stroke', edgeMetricColor(child));
  path.setAttribute('stroke-width', String(1.3 + 3.5 * Math.sqrt(child.runsCount || 1) / Math.sqrt(DATA.totals.runs || 1)));
  if (state.searchQuery && !child.hasSearchMatch) { path.setAttribute('opacity', '0.06'); path.setAttribute('stroke-dasharray', '3 3'); }
  svgContainer.appendChild(path);
}

function drawNode(container, node, neighborMap) {
  const el = document.createElement('div');
  el.style.left = node.x + 'px'; el.style.top = node.y + 'px';
  el.style.width = node.w + 'px';
  if (node.type === 'leaf') {
    const r = node.run, s = r.arms.stop || {};
    const nb = neighborMap ? neighborMap.get(r.run_id) : null;
    const isPin = state.treePinAnchorId === r.run_id;
    const isGrayLow = state.highlightGrayLow && !!r.beatenByOne && !isPin && !nb;
    const isAnchor = state.highlightBlackAnchor && r.isBaselineAnchor;
    el.className = `run-card v-${r.verdict}`
      + (state.treeCompact ? ' compact' : '')
      + (node.hasSearchMatch ? '' : ' dimmed')
      + (isGrayLow ? ' is-gray-low' : '')
      + (isAnchor ? ' is-baseline-anchor' : '')
      + (r.frontier ? ' is-frontier' : '')
      + (isPin ? ' is-anchor-selected' : '')
      + (nb ? ' is-neighbor-1hop' : '');
    const medal = node.medal ? `<span class="medal m${node.medal}">#${node.medal}</span>` : '';
    const star = r.frontier ? '<span class="star" title="Pareto frontier run">★</span>' : '';
    const anchorBadge = isAnchor ? '<span class="anchor-pill" title="K1 raw C20 ε=0.1 default">ANCHOR</span>' : '';
    const killed = r.state !== 'complete' ? `<span class="killed-tag">⚡</span>` : '';
    const uniq = s.unique_ratio, uniqCls = uniq == null ? '' : uniq < .35 ? 'u-collapsed' : uniq >= .7 ? 'u-clean' : '';
    const div = ((r.diversity || {}).arms || {}).stop || {};
    const eff = v => v == null ? '—' : Math.round(v).toLocaleString();
    if (state.treeCompact) {
      el.innerHTML = `
        <span style="width:8px;height:8px;border-radius:50%;background:${VCOLOR[r.verdict] || '#94a3b8'};flex-shrink:0;"></span>
        <span class="compact-name" title="${esc(r.run_id)}">${esc(r.label)}</span>
        ${anchorBadge}${medal}${star}
        <span class="compact-vals">D:${num(s.desired_ratio)} B:${eff(div.butina_desired)}</span>`;
    } else {
      const grayNote = isGrayLow
        ? `<span class="gray-low-tag" title="1 change (${esc(r.beatenByOne.axis)}→${esc(r.beatenByOne.toVal)}) improves criterion by +${num(r.beatenByOne.delta, 3)}">↑1-step</span>`
        : '';
      const nbNote = nb ? `<div class="neighbor-delta-tag">${esc(nb.axis)}: ${esc(nb.fromVal)}→${esc(nb.toVal)}</div>` : '';
      el.innerHTML = `
        <div class="run-card-top">
          <span class="run-tag">${esc(r.repo)}${r.legacy ? ' · old' : ''}</span>
          <span class="badges">${anchorBadge}${killed}${medal}${star}</span>
        </div>
        <div class="run-name" title="${esc(r.run_id)}">${esc(r.label)}</div>
        <div style="display:flex;align-items:center;gap:4px;">
          <span class="verdict-pill vp-${r.verdict}">${esc(r.verdict)}</span>
          ${grayNote}
          <button class="btn sm" style="margin-left:auto;padding:0 5px;font-size:9.5px;" data-1hop="${esc(r.run_id)}" title="Highlight 1-parameter neighbors">1-hop</button>
        </div>
        ${nbNote}
        <div class="run-metrics">
          <div class="rm"><span>desired</span><b>${num(s.desired_ratio)}</b></div>
          <div class="rm"><span>unique</span><b class="${uniqCls}">${num(uniq)}</b></div>
          <div class="rm"><span>#butina des</span><b>${eff(div.butina_desired)}</b></div>
          <div class="rm"><span>#scaf@0.40</span><b>${eff(div.scaffold_butina_desired)}</b></div>
        </div>`;
    }
    el.addEventListener('mouseenter', () => updateBreadcrumb(node.trail, r, neighborMap));
    el.addEventListener('click', e => {
      const hopBtn = e.target.closest('[data-1hop]');
      if (hopBtn) {
        e.stopPropagation();
        const rid = hopBtn.getAttribute('data-1hop');
        state.treePinAnchorId = state.treePinAnchorId === rid ? null : rid;
        renderTree();
        return;
      }
      if (nb && state.treePinAnchorId) {
        state.cmpA = state.treePinAnchorId; state.cmpB = r.run_id;
        const tab = document.querySelector('.nav-tab[data-view="view-compare"]');
        if (tab) tab.click();
        return;
      }
      showRunModal(r);
    });
  } else {
    el.className = 'tree-node'
      + (node.factorId === 'root' ? ' is-root' : '')
      + (node.isCollapsed ? ' is-collapsed' : '')
      + (state.searchQuery && !node.hasSearchMatch ? ' dimmed' : '');
    const layerMeta = DATA.available_layers.find(l => l.id === node.factorId);
    const j = node.judged || 0;
    const bar = j ? `<div class="node-bar">
      <span style="width:${(node.clean/j*100)||0}%;background:${VCOLOR.clean}" title="clean: ${node.clean}"></span>
      <span style="width:${(node.concentrated/j*100)||0}%;background:${VCOLOR.concentrated}" title="concentrated: ${node.concentrated}"></span>
      <span style="width:${(node.collapsed/j*100)||0}%;background:${VCOLOR.collapsed}" title="collapsed: ${node.collapsed}"></span>
      <span style="width:${(node.unlearned/j*100)||0}%;background:${VCOLOR.unlearned}" title="unlearned: ${node.unlearned}"></span>
    </div>` : '';
    const collapseBtn = node.factorId !== 'root'
      ? `<button class="node-collapse-btn" title="Collapse/expand branch">${node.isCollapsed ? '▸ +' + node.runsCount : '▾'}</button>` : '';
    const topMed = (node.medals && node.medals.length) ? `<span class="medal m${node.medals[0]}">#${node.medals[0]}</span>` : '';
    el.innerHTML = `
      ${collapseBtn}
      ${node.factorId !== 'root' ? `<div class="node-floor-label">${esc(layerMeta ? layerMeta.label : node.factorId)}</div>` : ''}
      <div class="node-title">${esc(node.value)} ${topMed} ${node.frontierCount ? `<span class="star">★${node.frontierCount}</span>` : ''}</div>
      <div class="node-kpis">
        <span>n=<b>${node.runsCount}</b></span>
        <span>Des <b>${num(node.medDesired, 2)}</b></span>
        <span>#B <b>${node.medButina != null ? Math.round(node.medButina).toLocaleString() : '—'}</b></span>
      </div>${bar}`;
    el.addEventListener('mouseenter', () => updateBreadcrumb(node.trail, null, neighborMap));
    if (node.factorId !== 'root') {
      el.querySelector('.node-collapse-btn').onclick = e => {
        e.stopPropagation();
        if (state.collapsedPaths.has(node.path)) state.collapsedPaths.delete(node.path);
        else state.collapsedPaths.add(node.path);
        renderTree();
      };
    }
  }
  container.appendChild(el);
}

function applyTransform() {
  $('canvas').style.transform = `translate(${state.pan.x}px, ${state.pan.y}px) scale(${state.zoom})`;
}

function matchSearch(r) {
  if (!state.searchQuery) return true;
  const q = state.searchQuery.toLowerCase();
  return r.run_id.toLowerCase().includes(q)
    || r.verdict.toLowerCase().includes(q)
    || Object.values(r.factors || {}).some(v => String(v).toLowerCase().includes(q));
}

