'use strict';
(() => {
/* ================================================================ basics */
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const sleep = ms => new Promise(r => setTimeout(r, ms));
const WHY = {'stray piece': 'Detached piece far from the object', 'area jump': 'Area changed by more than 60% in one frame',
  'shape jump': 'Shape changed a lot since the previous frame', 'weak': 'Low presence score from the model', 'lost': 'Mask vanished'};
// Segmentation models (SAM2.1-L, SAM 3). Each browser keeps the one chosen on the home page for the videos it opens
// for the first time; a video keeps its model, switched on its page.
let MODELS = {sam2: 'SAM2.1-L', sam3: 'SAM 3'}, defaultModel = 'sam2';
const chosenModel = () => { const m = localStorage.getItem('segModel'); return m in MODELS ? m : defaultModel; };
function fillModels(sel, value, title) {
  sel.innerHTML = Object.entries(MODELS).map(([id, n]) => `<option value="${esc(id)}">${esc(n)}</option>`).join('');
  sel.value = value;
  if (title) sel.title = title;
}
const CLS_LABEL = {TOOL: 'Tool', HAND: 'Hand', DEVICE: 'Device', COMPONENT: 'Component'};
const CLS_DASH = {HAND: [5, 4], COMPONENT: [2, 3]};     // box style per kind, so kinds read apart at a glance

async function api(method, url, body) {
  const opt = {method, headers: {}};
  if (body !== undefined) { opt.headers['Content-Type'] = 'application/json'; opt.body = JSON.stringify(body); }
  const r = await fetch(url, opt);
  let data = null;
  try { data = await r.json(); } catch (_) { /* empty body */ }
  if (!r.ok) {
    const e = new Error((data && data.detail) || `${r.status} ${r.statusText}`);
    e.status = r.status;
    throw e;
  }
  return data;
}

let tt = 0;
function toast(msg, ms = 3600, err = false, action = null) {
  const t = $('toast');
  t.textContent = msg; t.classList.toggle('err', err); t.classList.add('on');
  t.classList.toggle('act', !!action);
  if (action) {                       // [label, fn]: a button in the message (Undo)
    const b = document.createElement('button');
    b.className = 'tact'; b.textContent = action[0];
    b.addEventListener('click', () => { t.classList.remove('on', 'act'); action[1](); });
    t.appendChild(b);
  }
  clearTimeout(tt); tt = setTimeout(() => t.classList.remove('on', 'act'), ms);
}
function saved(state) {
  const s = $('saved');
  s.textContent = state === 'err' ? 'Not saved' : 'Saved';
  s.style.color = state === 'err' ? 'var(--bad)' : '';
}
function fail(e) {
  console.error(e);
  saved('err');
  toast(e.message || String(e), 7000, true);
  if (V) resync().catch(() => {});
}

/* ================================================================ state */
let V = null, VKEY = null, N = 0, IW = 1, IH = 1;   // VKEY: the video's path in the folder, as in #v=
const S = {
  f: 0, sel: null, tool: 'inc', ov: true, bx: true, out: false, op: .45, playing: false, speed: 1,
  objects: [], prompts: new Map(), tracks: {}, issues: [], acc: new Uint8Array(0), classes: {},
  undo: [], redo: [], job: null, cur: null, lastMs: null, inflight: 0, q: Promise.resolve(),
  view: {z: 1, x: 0, y: 0}, drag: null, pan: null,
};
let imgs = [], loadGen = 0;

const objById = id => S.objects.find(o => o.id === id);
const selObj = () => objById(S.sel);
const pkey = (o, f) => `${o}:${f}`;
const getPrompt = (o, f) => S.prompts.get(pkey(o, f)) || {points: [], labels: [], box: null};
const clonePrompt = p => ({points: p.points.map(q => q.slice()), labels: p.labels.slice(), box: p.box ? p.box.slice() : null});
const track = id => S.tracks[id] || (S.tracks[id] = new Array(N).fill(null));
const nameOf = o => o.name || `unnamed ${CLS_LABEL[o.cls].toLowerCase()}`;
const ikey = i => `${i.o}:${i.from}-${i.to}`;
const openIssues = () => S.issues.filter(i => !i.dismissed && objById(i.o));
const blocked = f => openIssues().some(i => f >= i.from && f <= i.to);
const dirtyObjs = () => S.objects.filter(o => o.dirty_from !== null && o.dirty_from !== undefined);

/* ================================================================ canvases */
const cv = $('cv'), cx = cv.getContext('2d'), tl = $('tl'), tx = tl.getContext('2d'), sp = $('spark'), spx = sp.getContext('2d');
let CW = 0, CH = 0, TW = 0, TH = 0;
function sizeCanvas(c) {
  const r = c.getBoundingClientRect(), d = devicePixelRatio || 1;
  c.width = Math.max(1, Math.round(r.width * d)); c.height = Math.max(1, Math.round(r.height * d));
  return [r.width, r.height];
}
const viewScale = () => CW / IW * S.view.z;
const X = x => (x - S.view.x) * viewScale();
const Y = y => (y - S.view.y) * viewScale();
function clampView() {
  const vw = IW / S.view.z, vh = IH / S.view.z;
  S.view.x = Math.min(Math.max(0, S.view.x), IW - vw);
  S.view.y = Math.min(Math.max(0, S.view.y), IH - vh);
}
function toImg(e) {
  const r = cv.getBoundingClientRect(), s = r.width / IW * S.view.z;
  return [S.view.x + (e.clientX - r.left) / s, S.view.y + (e.clientY - r.top) / s];
}

function drawFrame() {
  if (!V) return;
  const d = devicePixelRatio || 1, s = viewScale();
  cx.setTransform(d, 0, 0, d, 0, 0); cx.clearRect(0, 0, CW, CH);
  const im = imgs[S.f];
  if (im && im.complete && im.naturalWidth) {
    cx.imageSmoothingEnabled = S.view.z < 3;
    cx.drawImage(im, X(0), Y(0), IW * s, IH * s);
  } else { cx.fillStyle = '#1a1e22'; cx.fillRect(0, 0, CW, CH); }
  const open = openIssues();
  for (const o of S.objects) {
    if (o.hidden) continue;
    const e = track(o.id)[S.f];
    if (!e || !e[1]) continue;
    const sel = o.id === S.sel;
    if (S.ov) {
      cx.beginPath();
      for (const p of e[3]) {
        cx.moveTo(X(p[0]), Y(p[1]));
        for (let i = 2; i < p.length; i += 2) cx.lineTo(X(p[i]), Y(p[i + 1]));
        cx.closePath();
      }
      if (!S.out) { cx.globalAlpha = S.op; cx.fillStyle = o.color; cx.fill('evenodd'); cx.globalAlpha = 1; }
      cx.lineWidth = sel ? 2.2 : 1.3; cx.strokeStyle = o.color; cx.stroke();
    }
    if (S.bx && e[2]) {
      const [x, y, bw, bh] = e[2];
      cx.lineWidth = sel ? 2 : 1.2; cx.setLineDash(CLS_DASH[o.cls] || []); cx.strokeStyle = o.color;
      cx.strokeRect(X(x) + .5, Y(y) + .5, bw * s, bh * s); cx.setLineDash([]);
      const flagged = e[4].length && open.some(i => i.o === o.id && S.f >= i.from && S.f <= i.to);
      const lab = nameOf(o) + (flagged ? ' !' : '');
      cx.font = '600 12px Inter,sans-serif';
      const tw = cx.measureText(lab).width + 10, ly = Math.max(0, Y(y) - 18);
      cx.fillStyle = flagged ? '#ff7a1a' : o.color; cx.fillRect(X(x), ly, tw, 18);
      cx.fillStyle = '#0b0d0f'; cx.fillText(lab, X(x) + 5, ly + 13);
    }
  }
  // prompts: include points show +, exclude points are red and show −
  for (const o of S.objects) {
    if (o.hidden) continue;
    const p = S.prompts.get(pkey(o.id, S.f));
    if (!p) continue;
    const mine = o.id === S.sel;
    if (p.box) {
      cx.setLineDash([6, 4]); cx.strokeStyle = o.color; cx.lineWidth = 2;
      cx.strokeRect(X(p.box[0]), Y(p.box[1]), (p.box[2] - p.box[0]) * s, (p.box[3] - p.box[1]) * s); cx.setLineDash([]);
    }
    p.points.forEach((q, i) => drawPoint(q, p.labels[i], o.color, mine));
  }
  if (S.drag) {
    const g = S.drag;
    cx.setLineDash([6, 4]); cx.strokeStyle = '#fff'; cx.lineWidth = 1.5;
    cx.strokeRect(X(Math.min(g.x0, g.x1)), Y(Math.min(g.y0, g.y1)), Math.abs(g.x1 - g.x0) * s, Math.abs(g.y1 - g.y0) * s); cx.setLineDash([]);
  }
  hud();
}
function drawPoint(q, lab, col, mine) {
  const x = X(q[0]), y = Y(q[1]), r = mine ? 7 : 5.5;
  cx.beginPath(); cx.arc(x, y, r, 0, 7);
  cx.fillStyle = lab ? col : '#ff3b3b'; cx.fill();
  cx.lineWidth = 2; cx.strokeStyle = mine ? '#fff' : '#0b0d0f'; cx.stroke();
  cx.beginPath(); cx.moveTo(x - 3.2, y); cx.lineTo(x + 3.2, y);
  if (lab) { cx.moveTo(x, y - 3.2); cx.lineTo(x, y + 3.2); }
  cx.strokeStyle = lab ? '#0b0d0f' : '#fff'; cx.lineWidth = 1.8; cx.stroke();
}
// a running job's time so far: "7 s", "1:05"
const clock = s => { s = Math.floor(s || 0); return s < 60 ? `${s} s` : `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`; };
function hud() {
  const h = [];
  if (S.objects.some(o => S.prompts.has(pkey(o.id, S.f)))) h.push(['Prompt frame']);
  if (S.acc[S.f]) h.push(['Accepted']); else if (blocked(S.f)) h.push(['Open issue']);
  if (S.inflight) h.push([`${(V && MODELS[V.seg_model]) || 'Model'}…`, 'busy']); else if (S.lastMs !== null) h.push([`mask in ${Math.round(S.lastMs)} ms`]);
  if (S.job) h.push([`${S.job.phase || 'Working'} ${S.job.done}/${S.job.total || '?'} · ${clock(S.job.elapsed)}`, 'busy']);
  $('hud').innerHTML = h.map(([t, c]) => `<span class="${c || ''}">${esc(t)}</span>`).join('');
  $('zoom').textContent = S.view.z > 1.01 ? `${S.view.z.toFixed(1)}×` : '';
}

/* ---------------------------------------------------------------- timeline */
const LBL = 118;
function tlLayout() {
  const rows = Math.max(1, S.objects.length), rh = Math.min(24, (TH - 34) / (rows + 0.6));
  return {rh, top: 6, rev: 6 + rows * rh + 4, x: f => LBL + (TW - LBL - 8) * f / Math.max(1, N)};
}
function drawTL() {
  if (!V) return;
  const d = devicePixelRatio || 1;
  tx.setTransform(d, 0, 0, d, 0, 0); tx.clearRect(0, 0, TW, TH);
  const L = tlLayout(), fw = (TW - LBL - 8) / Math.max(1, N), open = openIssues();
  tx.font = '12px Inter,sans-serif'; tx.textBaseline = 'middle';
  S.objects.forEach((o, r) => {
    const y = L.top + r * L.rh, h = L.rh - 6;
    tx.fillStyle = o.id === S.sel ? '#e9ecef' : '#9aa4ae';
    tx.fillText(nameOf(o).slice(0, 14) + (o.dirty_from != null ? ' •' : ''), 8, y + h / 2);
    tx.fillStyle = '#1f252a'; tx.fillRect(LBL, y, TW - LBL - 8, h);
    const t = track(o.id);
    for (let f = 0; f < N; f++) {
      const e = t[f];
      if (!e || !e[1]) continue;
      tx.globalAlpha = Math.max(.25, Math.min(1, e[0] / 8)); tx.fillStyle = o.color;
      tx.fillRect(L.x(f), y + 3, Math.ceil(fw), h - 3);
    }
    tx.globalAlpha = 1;
    for (const i of open) if (i.o === o.id) {
      tx.fillStyle = S.cur && ikey(S.cur) === ikey(i) ? '#ffd2ad' : '#ff7a1a';
      tx.fillRect(L.x(i.from), y, Math.max(3, L.x(i.to + 1) - L.x(i.from)), 3);
    }
    for (const k of S.prompts.keys()) {
      const [po, pf] = k.split(':').map(Number);
      if (po !== o.id) continue;
      const px = L.x(pf) + fw / 2;
      tx.fillStyle = '#fff'; tx.beginPath(); tx.moveTo(px, y + h - 1); tx.lineTo(px + 4, y + h + 4); tx.lineTo(px - 4, y + h + 4); tx.fill();
    }
  });
  const y = L.rev;
  tx.fillStyle = '#9aa4ae'; tx.fillText('Review', 8, y + 6);
  tx.fillStyle = '#1f252a'; tx.fillRect(LBL, y, TW - LBL - 8, 12);
  for (let f = 0; f < N; f++) {
    if (S.acc[f]) { tx.fillStyle = '#5ee08f'; tx.fillRect(L.x(f), y, Math.ceil(fw), 12); }
    else if (blocked(f)) { tx.fillStyle = '#4a2a14'; tx.fillRect(L.x(f), y, Math.ceil(fw), 12); }
  }
  tx.fillStyle = '#6b7680'; tx.font = '11px "JetBrains Mono",monospace';
  const step = TW < 520 || N > 400 ? 100 : 50;
  for (let f = 0; f <= N; f += step) { const v = Math.min(f, N - 1); tx.fillText(String(v), L.x(v) - 6, TH - 7); }
  if (S.job && S.job.kind === 'propagate' && S.job.cursor !== null && S.job.cursor !== undefined) {
    tx.fillStyle = 'rgba(124,196,255,.9)'; tx.fillRect(L.x(S.job.cursor), 0, 2, L.rev + 12);
  }
  const px = L.x(S.f) + fw / 2;
  tx.fillStyle = '#ff7a1a'; tx.fillRect(px - 1, 0, 2, TH - 16);
  tx.beginPath(); tx.moveTo(px - 5, 0); tx.lineTo(px + 5, 0); tx.lineTo(px, 6); tx.fill();
}

/* ---------------------------------------------------------------- panels */
function renderObjs() {
  const open = openIssues();
  $('ocount').textContent = S.objects.length;
  $('olist').innerHTML = S.objects.map(o => {
    const n = open.filter(i => i.o === o.id).length;
    const empty = !track(o.id).some(e => e && e[1] > 0) && o.dirty_from == null;
    return `<div class="obj${o.id === S.sel ? ' sel' : ''}" data-o="${o.id}" role="button" tabindex="0" aria-pressed="${o.id === S.sel}">` +
      `<span class="sw" style="background:${o.color}"></span>` +
      `<span class="nm">${o.name ? esc(o.name) : `<i>${esc(nameOf(o))}</i>`}${n ? `<span class="badge" title="Open issues">${n}</span>` : ''}</span>` +
      `<span class="cl">${CLS_LABEL[o.cls]} · id ${o.id}${o.dirty_from != null ? ' · <span class="dirty" title="Points changed since the last propagation. Press Enter.">not propagated</span>'
        : empty ? ' · <span class="dirty" title="No mask yet. Select it and click on it in the frame. You can also finish without a mask: it is kept as a label of the video (in the DB) with no annotations. Delete it only if it is not in the video at all.">no mask</span>' : ''}</span>` +
      `<button class="eye" data-eye="${o.id}" aria-pressed="${!o.hidden}">${o.hidden ? 'Hidden' : 'Shown'}</button></div>`;
  }).join('') || '<p class="fld muted small">No objects yet. Add one below, then click on it in the frame.</p>';
}
function renderIssues() {
  const open = openIssues();
  $('icount').textContent = `${open.length} open`;
  const all = S.issues.filter(i => objById(i.o));
  $('ilist').innerHTML = all.map(i => {
    const o = objById(i.o), k = ikey(i), cur = S.cur && ikey(S.cur) === k;
    return `<div class="iss${i.dismissed ? ' dis' : ''}${cur ? ' cur' : ''}" data-k="${k}"><div class="r1"><span class="sw" style="background:${o.color}"></span>` +
      `<b>${esc(nameOf(o))}</b><span class="mono">${i.from === i.to ? `frame ${i.from}` : `${i.from}–${i.to}`}</span></div>` +
      `<div class="chips">${i.why.map(w => `<span class="chip" title="${esc(WHY[w] || w)}">${esc(w)}</span>`).join('')}</div>` +
      `<div class="act"><button data-go="${k}">Go</button>${i.dismissed ? '' : `<button class="pri" data-fix="${k}" title="Go to the issue and correct it with points (X)">Fix <kbd>X</kbd></button>`}` +
      `<button data-dis="${k}">${i.dismissed ? 'Restore' : 'Dismiss'}</button></div></div>`;
  }).join('') || `<p class="fld muted small">${S.objects.length ? 'No issues found. Frames can be accepted.' : 'Issues appear here after propagation.'}</p>`;
}
function renderSel() {
  const o = selObj();
  $('cname').disabled = !o; $('bDel').disabled = !o;
  if (!o) {
    $('cname').value = ''; $('sS').textContent = '–'; $('sA').textContent = '–'; $('sP').textContent = '–';
    spx.clearRect(0, 0, sp.width, sp.height);
    return;
  }
  if (document.activeElement !== $('cname')) $('cname').value = o.name || '';
  $('cname').placeholder = o.cls === 'HAND' ? 'left hand or right hand'
    : o.cls === 'COMPONENT' ? 'Type the component name (e.g. screw, cable)' : `Type a ${CLS_LABEL[o.cls].toLowerCase()} class`;
  const e = track(o.id)[S.f];
  $('sS').textContent = e && e[1] ? e[0].toFixed(1) : '–';
  $('sA').textContent = e ? e[1].toLocaleString('en') : '–';
  $('sP').textContent = getPrompt(o.id, S.f).points.length;
  drawSpark();
}
function drawSpark() {
  const o = selObj();
  const r = sp.getBoundingClientRect(), d = devicePixelRatio || 1;
  sp.width = Math.max(1, r.width * d); sp.height = Math.max(1, r.height * d);
  spx.setTransform(d, 0, 0, d, 0, 0);
  const w = r.width, h = r.height;
  spx.clearRect(0, 0, w, h); spx.fillStyle = '#0f1215'; spx.fillRect(0, 0, w, h);
  if (!o || N < 2) return;
  const t = track(o.id), mx = Math.max(10, ...t.map(e => (e ? e[0] : 0)));
  spx.beginPath();
  let pen = false;
  t.forEach((e, f) => {
    if (!e) { pen = false; return; }
    const x = f / (N - 1) * w, y = h - 3 - (Math.max(0, e[0]) / mx) * (h - 8);
    pen ? spx.lineTo(x, y) : spx.moveTo(x, y); pen = true;
  });
  spx.strokeStyle = o.color; spx.lineWidth = 1.6; spx.stroke();
  const y2 = h - 3 - (2 / mx) * (h - 8);
  spx.setLineDash([3, 3]); spx.strokeStyle = '#ff7a1a'; spx.lineWidth = 1;
  spx.beginPath(); spx.moveTo(0, y2); spx.lineTo(w, y2); spx.stroke(); spx.setLineDash([]);
  spx.fillStyle = '#ff7a1a'; spx.fillRect(S.f / (N - 1) * w - 1, 0, 2, h);
}
function renderTrans() {
  const fps = V ? V.fps || 30 : 30, sec = S.f / fps, mm = Math.floor(sec / 60), ss = (sec % 60).toFixed(1).padStart(4, '0');
  $('ctr').innerHTML = `<b>${S.f}</b> / ${N - 1} · ${String(mm).padStart(2, '0')}:${ss}`;
  $('bPlay').textContent = S.playing ? 'Pause' : 'Play';
  const a = S.acc.reduce((x, y) => x + y, 0);
  $('pb').style.width = (a / Math.max(1, N) * 100) + '%';
  $('ptx').textContent = `${a}/${N} accepted`;
  $('bProp').classList.toggle('pri', dirtyObjs().length > 0 && !S.job);
  $('bProp').disabled = !!S.job;
}
function renderAll() {
  drawFrame(); drawTL(); renderObjs(); renderIssues(); renderSel(); renderTrans();
  $('bUndo').disabled = !S.undo.length; $('bRedo').disabled = !S.redo.length;
}
function light() { drawFrame(); drawTL(); renderSel(); renderTrans(); }

/* ---------------------------------------------------------------- clip action + metadata */
const NEW_ACTION = '__new_action__';
function renderClip(st) {
  const cur = V.action || '';
  const opts = [...st.actions];
  if (cur && !opts.includes(cur)) opts.unshift(cur);
  $('act').innerHTML = `<option value="">— choose the action —</option>` +
    opts.map(a => `<option${a === cur ? ' selected' : ''}>${esc(a)}</option>`).join('') +
    `<option value="${NEW_ACTION}">+ New action…</option>`;
  $('act').classList.toggle('need', !cur);
  const m = st.meta, sg = V.segment;
  if (sg) {                // a workflow segment: its row in the sheet, and where the masked objects differ from it
    const s = sg.row;
    $('meta').innerHTML = `Sheet: #${s.index} <b>${esc(s.action)}</b> · tool <b>${esc(s.tool || 'none')}</b> · component ` +
      `<b>${esc(s.component || 'none')}</b>${s.hands ? ` · <b>${s.hands}</b> hand${s.hands > 1 ? 's' : ''}` : ''} · ` +
      `${(+s.start_s).toFixed(2)}–${(+s.end_s).toFixed(2)} s of ${esc(s.workflow_rel || s.video_name)}` +
      `${s.notes ? `<br>Note: ${esc(s.notes)}` : ''}<br>Add the device by hand (+ Device).` +
      sg.notes.map(n => `<br><span class="warn">${esc(n)}</span>`).join('');
    return;
  }
  $('meta').innerHTML = m
    ? `DB #${m.id}: ${[m.tool && `tool <b>${esc(m.tool)}</b>`, m.device && `device <b>${esc(m.device)}</b>`,
        m.component && `component <b>${esc(m.component)}</b>`, m.hands && `<b>${m.hands}</b> hand${m.hands > 1 ? 's' : ''}`]
        .filter(Boolean).join(' · ') || 'no objects listed'}${m.annotation_path ? ' · <b>already annotated</b> (old scheme)' : ''}`
    : 'Not in the metadata DB';
}
$('act').addEventListener('change', () => {
  const was = V.action || '';
  let now = $('act').value;
  if (now === NEW_ACTION) {
    now = (prompt('Name of the new action (for example "Screw in"):') || '').trim();
    if (!now) { $('act').value = was; return $('cv').focus(); }
    if (!$('act').querySelector(`option[value="${CSS.escape(now)}"]`)) $('act').add(new Option(now, now), 1);
    $('act').value = now;
  }
  const set = a => async () => {
    V.action = (await api('PATCH', `/api/v/${V.id}`, {action: a})).action;
    $('act').value = V.action || ''; $('act').classList.toggle('need', !V.action);
  };
  act({msg: 'clip action', doFn: set(now), undoFn: set(was)});
  $('cv').focus();
});

/* ================================================================ actions with undo */
async function act(a) {
  try {
    await a.doFn();
    S.undo.push(a); S.redo = [];
    saved('ok');
  } catch (e) { fail(e); }
  renderAll();
}
async function undo() {
  if (S.job) return toast('Wait for the running job to finish.');
  const a = S.undo.pop();
  if (!a) return toast('Nothing to undo.');
  try { await a.undoFn(); S.redo.push(a); saved('ok'); toast(`Undid ${a.msg}.`); }
  catch (e) { fail(e); }
  renderAll();
}
async function redo() {
  if (S.job) return toast('Wait for the running job to finish.');
  const a = S.redo.pop();
  if (!a) return toast('Nothing to redo.');
  try { await a.doFn(); S.undo.push(a); saved('ok'); toast(`Redid ${a.msg}.`); }
  catch (e) { fail(e); }
  renderAll();
}

/* ---------------------------------------------------------------- prompts (points / box) */
function sendPrompt(oid, f, p) {
  const k = pkey(oid, f);
  if (!p.points.length && !p.box) S.prompts.delete(k); else S.prompts.set(k, clonePrompt(p));
  S.inflight++; drawFrame();
  const run = () => api('PUT', `/api/v/${V.id}/prompts`, {obj: oid, frame: f, points: p.points, labels: p.labels, box: p.box})
    .then(r => {
      for (const [fr, ent] of Object.entries(r.entries)) if (+fr < N) track(oid)[+fr] = ent;
      S.issues = r.issues;
      const o = objById(oid);
      if (o) o.dirty_from = r.dirty_from;
      S.lastMs = r.ms;
    })
    .finally(() => { S.inflight--; renderAll(); });
  const pr = S.q.then(run, run);   // requests go out one at a time, in click order
  S.q = pr.catch(() => {});
  return pr;
}
function changePrompt(oid, f, next, msg) {
  const prev = clonePrompt(getPrompt(oid, f)), nx = clonePrompt(next);
  return act({msg, doFn: () => sendPrompt(oid, f, nx), undoFn: () => sendPrompt(oid, f, prev)});
}
function editPoints(fn, msg) {
  const o = selObj();
  if (!o || S.job) return;
  const cur = getPrompt(o.id, S.f);
  if (!cur.points.length && !cur.box) return toast('No points of this object on this frame.');
  const nx = clonePrompt(cur);
  fn(nx);
  changePrompt(o.id, S.f, nx, msg);
}

/* ---------------------------------------------------------------- objects */
async function patchObj(id, body) {
  const o = await api('PATCH', `/api/v/${V.id}/objects/${id}`, body);
  if (body.deleted === true) {
    S.objects = S.objects.filter(x => x.id !== id);
    if (S.sel === id) S.sel = S.objects.length ? S.objects[0].id : null;
  } else if (body.deleted === false) {
    S.objects.push(o); S.objects.sort((a, b) => a.id - b.id);
    await refreshTracks([id], true);
  } else Object.assign(objById(id), o);
}
let lastNew = {name: null, t: 0};
async function newObject(cls, name = '') {
  if (!V || S.job) return;
  if (name) {
    // Usually one left and one right hand per video: the key selects it; pressing it again adds another.
    const have = S.objects.filter(o => o.name === name);
    const again = lastNew.name === name && performance.now() - lastNew.t < 2500;
    lastNew = {name, t: performance.now()};
    if (have.length && !again) {
      S.sel = have[have.length - 1].id; renderAll();
      return toast(`Selected the ${name} (id ${S.sel}). Press the same key again to add another ${name}.`, 4000);
    }
  }
  let o;
  try { o = await api('POST', `/api/v/${V.id}/objects`, {cls, name}); }
  catch (e) { return fail(e); }
  lastNew = {name: null, t: 0};
  S.objects.push(o); S.sel = o.id; track(o.id);
  S.undo.push({msg: 'new object', undoFn: () => patchObj(o.id, {deleted: true}), doFn: () => patchObj(o.id, {deleted: false})});
  S.redo = []; saved('ok'); renderAll();
  if (name) toast(`New ${name} (id ${o.id}). Click on the ${name}; right-click on what is not part of it.`, 5000);
  else { $('cname').focus(); toast(`New ${CLS_LABEL[cls].toLowerCase()} (id ${o.id}). Pick its class, then click on it in the frame.`, 5000); }
}
function deleteObject() {
  const o = selObj();
  if (!o || S.job) return;
  if (!confirm(`Delete ${nameOf(o)} (id ${o.id}) and its masks? You can undo this.`)) return;
  const id = o.id;
  act({msg: 'delete object', doFn: () => patchObj(id, {deleted: true}), undoFn: () => patchObj(id, {deleted: false})});
}
function setName(c) {
  const o = selObj();
  $('plist').classList.remove('on');
  if (!o) return;
  c = (c || '').trim();
  const was = o.name || '';
  if (!c || c === was) { $('cname').value = was; return; }
  const id = o.id;
  const pool = S.classes[o.cls];
  if (pool && !pool.includes(c)) pool.push(c);          // offered for the next object of this kind
  act({msg: 'rename', doFn: () => patchObj(id, {name: c}), undoFn: () => patchObj(id, {name: was})});
  toast(`${CLS_LABEL[o.cls]} ${id} is now "${c}" on every frame.`);
}
function cycleObj(dir) {
  if (!S.objects.length) return;
  const i = S.objects.findIndex(o => o.id === S.sel);
  S.sel = S.objects[(i + dir + S.objects.length) % S.objects.length].id;
  renderAll();
}

/* ---------------------------------------------------------------- propagation and jobs */
async function follow(j, liveObjs, onTick) {
  S.job = j; renderAll();
  let k = 0;
  for (;;) {
    await sleep(250);
    try { j = await api('GET', `/api/jobs/${j.id}`); }
    catch (e) { S.job = null; fail(e); return null; }
    S.job = j;
    if (onTick) onTick(j);
    if (liveObjs && j.kind === 'propagate' && ++k % 4 === 0) {
      try { await refreshTracks(liveObjs, true); } catch (_) { /* next tick */ }
    }
    drawTL(); hud(); renderTrans();
    if (j.state === 'done') { S.job = null; renderAll(); return j.result || {}; }
    if (j.state === 'error') { S.job = null; renderAll(); toast(j.error, 9000, true); return null; }
  }
}
async function refreshTracks(objs, quiet) {
  const r = await api('GET', `/api/v/${V.id}/tracks${objs ? `?objs=${objs.join(',')}` : ''}`);
  for (const [k, t] of Object.entries(r.tracks)) S.tracks[k] = t;
  if (!objs) for (const o of r.objects) if (!r.tracks[o.id]) S.tracks[o.id] = new Array(N).fill(null);
  S.issues = r.issues;
  const hidden = new Map(S.objects.map(o => [o.id, o.hidden]));
  S.objects = r.objects.map(o => ({...o, hidden: hidden.has(o.id) ? hidden.get(o.id) : o.hidden}));
  S.acc = new Uint8Array(N); r.accepted.forEach(f => { S.acc[f] = 1; });
  quiet ? light() : renderAll();
}
async function propagate(direction) {
  if (!V || S.job) return;
  const dirty = dirtyObjs();
  if (!dirty.length) return toast('Nothing to propagate. Add or change points first.');
  if (S.inflight) await S.q;
  const names = dirty.map(nameOf).join(', ');
  let jobId = null;
  const run = async () => {
    const j = await api('POST', `/api/v/${V.id}/propagate`, {direction});
    const res = await follow(j, dirty.map(o => o.id));
    await refreshTracks();
    if (!res) throw new Error('Propagation did not finish.');
    jobId = j.id;
    return res;
  };
  let res;
  try { res = await run(); } catch (e) { return fail(e); }
  if (!res.frames) return toast(res.msg || 'Nothing was propagated.');
  S.undo.push({
    msg: 'propagation',
    undoFn: async () => { await api('POST', `/api/v/${V.id}/revert`, {job: jobId}); await refreshTracks(); },
    doFn: async () => { await run(); },
  });
  S.redo = []; saved('ok'); renderAll();
  const back = res.unaccepted.length ? ` ${res.unaccepted.length} accepted frames changed and are back in review.` : '';
  toast(`Propagated ${names}: ${res.frames} frames in ${res.seconds} s (${res.ms_per_frame} ms/frame).${back}`, 6500);
}

/* ---------------------------------------------------------------- review */
function seek(f) {
  S.f = Math.max(0, Math.min(N - 1, Math.round(f)));
  const c = openIssues().find(i => i.o === S.sel && S.f >= i.from && S.f <= i.to);
  if (c && (!S.cur || ikey(c) !== ikey(S.cur))) { S.cur = c; renderIssues(); }
  light();
}
function stop() { S.playing = false; renderTrans(); }
function goIssue(i) {
  S.cur = i; S.sel = i.o; stop(); seek(i.from); renderAll();
  const el = document.querySelector(`.iss[data-k="${ikey(i)}"]`);
  if (el) el.scrollIntoView({block: 'nearest'});
}
function fixIssue(i) {
  goIssue(i);
  setTool('inc');
  toast('Left-click on parts that belong to the object, right-click on what does not. Then press Enter to propagate.', 6000);
}
function stepIssue(dir) {
  const op = openIssues();
  if (!op.length) return toast('No open issues.');
  let c = dir > 0 ? op.find(i => i.from > S.f) : [...op].reverse().find(i => i.from < S.f);
  if (!c) c = dir > 0 ? op[0] : op[op.length - 1];
  goIssue(c);
}
// "Accept all clean": frames inside an open issue are skipped.
function accept(to) {
  if (S.job) return;
  if (dirtyObjs().length) return toast('Some points are not propagated yet. Press Enter first, then accept.', 5000);
  const fs = [];
  let b = 0;
  for (let f = 0; f <= to; f++) {
    if (S.acc[f]) continue;
    if (blocked(f)) { b++; continue; }
    fs.push(f);
  }
  if (!fs.length) return toast(b ? `Nothing accepted: ${b} frames up to here have open issues.` : 'Already accepted.');
  const set = v => async () => {
    await api('PUT', `/api/v/${V.id}/reviews`, {frames: fs, accepted: v});
    fs.forEach(f => { S.acc[f] = v ? 1 : 0; });
  };
  act({msg: 'accept', doFn: set(true), undoFn: set(false)});
  toast(`Accepted ${fs.length} frames${b ? `, skipped ${b} with open issues` : ''}.`);
}
// Accept every frame from the start up to `to`, regardless of the flags ("Accept to here" and "Accept all").
// Open issues that lie wholly in that range are dismissed; one that runs past `to` stays open for its later
// frames. One undo step restores both.
function acceptUpTo(to) {
  if (S.job) return;
  if (dirtyObjs().length) return toast('Some points are not propagated yet. Press Enter first, then accept.', 5000);
  const fs = [];
  for (let f = 0; f <= to; f++) if (!S.acc[f]) fs.push(f);
  const iss = openIssues().filter(i => i.to <= to).map(i => ({obj: i.o, frm: i.from, to: i.to}));
  if (!fs.length && !iss.length) return toast('Already accepted.');
  const set = v => async () => {
    for (const i of iss) S.issues = (await api('PUT', `/api/v/${V.id}/dismissals`, {...i, on: v})).issues;
    if (fs.length) await api('PUT', `/api/v/${V.id}/reviews`, {frames: fs, accepted: v});
    fs.forEach(f => { S.acc[f] = v ? 1 : 0; });
  };
  act({msg: to >= N - 1 ? 'accept all' : 'accept to here', doFn: set(true), undoFn: set(false)});
  toast(`Accepted ${fs.length} frames${iss.length ? ` and dismissed ${iss.length} issue${iss.length > 1 ? 's' : ''}` : ''}. Ctrl+Z undoes it.`);
}
function dismiss(i) {
  const on = !i.dismissed;
  const set = v => async () => { S.issues = (await api('PUT', `/api/v/${V.id}/dismissals`, {obj: i.o, frm: i.from, to: i.to, on: v})).issues; };
  act({msg: on ? 'dismiss' : 'restore', doFn: set(on), undoFn: set(!on)});
}
async function finishVideo() {
  if (!V || S.job) return;
  let j, acceptRest = false;
  // Frames not accepted (never accepted, or changed by a later propagation): the annotator decides.
  const left = [];
  for (let f = 0; f < N; f++) if (!S.acc[f]) left.push(f);
  if (left.length && !dirtyObjs().length) {
    const inIssues = left.filter(blocked).length;
    if (!confirm(`${left.length} of ${N} frames are not accepted yet` +
                 (inIssues ? ` (${inIssues} of them inside open issues)` : '') +
                 '. Frames also lose their acceptance when a later propagation changes their masks.\n\n' +
                 'Accept them and finish the video?')) return;
    acceptRest = true;
  }
  // The checks run before this returns (an error here means nothing was saved). The files are then written in
  // the background while the next video opens; watchSave reports the result.
  try { j = await api('POST', `/api/v/${V.id}/finish`, {fmt: 'polygon', vis: $('cVis').checked, accept_rest: acceptRest}); }
  catch (e) { return toast(e.message, 8000, true); }
  const sr = V.segment && V.segment.row, nm = sr ? `${sr.video_name} #${sr.index} ${sr.action}` : VKEY;
  watchSave(j, nm);
  if (REVIEW) {
    toast(`Saving the corrections of ${nm} in the background.`, 3000);
    return nextAnnotated(VKEY, true);
  }
  let n;
  try { n = await api('GET', `/api/next?after=${encodeURIComponent(VKEY)}`); } catch (e) { n = {}; }
  toast(`Saving ${nm} in the background.` + (n.key ? '' : sr ? ' Every segment in the folder is finished.'
    : ' Every video in the folder is finished.'), 3000);
  location.hash = n.key ? '#v=' + encodeURIComponent(n.key) : '';
}
async function watchUpload(j, name) {
  for (;;) {
    await sleep(1500);
    try { j = await api('GET', `/api/jobs/${j.id}`); }
    catch (e) { if (e.status === 404) return; continue; }
    if (j.state === 'done') return toast(`${name} is on Google Drive: ${(j.result || {}).dest || ''}`, 5000);
    if (j.state === 'error') {
      return toast(`Uploading ${name} to Google Drive failed: ${j.error}. It is kept on the server: Annotated → Google Drive → Retry upload.`, 20000, true);
    }
  }
}
async function watchSave(j, name) {
  for (;;) {
    await sleep(700);
    try { j = await api('GET', `/api/jobs/${j.id}`); }
    catch (e) { if (e.status === 404) return; continue; }      // unknown job: stop asking
    if (j.state === 'done') {
      const r = j.result || {};
      toast(`Saved ${name}: ${r.annotations} annotations, ${r.images} images${r.vis ? ' + vis' : ''}.` +
            (r.upload ? ' Uploading it to Google Drive…' : ''), 4000);
      if (r.upload) watchUpload(r.upload, name);
      return;
    }
    if (j.state === 'error') {
      return toast(`Saving ${name} failed: ${j.error}. Your work on it is kept: open it again (video list, or Annotated if ` +
                   'you were correcting it) and press Finish video.', 20000, true);
    }
  }
}
async function exportFrame() {
  if (!V) return;
  try {
    const d = await api('GET', `/api/v/${V.id}/coco?frame=${S.f}&short=true`);
    const out = {image: d.images[0] || null, annotations: d.annotations};
    $('expPre').textContent = JSON.stringify(out, null, 1).replace(/\[\s*([^\[\]{}]*?)\s*\]/g, (m, inner) => '[' + inner.replace(/\s+/g, ' ') + ']');
    $('mExp').classList.add('on'); $('bCopy').focus();
  } catch (e) { fail(e); }
}

/* ---------------------------------------------------------------- class picker */
let hi = 0;
function pickList() {
  const o = selObj();
  if (!o) return [];
  const pool = S.classes[o.cls] || [], q = $('cname').value.trim().toLowerCase();
  const items = pool.filter(c => c.toLowerCase().includes(q)).slice(0, 14).map(c => ({c, n: ''}));
  if (q && !pool.some(c => c.toLowerCase() === q)) items.push({c: $('cname').value.trim(), n: o.cls === 'COMPONENT' ? 'new component' : 'new custom class'});
  hi = Math.max(0, Math.min(hi, items.length - 1));
  $('plist').innerHTML = items.map((it, i) => `<div role="option" data-c="${esc(it.c)}" class="${i === hi ? 'hi' : ''}">${esc(it.c)}<small>${esc(it.n)}</small></div>`).join('');
  $('plist').classList.toggle('on', items.length > 0);
  return items;
}
$('cname').addEventListener('focus', () => { hi = 0; pickList(); });
$('cname').addEventListener('input', () => { hi = 0; pickList(); });
$('cname').addEventListener('keydown', e => {
  const it = pickList();
  if (e.key === 'ArrowDown') { hi = Math.min(it.length - 1, hi + 1); pickList(); e.preventDefault(); }
  else if (e.key === 'ArrowUp') { hi = Math.max(0, hi - 1); pickList(); e.preventDefault(); }
  else if (e.key === 'Enter') { if (it[hi]) setName(it[hi].c); $('cname').blur(); }
  else if (e.key === 'Escape') { $('plist').classList.remove('on'); $('cname').blur(); }
  e.stopPropagation();
});
$('cname').addEventListener('blur', () => setTimeout(() => { $('plist').classList.remove('on'); const o = selObj(); if (o && document.activeElement !== $('cname')) $('cname').value = o.name || ''; }, 150));
$('plist').addEventListener('mousedown', e => {
  const d = e.target.closest('[data-c]');
  if (d) { e.preventDefault(); setName(d.dataset.c); $('cname').blur(); }
});

/* ================================================================ events */
function setTool(t) {
  S.tool = t;
  document.querySelectorAll('[data-tool]').forEach(x => x.setAttribute('aria-pressed', String(x.dataset.tool === t)));
}
document.querySelectorAll('[data-tool]').forEach(b => b.addEventListener('click', () => setTool(b.dataset.tool)));
document.querySelectorAll('[data-new]').forEach(b => b.addEventListener('click', () => newObject(b.dataset.new, b.dataset.name || '')));
const tog = (id, key) => $(id).addEventListener('click', () => { S[key] = !S[key]; $(id).setAttribute('aria-pressed', String(S[key])); drawFrame(); });
tog('bOv', 'ov'); tog('bBx', 'bx'); tog('bOut', 'out');
$('op').addEventListener('input', () => { S.op = $('op').value / 100; drawFrame(); });
$('olist').addEventListener('click', e => {
  const eye = e.target.closest('[data-eye]');
  if (eye) {
    const o = objById(+eye.dataset.eye);
    o.hidden = !o.hidden; renderAll();
    api('PATCH', `/api/v/${V.id}/objects/${o.id}`, {hidden: !!o.hidden}).catch(fail);
    return;
  }
  const r = e.target.closest('[data-o]');
  if (r) { S.sel = +r.dataset.o; renderAll(); }
});
$('olist').addEventListener('keydown', e => {
  if (e.key !== 'Enter' && e.key !== ' ') return;
  const r = e.target.closest('[data-o]');
  if (r) { S.sel = +r.dataset.o; renderAll(); e.preventDefault(); e.stopPropagation(); }
});
$('ilist').addEventListener('click', e => {
  const b = e.target.closest('button'), find = k => S.issues.find(i => ikey(i) === k);
  if (b && b.dataset.fix) { const i = find(b.dataset.fix); if (i) fixIssue(i); return; }
  if (b && b.dataset.dis) { const i = find(b.dataset.dis); if (i) dismiss(i); return; }
  const r = e.target.closest('[data-k]');
  if (r) { const i = find(r.dataset.k); if (i) goIssue(i); }
});
$('bPlay').addEventListener('click', () => { if (S.f >= N - 1) S.f = 0; S.playing = !S.playing; renderTrans(); });
$('bPrev').addEventListener('click', () => { stop(); seek(S.f - 1); });
$('bNext').addEventListener('click', () => { stop(); seek(S.f + 1); });
$('bNextI').addEventListener('click', () => stepIssue(1));
$('bPrevI').addEventListener('click', () => stepIssue(-1));
$('spd').addEventListener('change', () => { S.speed = +$('spd').value; });
$('bAcc').addEventListener('click', () => acceptUpTo(S.f));
$('bAccAll').addEventListener('click', () => accept(N - 1));
$('bAccEvery').addEventListener('click', () => acceptUpTo(N - 1));
$('bProp').addEventListener('click', e => propagate(e.shiftKey ? 'forward' : 'both'));
$('bUndo').addEventListener('click', undo);
$('bRedo').addEventListener('click', redo);
$('bDel').addEventListener('click', deleteObject);
$('bExport').addEventListener('click', exportFrame);
$('bHelp').addEventListener('click', () => $('mHelp').classList.add('on'));
$('bFinish').addEventListener('click', finishVideo);
// Segment this video with the other model: clicks kept, objects marked not propagated, Enter redoes the masks
$('vModel').addEventListener('change', async () => {
  const sel = $('vModel'), m = sel.value, name = MODELS[m];
  if (!V || m === V.seg_model) return;
  if (S.job) { sel.value = V.seg_model; return toast('Wait for the running job to finish.'); }
  if (!confirm(`Segment this video with ${name} from now on?\n\nYour clicks are kept and the masks stay as they are. ` +
      `Every object is marked "not propagated": press Enter to redo its masks with ${name} (you can undo that). ` +
      `New clicks use ${name}.`)) { sel.value = V.seg_model; return; }
  try {
    await api('PUT', `/api/v/${V.id}/model`, {model: m});
    await resync();
    toast(`This video now uses ${name}. Press Enter to redo its masks with it.`, 7000);
  } catch (e) { sel.value = V.seg_model; fail(e); }
});
$('bCopy').addEventListener('click', () => {
  navigator.clipboard.writeText($('expPre').textContent).then(() => { $('bCopy').textContent = 'Copied'; }, () => { $('bCopy').textContent = 'Copy failed'; });
  setTimeout(() => { $('bCopy').textContent = 'Copy'; }, 1500);
});
document.querySelectorAll('[data-close]').forEach(b => b.addEventListener('click', () => b.closest('.modal').classList.remove('on')));
document.querySelectorAll('.modal').forEach(m => m.addEventListener('click', e => { if (e.target === m) m.classList.remove('on'); }));

/* ---------------------------------------------------------------- frame canvas: points, box, zoom */
cv.addEventListener('contextmenu', e => e.preventDefault());
cv.addEventListener('mousedown', e => { if (e.button === 1) e.preventDefault(); });   // no autoscroll on middle button
cv.addEventListener('pointerdown', e => {
  if (!V) return;
  cv.focus({preventScroll: true});
  if (e.button === 1) {
    S.pan = {sx: e.clientX, sy: e.clientY, vx: S.view.x, vy: S.view.y};
    cv.setPointerCapture(e.pointerId); cv.classList.add('panning'); e.preventDefault();
    return;
  }
  if (e.button !== 0 && e.button !== 2) return;
  if (S.job) return toast('Propagation is running. Points can be added when it finishes.');
  const o = selObj();
  if (!o) return toast('Create an object first: 1 tool, 2 device, 3 left hand, 4 right hand, 5 component.');
  if (o.hidden) return toast(`${nameOf(o)} is hidden. Show it to edit its points.`);
  const [x, y] = toImg(e);
  if (x < 0 || y < 0 || x >= IW || y >= IH) return;
  const cur = getPrompt(o.id, S.f), s = viewScale();
  const hit = cur.points.findIndex(q => Math.hypot((q[0] - x) * s, (q[1] - y) * s) < 9);
  if (hit >= 0) {
    const nx = clonePrompt(cur);
    nx.points.splice(hit, 1); nx.labels.splice(hit, 1);
    changePrompt(o.id, S.f, nx, 'remove point');
    return;
  }
  if (S.tool === 'box' && e.button === 0 && !e.shiftKey) {
    S.drag = {x0: x, y0: y, x1: x, y1: y, o: o.id, f: S.f};
    cv.setPointerCapture(e.pointerId);
    return;
  }
  const exclude = e.button === 2 || e.shiftKey || S.tool === 'exc';
  const nx = clonePrompt(cur);
  nx.points.push([Math.round(x), Math.round(y)]); nx.labels.push(exclude ? 0 : 1);
  changePrompt(o.id, S.f, nx, exclude ? 'exclude point' : 'include point');
});
cv.addEventListener('pointermove', e => {
  if (S.pan) {
    const s = viewScale();
    S.view.x = S.pan.vx - (e.clientX - S.pan.sx) / s; S.view.y = S.pan.vy - (e.clientY - S.pan.sy) / s;
    clampView(); drawFrame();
  } else if (S.drag) {
    const [x, y] = toImg(e);
    S.drag.x1 = Math.max(0, Math.min(IW, x)); S.drag.y1 = Math.max(0, Math.min(IH, y));
    drawFrame();
  }
});
cv.addEventListener('pointerup', () => {
  if (S.pan) { S.pan = null; cv.classList.remove('panning'); }
  if (S.drag) {
    const g = S.drag, s = viewScale();
    S.drag = null;
    if (Math.abs(g.x1 - g.x0) * s > 5 && Math.abs(g.y1 - g.y0) * s > 5) {
      const nx = clonePrompt(getPrompt(g.o, g.f));
      nx.box = [Math.round(Math.min(g.x0, g.x1)), Math.round(Math.min(g.y0, g.y1)), Math.round(Math.max(g.x0, g.x1)), Math.round(Math.max(g.y0, g.y1))];
      changePrompt(g.o, g.f, nx, 'box');
    } else drawFrame();
  }
});
cv.addEventListener('wheel', e => {
  if (!V) return;
  e.preventDefault();
  const [ix, iy] = toImg(e), r = cv.getBoundingClientRect();
  const z = Math.min(8, Math.max(1, S.view.z * Math.exp(-e.deltaY * 0.0015))), s = r.width / IW * z;
  S.view.z = z; S.view.x = ix - (e.clientX - r.left) / s; S.view.y = iy - (e.clientY - r.top) / s;
  clampView(); drawFrame();
}, {passive: false});

/* ---------------------------------------------------------------- timeline scrub */
const tlSeek = e => { const r = tl.getBoundingClientRect(); seek((e.clientX - r.left - LBL) / (TW - LBL - 8) * N - .5); };
let tdrag = false;
tl.addEventListener('pointerdown', e => { if (!V) return; tdrag = true; tl.setPointerCapture(e.pointerId); stop(); tlSeek(e); });
tl.addEventListener('pointermove', e => { if (tdrag) tlSeek(e); });
tl.addEventListener('pointerup', () => { tdrag = false; });

/* ---------------------------------------------------------------- keyboard */
document.addEventListener('keydown', e => {
  if (!V || $('app').hidden) return;
  if (e.target.closest('input,select,textarea')) return;
  const k = e.key;
  if (document.querySelector('.modal.on')) { if (k === 'Escape') document.querySelectorAll('.modal').forEach(m => m.classList.remove('on')); return; }
  if ((e.ctrlKey || e.metaKey) && k.toLowerCase() === 'z') { e.shiftKey ? redo() : undo(); e.preventDefault(); return; }
  if ((e.ctrlKey || e.metaKey) && k.toLowerCase() === 'y') { redo(); e.preventDefault(); return; }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const m = {
    ' ': () => { if (S.f >= N - 1) S.f = 0; S.playing = !S.playing; renderTrans(); },
    ArrowRight: () => { stop(); seek(S.f + (e.shiftKey ? 10 : 1)); },
    ArrowLeft: () => { stop(); seek(S.f - (e.shiftKey ? 10 : 1)); },
    f: () => stepIssue(e.shiftKey ? -1 : 1),
    a: () => acceptUpTo(S.f),
    d: () => { if (S.cur) { const i = S.issues.find(x => ikey(x) === ikey(S.cur)); if (i) dismiss(i); } },
    x: () => { const i = S.cur && S.issues.find(x => ikey(x) === ikey(S.cur)); i ? fixIssue(i) : toast('Select an issue first (F).'); },
    i: () => setTool('inc'), e: () => setTool('exc'), b: () => setTool('box'),
    o: () => $('bOv').click(), h: () => $('bBx').click(), l: () => $('bOut').click(),
    Enter: () => propagate(e.shiftKey ? 'forward' : 'both'),
    Escape: () => editPoints(p => { p.points = []; p.labels = []; p.box = null; }, 'clear points'),
    Backspace: () => editPoints(p => { if (p.points.length) { p.points.pop(); p.labels.pop(); } else p.box = null; }, 'remove point'),
    Delete: () => editPoints(p => { if (p.points.length) { p.points.pop(); p.labels.pop(); } else p.box = null; }, 'remove point'),
    '?': () => $('mHelp').classList.add('on'),
    '1': () => newObject('TOOL'), '2': () => newObject('DEVICE'),
    '3': () => newObject('HAND', 'left hand'), '4': () => newObject('HAND', 'right hand'),
    '5': () => newObject('COMPONENT'),
    '[': () => cycleObj(-1), ']': () => cycleObj(1),
    '0': () => { S.view = {z: 1, x: 0, y: 0}; drawFrame(); },
  };
  const fn = m[k] || (k.length === 1 ? m[k.toLowerCase()] : null);
  if (fn) { fn(); e.preventDefault(); }
});

/* ---------------------------------------------------------------- playback and layout */
let last = 0, accT = 0;
function loop(now) {
  if (S.playing && V) {
    const dt = Math.min(100, now - (last || now));
    accT += dt * S.speed;
    const step = 1000 / (V.fps || 30);
    if (accT >= step) {
      const k = Math.floor(accT / step);
      accT -= k * step;
      if (S.f + k >= N - 1) { S.f = N - 1; S.playing = false; } else S.f += k;
      light();
    }
  }
  last = now;
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);

const vw = document.querySelector('.view'), cvb = document.querySelector('.cv');
function fitStage() {
  if (!V) return;
  const st = getComputedStyle(vw);
  const pw = vw.clientWidth - parseFloat(st.paddingLeft) - parseFloat(st.paddingRight);
  const ph = vw.clientHeight - parseFloat(st.paddingTop) - parseFloat(st.paddingBottom);
  const ar = IW / IH;
  let w = pw;
  if (!matchMedia('(max-width:1000px)').matches) w = Math.min(pw, ph * ar);
  w = Math.max(200, Math.floor(w));
  cvb.style.width = w + 'px'; cvb.style.height = Math.floor(w / ar) + 'px';
}
new ResizeObserver(() => requestAnimationFrame(fitStage)).observe(vw);
new ResizeObserver(() => {
  if (!V) return;
  [CW, CH] = sizeCanvas(cv); [TW, TH] = sizeCanvas(tl);
  drawFrame(); drawTL(); drawSpark();
}).observe(cv);
new ResizeObserver(() => { if (V) { [TW, TH] = sizeCanvas(tl); drawTL(); } }).observe(tl);

/* ================================================================ pages */
function loadFrames() {
  const gen = ++loadGen;
  imgs = new Array(N);
  const order = [...Array(N).keys()].sort((a, b) => Math.abs(a - S.f) - Math.abs(b - S.f));
  let i = 0;
  const next = () => {
    if (gen !== loadGen || i >= order.length) return;
    const f = order[i++], im = new Image();
    im.decoding = 'async';
    im.onload = im.onerror = () => { if (gen !== loadGen) return; if (f === S.f) { $('cvl').hidden = true; drawFrame(); } next(); };
    im.src = `/frames/${V.id}/${String(f).padStart(5, '0')}.jpg`;
    imgs[f] = im;
  };
  for (let k = 0; k < 6; k++) next();
}

async function loadState(keep) {
  const st = await api('GET', `/api/v/${V.id}/state`);
  V = st.video; N = V.frames; IW = V.work_w; IH = V.work_h;
  S.classes = st.classes;
  S.objects = st.objects;
  renderClip(st);
  S.prompts = new Map(st.prompts.map(p => [pkey(p.o, p.frame), {points: p.points, labels: p.labels, box: p.box}]));
  S.tracks = {};
  for (const [k, t] of Object.entries(st.tracks)) S.tracks[k] = t;
  S.issues = st.issues;
  S.acc = new Uint8Array(N); st.accepted.forEach(f => { S.acc[f] = 1; });
  if (!keep || !objById(S.sel)) S.sel = S.objects.length ? S.objects[0].id : null;
  S.f = Math.min(S.f, N - 1);
  const sr = V.segment && V.segment.row;
  const crumbs = (sr ? [sr.workflow_rel || sr.video_name, `#${sr.index} ${sr.action} · ${sr.component || 'no component'}`]
    : [V.folder, V.name]).filter(Boolean).map(esc);
  $('crumb').innerHTML = `<a href="#" class="muted">Videos</a> › ${crumbs.slice(0, -1).join(' › ')}${crumbs.length > 1 ? ' › ' : ''}<b>${crumbs[crumbs.length - 1]}</b> · ${N} frames · ${Math.round(V.fps)} fps`;
  MODELS = st.models || MODELS;
  fillModels($('vModel'), V.seg_model);
  // the model's state when it is not simply ready (loading, failed); the menu already names it
  $('model').textContent = / ready/.test(st.model) ? '' : st.model;
  $('model').title = st.model;
  document.title = `${sr ? `${(sr.video_name || '').replace(/\.[^.]+$/, '')} #${sr.index}` : V.name} · Annotator`;
  $('bDl').href = `/api/v/${V.id}/export.json`;
  fitStage();
  [CW, CH] = sizeCanvas(cv); [TW, TH] = sizeCanvas(tl);
  if (!keep) loadFrames();
  renderAll();
  const pj = st.jobs.find(j => j.kind === 'propagate');
  if (pj && !S.job) follow(pj, S.objects.map(o => o.id)).then(() => refreshTracks()).catch(fail);
  return st;
}
const resync = () => loadState(true);

async function openVideo(key) {
  $('home').hidden = true; $('app').hidden = false;
  $('cvl').hidden = false; $('cvl').textContent = 'Opening…';
  Object.assign(S, {f: 0, sel: null, objects: [], prompts: new Map(), tracks: {}, issues: [], undo: [], redo: [],
    job: null, cur: null, lastMs: null, view: {z: 1, x: 0, y: 0}, playing: false});
  V = null; VKEY = key; loadGen++;
  $('cVis').checked = false;       // vis is chosen per video
  let r;
  try { r = await api('POST', '/api/open', {key, model: chosenModel()}); }
  catch (e) { $('cvl').textContent = `Could not open the video: ${e.message}`; return; }
  if (r.download) {                   // a Google Drive segment not cut yet: download its video, cut it, then open it
    const gen = loadGen;
    let j = r.download;
    while (j.state === 'queued' || j.state === 'running') {
      const ph = j.phase || '';
      $('cvl').textContent = j.state === 'queued' ? 'Waiting to prepare this segment…'
        : ph.startsWith('Cutting') ? `Cutting the segment from its workflow video: ${j.done} / ${j.total || '?'} frames · ${clock(j.elapsed)}`
        : ph.startsWith('Waiting') ? 'Waiting for the workflow video to download…'
        : `Downloading the workflow video from Google Drive: ${j.done} / ${j.total || '?'} MB (once per video) · ${clock(j.elapsed)}`;
      await sleep(700);
      if (gen !== loadGen || VKEY !== key) return;
      try { j = await api('GET', `/api/jobs/${j.id}`); } catch (e) { $('cvl').textContent = `Preparing the segment: ${e.message}`; return; }
    }
    if (j.state !== 'done') { $('cvl').textContent = `Could not prepare the segment: ${j.error || j.state}`; return; }
    return openVideo(key);
  }
  V = r.video; N = V.frames; IW = V.work_w; IH = V.work_h;
  setReview(V);
  if (!REVIEW) watchNext(key);
  fitStage();
  if (r.job) {
    const res = await follow(r.job, null, j => { $('cvl').textContent = `Extracting frames ${j.done} / ${j.total || '?'} (only the first time this video is opened)`; });
    if (!res) { $('cvl').textContent = 'Frame extraction failed. See the server log.'; return; }
  }
  try {
    const st = await loadState(false);
    if (!st.objects.length) toast('Add an object (1 tool, 2 device, 3 left hand, 4 right hand, 5 component) and click on it. Right-click on what is not part of it.', 8000);
  } catch (e) { $('cvl').textContent = `Could not load the video: ${e.message}`; }
}

// A workflow segment's sheet row in one line: "Phillips screwdriver · 2 hands · 14.8–25.8 s"
const segLine = s => [s.tool || 'no tool', s.hands ? `${s.hands} hand${s.hands > 1 ? 's' : ''}` : '',
  s.start_s != null ? `${(+s.start_s).toFixed(1)}–${(+s.end_s).toFixed(1)} s` : ''].filter(Boolean).join(' · ');
const pct = j => `${j.total ? Math.round(100 * j.done / j.total) : 0}%`;
function vlabel(v) {
  if (v.status === 'done') return ['done', 'Done'];
  if (v.status === 'saving') return ['prog', 'Saving…'];
  const dl = v.drive && v.drive.download;
  if (dl) return dl.state === 'queued' ? ['', 'Queued'] : (dl.phase || '').startsWith('Cutting') ? ['prog', `Cutting ${pct(dl)}`]
    : (dl.phase || '').startsWith('Waiting') ? ['', 'Waiting for download'] : ['prog', `Downloading ${pct(dl)}`];
  if (v.drive && !v.drive.here && !(v.objects || v.accepted))
    return ['', v.segment && v.drive.video_here ? 'Not cut yet' : `On Google Drive · ${v.drive.mb} MB`];
  if (v.extract) {
    const j = v.extract;
    if (j.state === 'queued') return ['', 'Queued for extraction'];
    if (j.phase.startsWith('Paused')) return ['', 'Extraction paused'];
    return ['prog', `Extracting ${j.total ? Math.round(100 * j.done / j.total) : 0}%`];
  }
  if (v.objects && v.accepted) return ['prog', `In progress · ${v.accepted}/${v.frames} accepted`];
  if (v.old) return ['old', 'Annotated (old scheme)'];
  if (v.status === 'ready') return ['ready', 'Frames ready'];
  return ['', 'Not started'];
}
const openGroups = new Set();
let showAnnotated = false;     // annotated videos are hidden from annotators; this shows them for checking

// The home page has two lists: videos to annotate (#) and videos already finished here (#annotated), where
// a checker sees each video's masks and opens it to correct it.
let homeTab = 'todo';
async function showHome(first = true) {
  const gen = first ? ++loadGen : loadGen;
  const done = homeTab === 'done', box = done ? 'arows' : 'vlist';
  if (first) {
    V = null; VKEY = null; S.playing = false; setReview(null);
    $('app').hidden = true; $('home').hidden = false; document.title = done ? 'Annotated videos' : 'Annotator';
    $('vlist').hidden = done; $('alist').hidden = !done;
    $('tTodo').setAttribute('aria-current', done ? 'false' : 'page'); $('tDone').setAttribute('aria-current', done ? 'page' : 'false');
    $(box).innerHTML = '<p class="muted">Loading…</p>';
    if (done) $('nextBox').hidden = true;
  }
  let d, st;
  try {
    // the first load also starts extracting the first unfinished videos in the background
    [d, st] = await Promise.all([done ? api('GET', '/api/annotated')
      : api('GET', `/api/videos?annotated=${showAnnotated}${first ? '&prefetch=true' : ''}`), api('GET', '/api/status')]);
  } catch (e) {
    $(box).innerHTML = `<p>Could not reach the server: ${esc(e.message)}</p>`;
    return;
  }
  if (gen !== loadGen) return;
  const vs = d.videos, f = d.folder;
  $('hStatus').textContent = `${st.gpu} · ${st.model}`;
  if (st.models) {
    MODELS = Object.fromEntries(st.models.map(m => [m.id, m.name]));
    defaultModel = st.default_model in MODELS ? st.default_model : defaultModel;
    if (document.activeElement !== $('segModel'))
      fillModels($('segModel'), chosenModel(), st.models.map(m => m.status).join('\n'));
  }
  if (first || document.activeElement !== $('fPath')) $('fPath').value = f.path;
  if (first || document.activeElement !== $('fSheet')) $('fSheet').value = (f.drive && f.drive.sheet && f.drive.sheet.link) || f.sheet_default || '';
  showSheetRow();
  $('bDemo').hidden = f.demo;
  $('bData').hidden = f.dataset || !f.dataset_exists;
  $('nDone').textContent = done ? vs.length : d.finished;
  pubDel = d.deleting || 0;
  pubOn = d.publish !== false;
  showPubBox(d.unpublished);
  if (done) return showAnnotatedList(d, first, gen);
  const ready = vs.filter(v => v.status === 'ready' && !v.extract).length;
  const gd = f.drive, sh = gd && gd.sheet;
  $('fNote').innerHTML = (gd ? `<span class="gd${gd.signed_in ? '' : ' bad'}"><b>Google Drive · ${esc(gd.name)}</b> · ` +
      `${gd.files} workflow videos, annotated action by action from the <a href="${esc(sh ? sh.link : '#')}" target="_blank" rel="noopener">segments sheet</a>` +
      (sh ? ` (${sh.segments} segments${sh.unsegmented ? `, ${sh.unsegmented} videos not segmented yet` : ''}` +
        `${sh.problems ? `, ${sh.problems} rows with a problem` : ''}; read ${esc(when(sh.read))})` : '') +
      `. A segment is cut from its video when it is opened (the next ${f.prefetch_ahead} ahead); on Finish its clip, ` +
      `annotations and frames go to <span class="mono">${esc(gd.dest)}/&lt;group&gt;/&lt;video&gt;/&lt;NN_action_component_UID&gt;/</span>.` +
      (sh && sh.error ? ` <b>The sheet could not be read just now</b> (the last copy is used): ${esc(sh.error)}` : '') +
      (gd.signed_in ? '' : ` <b>The server is not signed in to Google Drive:</b> on the annotator PC run <span class="mono">${esc(gd.login)}</span>`) +
      '</span><br>' : '') +
    esc(`${vs.length} ${gd ? 'segments' : 'videos'} to annotate · ${ready} with frames ready` +
    (f.metadata || gd ? '' : ' · no metadata DB (objects are not pre-filled)') +
    `. While you annotate, frames of the next ${f.prefetch_ahead} videos are extracted in the background. `) +
    (d.hidden ? `${d.hidden} annotated videos are hidden. <a href="#" id="showAnn">Show them</a>`
      : showAnnotated ? `Annotated videos are shown. <a href="#" id="showAnn">Hide them</a>` : '');
  if ($('showAnn')) $('showAnn').addEventListener('click', e => { e.preventDefault(); showAnnotated = !showAnnotated; showHome(); });
  const nxt = vs.find(v => v.key === d.resume);
  $('nextBox').hidden = !nxt;
  if (nxt) {
    const [, lab] = vlabel(nxt);
    $('nextBox').innerHTML = `<div><div class="muted small">${nxt.objects || nxt.accepted ? 'Continue' : 'Start with'}</div>` +
      `<b>${esc(nxt.segment ? `${nxt.folder} · ${nxt.name}` : nxt.key)}</b> <span class="muted small">· ${esc(lab)}</span></div>` +
      `<a class="btn pri" href="#v=${encodeURIComponent(nxt.key)}">${nxt.objects || nxt.accepted ? 'Continue' : 'Start annotating'} ▸</a>`;
  }
  // One collapsible group per folder (the dataset has thousands of videos): only open groups are drawn.
  const groups = {};
  vs.forEach(v => { (groups[v.folder || '(top folder)'] = groups[v.folder || '(top folder)'] || []).push(v); });
  if (first && nxt) openGroups.add(nxt.folder || '(top folder)');
  const row = v => {
    const [cls, label] = vlabel(v);
    return `<div class="vrow"><span class="nm">${esc(v.name)}${v.segment ? ` <span class="seg">· ${esc(segLine(v.segment))}</span>`
      : v.action ? ` <span class="act">· ${esc(v.action)}</span>` : ''}</span>` +
      `<span class="st ${cls}">${esc(label)}</span>` +
      `<span class="muted small mono">${v.frames ? `${v.frames} frames` : ''}${v.objects ? ` · ${v.objects} objects` : ''}</span>` +
      `<a class="btn" href="#v=${encodeURIComponent(v.key)}">Open</a></div>`;
  };
  // Google Drive: workflow videos the sheet has no rows for yet, and rows that can't be cut (shown, not opened)
  const extra = (d.problems && d.problems.length ? `<details class="vgroup off"><summary><h2>Rows with a problem in the sheet · ${d.problems.length}</h2></summary>` +
      d.problems.map(p => `<div class="vrow"><span class="nm">${esc(p.video)} · #${p.index ?? '?'} ${esc(p.action || '')}</span>` +
        `<span class="why">${esc(p.problem)}</span><span></span><span></span></div>`).join('') + '</details>' : '') +
    (d.unsegmented && d.unsegmented.length ? `<details class="vgroup off"><summary><h2>Not segmented yet · ${d.unsegmented.length}</h2></summary>` +
      `<p class="muted small">Add a row per action of these videos to the segments sheet; they appear above within a few minutes.</p>` +
      d.unsegmented.map(u => `<div class="vrow"><span class="nm">${esc(u.key)}</span><span class="st">No rows in the sheet</span>` +
        `<span class="muted small mono">${u.mb} MB</span><span></span></div>`).join('') + '</details>' : '');
  $('vlist').innerHTML = (Object.entries(groups).map(([g, list]) => {
    const isOpen = openGroups.has(g);
    return `<details class="vgroup" data-g="${esc(g)}"${isOpen ? ' open' : ''}><summary><h2>${esc(g)} · ${list.length}${gd ? ' segments' : ''}</h2></summary>` +
      `${isOpen ? list.map(row).join('') : ''}</details>`;
  }).join('') || (gd ? '<p class="muted">No segments to annotate in this folder.</p>' : '<p class="muted">No videos in this folder.</p>')) + extra;
  $('vlist').querySelectorAll('details.vgroup[data-g]').forEach(dEl => dEl.addEventListener('toggle', () => {
    const g = dEl.dataset.g;
    if (dEl.open) { openGroups.add(g); if (!dEl.querySelector('.vrow')) dEl.insertAdjacentHTML('beforeend', groups[g].map(row).join('')); }
    else openGroups.delete(g);
  }));
  // keep the extraction status live while videos are being prepared
  if (vs.some(v => v.extract || (v.drive && v.drive.download))) setTimeout(() => { if (gen === loadGen && !V) showHome(false); }, 1000);
}

let pubDel = 0;                // deleted videos waiting for Publish to remove them from the DB and the cluster
let pubOn = true;              // Publish configured on the server (ANNOT_PUBLISH_REMOTE)
function showPubBox(n) {
  const pubRunning = pubJob && (pubJob.state === 'running' || pubJob.state === 'queued');
  if (!pubOn && !pubRunning) { $('pubBox').hidden = true; return; }
  $('pubBox').hidden = !n && !pubDel && !pubRunning;
  $('pubTxt').textContent = pubRunning ? 'Publishing to the cluster (progress at the top right)…'
    : [n ? `${n} finished video${n > 1 ? 's are' : ' is'} saved on this PC only, not on the cluster yet.` : '',
       pubDel ? `${pubDel} deleted video${pubDel > 1 ? 's wait' : ' waits'} to be removed from the DB and the cluster.` : ''].filter(Boolean).join(' ');
  $('bPub').textContent = pubRunning ? 'Show progress' : 'Publish to cluster…';
  $('bPubCheck').hidden = !n || (homeTab === 'done' && revFilter === 'local');
}

/* ---------------------------------------------------------------- annotated videos: check and correct */
const when = t => t ? new Date(t * 1000).toLocaleString([], {day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit'}) : '';
const REV_FILTERS = [
  ['local', 'Not on the cluster yet', r => r.status === 'done' && (r.cluster === 'local' || r.cluster === 'changed')],
  ['edited', 'Changed, not saved', r => !!r.edited],
  ['published', 'On the cluster', r => r.cluster === 'published' || r.source === 'db'],
  ['drive', 'Google Drive', r => (r.cluster || '').startsWith('drive')],
  ['db', 'Annotated before', r => r.source === 'db' || !!r.imported],
  ['all', 'All', () => true]];
let revFilter = 'all', revQuery = '', revRows = [], revShown = 40;
// the keys of the list as last shown, in its order: "Next annotated" in the annotator walks through it
let revList = JSON.parse(sessionStorage.getItem('revList') || '[]');

function alabel(r) {
  if (r.status === 'saving') return ['prog', 'Saving…'];
  if (r.edited) return ['prog', 'Changed, not saved'];
  if (r.cluster === 'drive') return ['done', 'On Google Drive'];
  if (r.cluster === 'drive_up') return ['prog', r.upload && r.upload.total ? `Uploading to Drive ${r.upload.done} / ${r.upload.total} files` : 'Uploading to Drive…'];
  if (r.cluster === 'drive_wait') return ['ready', 'Waiting to upload to Drive'];
  if (r.cluster === 'drive_err') return ['bad', 'Upload to Drive failed'];
  if (r.cluster === 'local') return ['ready', 'On this PC only'];
  if (r.cluster === 'changed') return ['ready', 'Finished again, not on the cluster'];
  return ['done', r.imported ? 'On the cluster · annotated before' : 'On the cluster'];
}
// A video annotated before (old scheme, or published from another folder) and not opened here yet: pictures
// from its annotations.json on the cluster. View shows its frames; Check loads the annotation in as masks and
// opens it in the annotator like a finished video.
function orow(r) {
  const thumbs = `<img class="strip" loading="lazy" alt="" src="/api/old/${r.db_id}/thumbs.jpg?w=320" onerror="this.style.visibility='hidden'">`;
  const objs = [r.tool, r.device, r.component].filter(Boolean).join(' · ');
  return `<div class="arow"><a class="thumbs" href="#old=${r.db_id}" title="View the annotated frames of ${esc(r.name)}">${thumbs}</a>` +
    `<div class="ainfo"><div class="nm">${esc(r.name)}${r.action ? ` <span class="act">· ${esc(r.action)}</span>` : ''}</div>` +
    `<div class="muted small">${esc(r.folder)} · DB id ${r.db_id}${objs ? ` · ${esc(objs)}` : ''}${r.hands ? ` · ${r.hands} hand${r.hands > 1 ? 's' : ''}` : ''}` +
    `${r.frames ? ` · ${r.frames} frames` : ''}</div>` +
    `<span class="st done" title="${esc(r.annotation_path)}">On the cluster · annotated before</span></div>` +
    `<div class="abtns"><a class="btn" href="#old=${r.db_id}" title="Look through its annotated frames">View</a>` +
    `<button data-import="${r.db_id}" title="Open it in the annotator with its annotations as masks, to check and correct it">Check ▸</button></div></div>`;
}
async function checkOld(btn) {
  const id = btn.dataset.import, row = btn.closest('.arow');
  btn.disabled = true; btn.textContent = 'Loading…';
  row.querySelector('.aerr')?.remove();
  let r;
  try { r = await api('POST', `/api/old/${id}/import`); } catch (e) {
    btn.disabled = false; btn.textContent = 'Check ▸';
    row.querySelector('.ainfo').insertAdjacentHTML('beforeend', `<div class="small aerr">${esc(e.message)}</div>`);
    return;
  }
  const msg = [r.already ? '' : `Loaded ${r.objects.length} object${r.objects.length === 1 ? '' : 's'} from the earlier annotation.`,
    r.renamed && r.renamed.length ? `Renamed to the DB names: ${r.renamed.map(([a, b]) => `${a} → ${b}`).join(', ')}.` : '',
    r.objects && r.objects.some(o => o.name === 'None') ? 'An object is named "None": give it its name.' : '',
    r.skipped_frames && r.skipped_frames.length ? `${r.skipped_frames.length} annotated frames are past the end of the video and were left out.` : '',
    r.switched ? 'The video folder is now the MAD dataset.' : ''].filter(Boolean).join(' ');
  location.hash = '#v=' + encodeURIComponent(r.key);
  if (msg) setTimeout(() => toast(msg, 9000), 50);
}
$('arows').addEventListener('click', e => { const b = e.target.closest('button[data-import]'); if (b && !b.disabled) checkOld(b); });
function arow(r) {
  if (r.source === 'db') return orow(r);
  const [cls, lab] = alabel(r), href = `#v=${encodeURIComponent(r.key)}`, t = Math.round(r.edited || r.finished || 0);
  const fs = r.frames > 2 ? [1, 2, 3].map(k => Math.round((r.frames - 1) * k / 4)) : [0];
  return `<div class="arow"><a class="thumbs" href="${href}" title="Open ${esc(r.name)} to see every frame">` +
    fs.map(f => `<img loading="lazy" alt="Frame ${f}" src="/api/v/${r.id}/thumb.jpg?f=${f}&w=320&t=${t}" onerror="this.style.visibility='hidden'">`).join('') +
    `</a><div class="ainfo"><div class="nm">${esc(r.name)}` +
    (r.action ? ` <span class="act">· ${esc(r.action)}</span>` : ' <span class="act need">· no action label</span>') + '</div>' +
    `<div class="muted small">${esc(r.folder)}${r.db_id != null ? ` · DB id ${r.db_id}` : ''} · ${r.objects} object${r.objects === 1 ? '' : 's'} · ` +
    `${r.frames} frames · ${r.edited ? 'changed' : 'finished'} ${esc(when(r.edited || r.finished))}</div>` +
    `<span class="st ${cls}"${r.drive_dest ? ` title="On Drive: ${esc(r.drive_dest)}"` : ''}>${esc(lab)}</span>` +
    (r.cluster === 'drive_err' ? `<div class="small aerr">${esc(r.drive_err || '')}</div>` : '') +
    (r.gone ? '<div class="small warn">No longer in the segments sheet</div>'
      : r.labels_changed ? '<div class="small warn">Labels changed in the sheet: open it and Finish to update Drive</div>' : '') + '</div>' +
    `<div class="abtns">${r.cluster === 'drive_err' ? `<button data-upload="${r.id}" title="Upload its annotation to Google Drive again">Retry upload</button>` : ''}` +
    `<a class="btn" href="${href}">Check ▸</a></div></div>`;
}
$('arows').addEventListener('click', async e => {
  const b = e.target.closest('button[data-upload]');
  if (!b) return;
  b.disabled = true; b.textContent = 'Uploading…';
  try { await api('POST', `/api/v/${b.dataset.upload}/upload`); } catch (err) { toast(err.message, 8000, true); }
  showHome(false);
});
function renderAnnotated() {
  const q = revQuery.trim().toLowerCase();
  const filt = (REV_FILTERS.find(x => x[0] === revFilter) || REV_FILTERS[REV_FILTERS.length - 1])[2];
  $('aChips').innerHTML = REV_FILTERS.map(([k, lab, fn]) =>
    `<button data-f="${k}" aria-pressed="${k === revFilter}">${lab} <span class="mono">${revRows.filter(fn).length}</span></button>`).join('');
  const list = revRows.filter(filt).filter(r => !q ||
    `${r.folder}/${r.name} ${r.action} ${r.tool || ''} ${r.device || ''} ${r.component || ''} ${r.db_id ?? ''}`.toLowerCase().includes(q));
  revList = list.filter(r => r.source !== 'db').map(r => r.key);     // "Next annotated" opens only videos with masks here
  sessionStorage.setItem('revList', JSON.stringify(revList));
  const more = list.length - revShown;
  $('arows').innerHTML = list.length
    ? list.slice(0, revShown).map(arow).join('') + (more > 0 ? `<button id="aMore" class="more">Show ${Math.min(40, more)} more (${more} not shown)</button>` : '')
    : `<p class="muted">${revRows.length ? 'No video matches.' : 'No annotated video yet.'}</p>`;
  showPubBox(revRows.filter(REV_FILTERS[0][2]).length);
}
function showAnnotatedList(d, first, gen) {
  revRows = d.videos;
  if (first) revShown = 40;
  const nDb = revRows.filter(r => r.source === 'db').length;
  $('fNote').textContent = `Every annotated video. First those opened here, newest first; then the ${nDb} other videos the metadata DB ` +
    `lists as annotated, by folder. Check opens a video with its masks to correct it (for an earlier annotation, its ` +
    `annotations.json is loaded from the cluster first); Finish video saves the corrections, and the next Publish brings them ` +
    `to the cluster, into the video's same annotation folder. View only looks through the annotated frames.` +
    (d.folder.drive ? ` Segments of the Google Drive workflow videos (${d.folder.drive.name}) go to Drive on Finish instead, into ` +
      `${d.folder.drive.dest}/<group>/<video>/<NN_action_component_UID>/ (clip, annotations.json, frames); finishing one again replaces that folder.` : '');
  if (first || document.activeElement !== $('aFind')) $('aFind').value = revQuery;
  renderAnnotated();
  if (revRows.some(r => r.status === 'saving' || r.cluster === 'drive_up' || r.cluster === 'drive_wait')) setTimeout(() => { if (gen === loadGen && !V) showHome(false); }, 1500);
}
$('aChips').addEventListener('click', e => {
  const b = e.target.closest('button[data-f]');
  if (!b) return;
  revFilter = b.dataset.f; revShown = 40;
  history.replaceState(null, '', revFilter === 'all' ? '#annotated' : `#annotated=${revFilter}`);
  renderAnnotated();
});
$('aFind').addEventListener('input', () => { revQuery = $('aFind').value; revShown = 40; renderAnnotated(); });
$('arows').addEventListener('click', e => { if (e.target.id === 'aMore') { revShown += 40; renderAnnotated(); } });

// A finished video opened from the list (or by its link): the annotator works as usual, the bar under the
// header says so, Finish saves the corrections and "Next annotated" walks through the list.
let REVIEW = false;
const NOTE_HTML = $('note').innerHTML, FINISH_TITLE = $('bFinish').title;
function setReview(v) {
  REVIEW = !!v && (v.status === 'done' || v.status === 'saving');
  $('note').classList.toggle('rev', REVIEW);
  $('bFinish').title = REVIEW ? 'Save the corrections (the files of this video are written again) and open the next annotated video' : FINISH_TITLE;
  if (!REVIEW) { $('note').innerHTML = NOTE_HTML; return; }
  const cl = v.drive ? (v.drive_up && v.drive_up >= v.updated ? 'its annotation is on Google Drive' : 'its annotation is not on Google Drive yet')
    : v.published == null ? 'not on the cluster yet' : v.updated > v.published ? 'finished again, not on the cluster yet' : 'on the cluster';
  const ed = v.edited && v.edited > v.updated;
  $('note').innerHTML = (v.imported
    ? `<b>Checking an earlier annotation</b> · loaded from the cluster ${esc(when(v.imported))} · ${cl}. A click on a mask corrects that mask; propagate to carry the correction through the video. `
    : `<b>Checking a finished video</b> · finished ${esc(when(v.updated))} · ${cl}. `) +
    (ed ? '<b class="warn">It was changed after that:</b> press Finish video to save the changes. '
        : 'Correct it like any video; its saved files change only when you press Finish video. ') +
    '<a href="#annotated">◂ Annotated videos</a>';
  const b = $('bNextV');
  b.disabled = false; b.innerHTML = 'Next annotated ▸';
  b.title = 'Open the next video of the annotated list (changes here are kept; Finish video saves them to the files)';
}
async function nextAnnotated(after, backAtEnd) {
  let list = revList;
  if (!list.length) {
    try { list = (await api('GET', '/api/annotated')).videos.filter(r => r.source !== 'db').map(r => r.key); } catch (e) { return fail(e); }
  }
  const k = list[list.indexOf(after) + 1];
  if (k && k !== after) { location.hash = '#v=' + encodeURIComponent(k); return; }
  if (backAtEnd) { location.hash = '#annotated'; return; }
  toast('That is the last video of the annotated list.', 4000);
}

/* ---------------------------------------------------------------- viewer for annotations already in the DB */
let OV = null, ovK = 0, ovPlay = false, ovGen = 0;
const ovOn = () => $('mOld').classList.contains('on');
const ovW = () => Math.min(1600, Math.round(($('oImg').clientWidth || 960) * (window.devicePixelRatio || 1)));
const ovUrl = k => `/api/old/${OV.db_id}/frame.jpg?i=${k}&w=${ovW()}`;
async function openOld(id) {
  const gen = ++ovGen;
  OV = null; ovK = 0; ovPlay = false;
  $('mOld').classList.add('on');
  $('oTitle').textContent = `DB id ${id}`;
  $('oMeta').textContent = ''; $('oLegend').innerHTML = ''; $('oCtr').textContent = '';
  $('oImg').removeAttribute('src');
  $('oLoad').hidden = false; $('oLoad').textContent = 'Downloading its annotations and frames from the cluster…';
  let d;
  try { d = await api('GET', `/api/old/${id}`); } catch (e) { if (gen === ovGen) $('oLoad').textContent = `Could not open it: ${e.message}`; return; }
  if (gen !== ovGen) return;
  OV = d;
  const parts = d.video_path.split('/');
  $('oTitle').textContent = parts.slice(-2).join('/');
  $('oMeta').textContent = [d.action, [d.tool, d.device, d.component].filter(Boolean).join(' · '),
    d.hands ? `${d.hands} hand${d.hands > 1 ? 's' : ''}` : '', `${d.images.length} annotated frames` + (d.video_frames ? ` of ${d.video_frames}` : ''),
    `DB id ${d.db_id}`, d.annotation_path].filter(Boolean).join('  ·  ');
  $('oLegend').innerHTML = d.categories.map(c => `<span><i style="background:${c.color}"></i>${esc(c.name)} <span class="muted mono">${c.annotations}</span></span>`).join('') ||
    '<span class="muted">No polygons in this annotations.json.</span>';
  $('oSlider').max = Math.max(0, d.images.length - 1);
  if (!d.images.length) { $('oLoad').textContent = 'This annotations.json has no images.'; return; }
  ovShow(0);
}
function ovShow(k) {
  if (!OV || !OV.images.length) return;
  ovK = Math.max(0, Math.min(OV.images.length - 1, k));
  const im = OV.images[ovK];
  $('oImg').src = ovUrl(ovK);
  $('oSlider').value = ovK;
  $('oCtr').textContent = `${ovK + 1} / ${OV.images.length}` + (im.frame != null ? ` · frame ${im.frame}` : '') + ` · ${im.objects} object${im.objects === 1 ? '' : 's'}`;
  if (ovK + 1 < OV.images.length) new Image().src = ovUrl(ovK + 1);      // the next frame is ready when asked for
}
function ovToggle(on = !ovPlay) {
  ovPlay = on && !!OV && OV.images.length > 1;
  $('oPlay').textContent = ovPlay ? 'Pause' : 'Play';
  if (ovPlay && ovK >= OV.images.length - 1) ovShow(0);
  else if (ovPlay) ovShow(ovK + 1);
}
$('oImg').addEventListener('load', () => {
  $('oLoad').hidden = true;
  if (ovPlay && ovOn()) setTimeout(() => { if (!ovPlay || !ovOn()) return; if (ovK >= OV.images.length - 1) ovToggle(false); else ovShow(ovK + 1); }, 70);
  else if (!ovOn()) ovToggle(false);
});
$('oImg').addEventListener('error', () => { if (OV) { $('oLoad').hidden = false; $('oLoad').textContent = 'This frame could not be drawn.'; } });
$('oPrev').addEventListener('click', () => { ovToggle(false); ovShow(ovK - 1); });
$('oNext').addEventListener('click', () => { ovToggle(false); ovShow(ovK + 1); });
$('oPlay').addEventListener('click', () => ovToggle());
$('oSlider').addEventListener('input', () => { ovToggle(false); ovShow(+$('oSlider').value); });
document.addEventListener('keydown', e => {
  if (!ovOn() || e.target.tagName === 'INPUT' && e.target.type !== 'range') return;
  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
    e.preventDefault(); ovToggle(false); ovShow(ovK + (e.key === 'ArrowLeft' ? -1 : 1) * (e.shiftKey ? 10 : 1));
  } else if (e.key === ' ') { e.preventDefault(); ovToggle(); }
  else if (e.key === 'Escape') { ovToggle(false); $('mOld').classList.remove('on'); }     // the viewer is on the home page
});

// The segments sheet is asked for only with a Google Drive folder: its workflow videos are annotated action by action.
const isDriveLink = s => s.includes('drive.google.com');
const showSheetRow = () => { $('fSheetRow').hidden = !isDriveLink($('fPath').value); };
$('fPath').addEventListener('input', showSheetRow);
$('fForm').addEventListener('submit', async e => {
  e.preventDefault();
  const isDrive = isDriveLink($('fPath').value);
  $('fNote').textContent = isDrive ? 'Listing the Google Drive folder and reading the segments sheet…' : 'Reading the folder…';
  $('fForm').querySelector('button[type=submit]').disabled = true;
  try { await api('PUT', '/api/folder', {path: $('fPath').value.trim(), sheet: isDrive ? $('fSheet').value.trim() : ''}); showHome(); }
  catch (err) { $('fNote').textContent = err.message; }
  finally { $('fForm').querySelector('button[type=submit]').disabled = false; }
});
$('segModel').addEventListener('change', () => {
  localStorage.setItem('segModel', $('segModel').value);
  toast(`Videos you open for the first time are segmented with ${MODELS[$('segModel').value]}. ` +
    'Videos already started keep their model (switch it on the video\'s page).', 6000);
});
for (const [id, path] of [['bDemo', 'demo'], ['bData', 'dataset']]) {
  $(id).addEventListener('click', async () => {
    $('fNote').textContent = 'Reading the folder…';
    try { await api('PUT', '/api/folder', {path}); showHome(); }
    catch (err) { $('fNote').textContent = err.message; }
  });
}

// The Next button shows how far the next video's frames are, until it is ready.
async function watchNext(key) {
  for (;;) {
    if (VKEY !== key) return;
    let n;
    try { n = await api('GET', `/api/next?after=${encodeURIComponent(key)}`); } catch (_) { n = null; }
    if (VKEY !== key) return;
    const b = $('bNextV');
    if (n && n.key) {
      const st = n.state === 'extracting' || n.state === 'downloading' ? `${n.total ? Math.round(100 * n.done / n.total) : 0}%`
        : n.state === 'queued' ? 'queued' : '';      // 'new': the background queue picks it up in a moment
      b.disabled = false;
      const cutting = n.state === 'downloading' && (n.phase || '').startsWith('Cutting');
      b.innerHTML = `Next video ▸${st ? ` <span class="pct">${cutting ? '✂' : n.state === 'downloading' ? '↓' : ''}${st}</span>` : ''}`;
      b.title = `${n.key}: ${n.state === 'ready' ? 'frames ready, opens at once' : cutting ? `cutting the segment, ${st}`
        : n.state === 'downloading' ? `downloading from Google Drive, ${st}`
        : st ? `frames ${st}` : 'frames being prepared'}`;
      if (n.state === 'ready') return;
    } else {
      b.disabled = true; b.innerHTML = 'Next video ▸'; b.title = 'No other unfinished video in the folder';
      return;
    }
    await sleep(1500);
  }
}

/* ---------------------------------------------------------------- publish to the cluster */
let pubPlan = null, pubJob = null, pubWatching = false;
const pubLabels = ch => Object.entries(ch || {}).map(([k, v]) => `${k} → "${esc(v)}"`).join(', ');
const loading = (title, sub, pct) => `<div class="busy"><span class="spin big"></span><div><div>${esc(title)}</div>` +
  (sub ? `<div class="muted small">${esc(sub)}</div>` : '') +
  (pct != null ? `<div class="bar"><i style="width:${Math.round(pct)}%"></i></div>` : '') + '</div></div>';
async function openPublish() {
  $('mPub').classList.add('on'); $('pubFoot').hidden = true; pubPlan = null;
  // a publish running, or finished and not looked at yet: show that instead of a new check
  if (pubJob && (pubJob.state === 'running' || pubJob.state === 'queued' || !pubJob.seen)) return showPubJob();
  $('pubBody').innerHTML = loading('Checking the cluster…', 'Downloading the metadata DB and listing the annotation folders. Nothing is written yet. This takes about 10 seconds.');
  try { pubPlan = await api('GET', '/api/publish/preview'); }
  catch (e) { $('pubBody').innerHTML = `<p class="why">${esc(e.message)}</p>`; return; }
  if (!$('mPub').classList.contains('on')) return;
  renderPubPlan();
}
function renderPubPlan() {
  const ok = pubPlan.items.filter(i => i.ok), dels = pubPlan.deletions || [], okDel = dels.filter(i => i.ok);
  $('pubBody').innerHTML =
    `<p class="muted small" style="margin:0 0 10px">To <span class="mono">${esc(pubPlan.remote)}</span>. Each folder is copied to <span class="mono">MAD-DetectionSegmentation/&lt;Folder&gt;/</span>, then <span class="mono">maintenance_dataset.db</span> gets the <span class="mono">annotation_path</span> of each video` +
    (dels.length ? ' and loses the rows of the deleted videos, whose files are then deleted from the cluster' : '') +
    `. The DB is first backed up on the cluster as <span class="mono">maintenance_dataset.db.bak_${esc(pubPlan.stamp)}</span> and on this PC.</p>` +
    (pubPlan.items.length ? `<table class="pt"><tr><th>Video</th><th>DB id</th><th>Goes to</th><th>Files</th><th></th></tr>` +
    pubPlan.items.map(i => `<tr><td>${esc(i.video)}${i.republish ? ' <span class="muted small">(again)</span>' : ''}</td><td class="mono">${i.db_id ?? '–'}</td>` +
      `<td class="mono small">${esc(i.target)}</td><td class="mono small">${i.images} images${i.vis ? ` + ${i.vis} vis` : ''}</td>` +
      (i.ok ? `<td><span class="ok">will publish</span>${Object.keys(i.changes).length ? `<div class="chg">DB labels: ${pubLabels(i.changes)}</div>` : ''}` +
              `${i.notes.map(n => `<div class="chg">${esc(n)}</div>`).join('')}</td>`
            : `<td class="why">skipped: ${esc(i.why)}</td>`) + '</tr>').join('') + '</table>' : '') +
    (dels.length ? `<p style="margin:16px 0 6px"><b>Deleted videos</b> <span class="muted small">· removed for good: the file cannot be brought back after this</span></p>` +
      `<table class="pt"><tr><th>Video</th><th>DB id</th><th>Reason</th><th>On the cluster</th><th></th></tr>` +
      dels.map(i => `<tr><td>${esc(i.video)}</td><td class="mono">${i.db_id ?? '–'}</td><td>${esc(i.reason)}</td>` +
        (i.ok ? `<td class="small">${i.db_done ? '' : 'DB row removed, then '}file deleted: <span class="mono">${esc(i.file)}</span>` +
                (i.ann_dir ? `<div class="chg">its annotation folder is moved to <span class="mono">${esc(i.ann_backup)}</span></div>` : '') + '</td>' +
                `<td>${i.db_done ? '' : `<button class="keep" data-keep="${i.id}" title="Do not delete it: it goes back to the video list">Keep it</button>`}</td>`
              : `<td class="why" colspan="2">skipped: ${esc(i.why)}</td>`) + '</tr>').join('') + '</table>' : '');
  $('pubFoot').hidden = !ok.length && !okDel.length;
  $('bPubGo').textContent = [ok.length ? `Publish ${ok.length} video${ok.length > 1 ? 's' : ''}` : '',
    okDel.length ? `${ok.length ? 'delete' : 'Delete'} ${okDel.length}` : ''].filter(Boolean).join(' and ');
}
$('pubBody').addEventListener('click', async e => {
  const b = e.target.closest('button[data-keep]');
  if (!b || !pubPlan) return;
  b.disabled = true;
  try { await api('POST', `/api/v/${b.dataset.keep}/undelete`); } catch (err) { b.disabled = false; return toast(err.message, 8000, true); }
  pubPlan.deletions = pubPlan.deletions.filter(i => String(i.id) !== b.dataset.keep);
  renderPubPlan();
  if (!$('home').hidden) showHome(false);
});
$('bPub').addEventListener('click', openPublish);
// Publishing runs on the server; the dialog closes at once and the indicator at the top right (on the video
// list and in the annotator) shows the progress, so annotating goes on meanwhile. Click it for details.
$('bPubGo').addEventListener('click', async () => {
  if (!pubPlan) return;
  const ids = [...pubPlan.items, ...(pubPlan.deletions || [])].filter(i => i.ok).map(i => i.id);
  try { pubJob = await api('POST', '/api/publish', {ids, labels: $('cLabels').checked}); }
  catch (e) { return toast(e.message, 8000, true); }
  pubJob.seen = false;
  $('mPub').classList.remove('on');
  toast(`Publishing ${ids.length} video${ids.length > 1 ? 's' : ''} in the background. You can keep annotating; the indicator at the top right shows the progress.`, 6000);
  watchPublish();
  if (!$('home').hidden) showHome(false);
});
// the job's total is (videos to copy + 1 for the DB update); 0 while the cluster is still being checked
function pubStep(j) {
  const n = Math.max(0, (j.total || 0) - 1);
  if (!j.total) return {short: 'Publishing: checking', long: 'Checking the cluster', pct: 3};
  if ((j.phase || '').startsWith('Copying') || (j.phase || '').startsWith('Backing up')) return {short: `Publishing ${Math.min(j.done + 1, n)}/${n}`,
    long: `Video ${Math.min(j.done + 1, n)} of ${n}: ${j.phase}`, pct: 5 + 85 * j.done / Math.max(1, n)};
  if ((j.phase || '').startsWith('Deleting')) return {short: 'Publishing: deleting', long: j.phase, pct: 95};
  return {short: 'Publishing: DB', long: 'Updating the metadata DB (backup, update, check)', pct: 92};
}
function renderPubInd() {
  const j = pubJob;
  document.querySelectorAll('.pubind').forEach(b => {
    b.hidden = !j || (j.seen && (j.state === 'done' || j.state === 'error'));
    if (b.hidden) return;
    b.classList.toggle('ok', j.state === 'done'); b.classList.toggle('err', j.state === 'error');
    b.innerHTML = j.state === 'done' ? `✓ Published ${(j.result && j.result.published.length) || 0}`
      : j.state === 'error' ? '⚠ Publish failed'
      : `<span class="spin"></span>${esc(pubStep(j).short)}`;
    b.title = j.state === 'done' ? 'Publish finished. Click for the details.' : j.state === 'error' ? `Publish stopped: ${j.error}. Click for the details.`
      : `${j.phase || 'Starting'}. Click for details. You can keep annotating.`;
  });
}
async function watchPublish() {
  if (pubWatching) return;
  pubWatching = true;
  try {
    for (;;) {
      renderPubInd();
      if ($('mPub').classList.contains('on') && !pubPlan) showPubJob();
      if (pubJob.state === 'done' || pubJob.state === 'error') break;
      await sleep(1200);
      try { pubJob = {...(await api('GET', `/api/jobs/${pubJob.id}`)), seen: pubJob.seen}; }
      catch (e) {                                  // unknown job: stop asking
        if (e.status === 404) { pubJob = {...pubJob, state: 'error', error: 'the server no longer knows this publish'}; break; }
      }
    }
  } finally { pubWatching = false; }
  if (pubJob.state === 'done') {
    const n = pubJob.result.published.length, bad = pubJob.result.failed.length, nd = (pubJob.result.deleted || []).length;
    toast(`Publish finished: ${n} video${n === 1 ? '' : 's'} on the cluster${nd ? `, ${nd} deleted` : ''}${bad ? `, ${bad} failed (click the indicator)` : ''}.`, 8000, !!bad);
  } else toast(`Publish stopped: ${pubJob.error}. Click the indicator at the top right for details.`, 15000, true);
  if (!$('home').hidden) showHome(false);
}
function showPubJob() {
  const j = pubJob;
  $('mPub').classList.add('on'); $('pubFoot').hidden = true; pubPlan = null;
  if (j.state === 'queued' || j.state === 'running') {
    const s = pubStep(j);
    $('pubBody').innerHTML = loading(`${s.long}…`, 'You can close this and keep annotating; the indicator at the top right ' +
      'shows the progress. Keep the server running until it is done.', s.pct);
    return;
  }
  j.seen = true; renderPubInd();
  if (j.state === 'error') { $('pubBody').innerHTML = `<p class="why">Publish stopped: ${esc(j.error)}</p>`; return; }
  const r = j.result;
  $('pubBody').innerHTML =
    `<p class="ok">${r.published.length} video${r.published.length === 1 ? '' : 's'} published.</p>` +
    (r.backup ? `<p class="muted small">DB backup on the cluster: <span class="mono">${esc(r.backup)}</span><br>and on this PC: <span class="mono">${esc(r.local_backup)}</span></p>` : '') +
    `<table class="pt">` + r.published.map(i => `<tr><td>${esc(i.video)}</td><td class="mono small">${esc(i.target)}</td>` +
      `<td class="chg">${Object.keys(i.changes).length ? 'DB labels: ' + pubLabels(i.changes) : ''}</td></tr>`).join('') +
    (r.deleted || []).map(i => `<tr><td>${esc(i.video)}</td><td class="small">deleted (${esc(i.reason)}): DB row and <span class="mono">${esc(i.file)}</span></td>` +
      `<td class="chg">${i.ann_backup ? `annotation folder moved to <span class="mono">${esc(i.ann_backup)}</span>` : ''}</td></tr>`).join('') +
    [...r.failed, ...r.skipped].map(i => `<tr><td>${esc(i.video)}</td><td class="why" colspan="2">${esc(i.why)}</td></tr>`).join('') + '</table>';
}
document.querySelectorAll('.pubind').forEach(b => b.addEventListener('click', showPubJob));
// a publish started earlier (another tab, or before a reload) shows up too
api('GET', '/api/publish/job').then(j => {
  if (j && (j.state === 'queued' || j.state === 'running')) { pubJob = {...j, seen: false}; watchPublish(); }
}).catch(() => {});

/* ---------------------------------------------------------------- deleting a video (corrupted, not egocentric) */
// Hidden at once and the next video opens; the next Publish removes its DB row (DB backed up first) and deletes
// the file from the cluster. Undo in the message, or "Keep it" in the Publish list, until then.
function openDelete() {
  if (!V) return;
  if (S.job) return toast('Wait for the running job to finish.');
  $('delName').textContent = VKEY;
  $('delWhat').textContent = 'It is hidden now and the next video opens. At the next Publish, its row is removed from ' +
    'maintenance_dataset.db (the DB is backed up first, as always) and the video file is deleted from the cluster for good' +
    (V.published_path ? `; its annotation folder (${V.published_path.replace(/\/annotations\.json$/, '')}) is moved to the backup folder` : '') +
    '. Until that Publish you can undo it.';
  $('delOther').value = '';
  document.querySelector('input[name=delR][value=corrupted]').checked = true;
  $('mDel').classList.add('on');
}
$('bDelV').addEventListener('click', openDelete);
$('delOther').addEventListener('focus', () => { document.querySelector('input[name=delR][value=other]').checked = true; });
$('bDelGo').addEventListener('click', async () => {
  if (!V) return;
  const r = document.querySelector('input[name=delR]:checked').value;
  const reason = r === 'other' ? ($('delOther').value.trim() || 'other') : r;
  const vid = V.id, key = VKEY, name = V.name, review = REVIEW;
  $('mDel').classList.remove('on');
  let res;
  try { res = await api('POST', `/api/v/${vid}/delete`, {reason}); } catch (e) { return fail(e); }
  const undo = async () => {
    try { await api('POST', `/api/v/${vid}/undelete`); } catch (e) { return toast(e.message, 8000, true); }
    location.hash = '#v=' + encodeURIComponent(key);
    setTimeout(() => toast(`${name} is back.`), 60);
  };
  if (review) await nextAnnotated(key, true);
  else {
    let n = null;
    try { n = (await api('GET', `/api/next?after=${encodeURIComponent(key)}`)).key; } catch (e) { /* home page then */ }
    location.hash = n ? '#v=' + encodeURIComponent(n) : '#';
  }
  setTimeout(() => toast(`Deleted ${name} (${reason}).` + (res.cluster ? ' It leaves the DB and the cluster at the next Publish.' : ''),
    12000, false, ['Undo', undo]), 60);
});

async function nextVideo() {
  if (!VKEY || S.job) return;
  if (REVIEW) return nextAnnotated(VKEY, false);
  let r;
  try { r = await api('GET', `/api/next?after=${encodeURIComponent(VKEY)}`); } catch (e) { return fail(e); }
  if (!r.key) return toast('Every other video in the folder is finished.', 5000);
  location.hash = '#v=' + encodeURIComponent(r.key);
}
$('bNextV').addEventListener('click', nextVideo);

function route() {
  const m = location.hash.match(/^#v=(.+)$/);
  if (m) return openVideo(decodeURIComponent(m[1]));
  const o = location.hash.match(/^#old=(\d+)$/);
  if (o) {
    // the viewer opens over the annotated list; the address goes back to the list so the same link works again
    history.replaceState(null, '', revFilter === 'all' ? '#annotated' : `#annotated=${revFilter}`);
    if (homeTab !== 'done' || $('home').hidden) { homeTab = 'done'; showHome(); }
    return openOld(+o[1]);
  }
  const a = location.hash.match(/^#annotated(?:=(\w+))?$/);
  homeTab = a ? 'done' : 'todo';
  if (a && a[1] && REV_FILTERS.some(x => x[0] === a[1])) revFilter = a[1];
  showHome();
}
window.addEventListener('hashchange', route);
route();
})();
