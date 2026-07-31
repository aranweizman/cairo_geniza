"""
Builds a self-contained HTML tool for OCR quality review.
Shows 50 randomly sampled fragments side-by-side: Princeton transcription vs OCR,
with aligned pairs colour-banded and inline character diff.
Tagging checkboxes map to the specific problems the MiDRASH/NLI team flagged.
"""
import json

DATA_FILE = "ocr_review_data.json"
OUT_FILE  = "ocr_quality_review.html"

with open(DATA_FILE, encoding="utf-8") as f:
    data = json.load(f)

DATA_JSON = json.dumps(data, ensure_ascii=False)

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>OCR Quality Review — 50 Geniza Fragments</title>
<style>
:root {
  --bg: #f7f4ef;
  --card: #fff;
  --border: #ddd8ce;
  --ink: #231f1a;
  --muted: #7a756b;
  --accent: #7c4a28;
  --good: #2e7d52;
  --good-bg: #e6f4ec;
  --bad: #b33a2a;
  --bad-bg: #fbe9e7;
  --warn: #9a6a10;
  --warn-bg: #fdf3dc;
  --del-bg: #fde8e5;
  --del-fg: #b33a2a;
  --ins-bg: #e4f5ea;
  --ins-fg: #1e7040;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--ink); }

/* ===== STICKY HEADER ===== */
.topbar {
  position: sticky; top: 0; z-index: 100;
  background: #fff; border-bottom: 1px solid var(--border);
  padding: 12px 20px; box-shadow: 0 1px 8px rgba(0,0,0,.05);
}
.topbar h1 { font-size: 16px; font-weight: 700; margin-bottom: 3px; }
.topbar .sub { font-size: 12px; color: var(--muted); margin-bottom: 10px; }
.toolbar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.toolbar button, .toolbar select {
  border: 1px solid var(--border); border-radius: 6px;
  padding: 5px 11px; font-size: 12px; cursor: pointer;
  background: #fff; color: var(--ink);
}
.toolbar button:hover { border-color: var(--accent); }
.toolbar button.active { background: var(--accent); color: #fff; border-color: var(--accent); }
#btnExportJson, #btnExportCsv {
  background: var(--accent); color: #fff; border-color: var(--accent); font-weight: 600;
}
.progress-wrap { margin-left: auto; display: flex; align-items: center; gap: 8px; font-size: 12px; color: var(--muted); }
.progress-bar { width: 130px; height: 7px; border-radius: 4px; background: var(--border); overflow: hidden; }
.progress-fill { height: 100%; background: var(--accent); width: 0%; transition: width .2s; }

/* ===== LEGEND ===== */
.legend {
  display: flex; gap: 16px; flex-wrap: wrap; font-size: 11px;
  color: var(--muted); padding: 8px 20px; border-bottom: 1px solid var(--border);
  background: #faf7f3;
}
.leg { padding: 1px 7px; border-radius: 4px; }

/* ===== MAIN ===== */
main { max-width: 1140px; margin: 0 auto; padding: 18px 20px 80px; }

/* ===== FRAGMENT CARDS ===== */
.fcard {
  background: var(--card); border: 1px solid var(--border);
  border-radius: 10px; margin-bottom: 14px; overflow: hidden;
}
.fcard-head {
  display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
  padding: 11px 14px; cursor: pointer; user-select: none;
  border-bottom: 1px solid transparent; transition: background .12s;
}
.fcard-head:hover { background: #faf7f2; }
.fcard.open .fcard-head { border-bottom-color: var(--border); background: #faf7f2; }
.fcard-num { font-size: 12px; color: var(--muted); min-width: 24px; }
.fcard-title { font-size: 14px; font-weight: 700; }
.badge { border-radius: 5px; padding: 2px 7px; font-size: 11px; font-weight: 600; }
.badge-coll { background: #ece5d7; color: #5c4825; }
.badge-type { background: #e8eaf6; color: #3537a0; }
.badge-src-dp { background: #e3f0fb; color: #1a5c8a; }
.badge-src-anc { background: #f3e5f7; color: #6e2a8c; }
.badge-pairs { background: #f0f0f0; color: #555; }
.badge-tagged { background: var(--good-bg); color: var(--good); }
.badge-quality-good { background: var(--good-bg); color: var(--good); }
.badge-quality-ok { background: var(--warn-bg); color: var(--warn); }
.badge-quality-poor { background: var(--bad-bg); color: var(--bad); }
.caret { margin-left: auto; font-size: 12px; color: var(--muted); }
.fcard-body { display: none; padding: 0; }
.fcard.open .fcard-body { display: block; }

/* ===== PAIR TABLE ===== */
.pair-table {
  width: 100%; border-collapse: collapse;
  font-size: 15px; line-height: 1.75;
}
.pair-table colgroup col:first-child { width: 44px; }
.pair-table colgroup col:nth-child(2),
.pair-table colgroup col:nth-child(3) { width: 48%; }
.pair-table thead th {
  font-size: 11px; font-weight: 700; text-transform: uppercase;
  letter-spacing: .04em; color: var(--muted);
  padding: 7px 12px; border-bottom: 1px solid var(--border);
  text-align: right;
}
.pair-table thead th:first-child { text-align: center; }
.pair-table td {
  padding: 5px 12px; vertical-align: top;
  border-bottom: 1px solid rgba(0,0,0,.04);
  direction: rtl; text-align: right; unicode-bidi: plaintext;
  word-break: break-word;
}
.pair-table td.idx-col { direction: ltr; text-align: center; font-size: 10px; color: var(--muted); vertical-align: middle; }
.pair-table .cer-badge { font-size: 10px; display: block; color: var(--muted); margin-top: 2px; }
del.dd { color: var(--del-fg); background: var(--del-bg); text-decoration: line-through; border-radius: 2px; padding: 0 1px; }
ins.di { color: var(--ins-fg); background: var(--ins-bg); text-decoration: none; border-radius: 2px; padding: 0 1px; }
.show-more { text-align: center; padding: 8px; }
.show-more button { font-size: 12px; color: var(--accent); background: none; border: none; cursor: pointer; text-decoration: underline; }

/* ===== TAGGING SECTION ===== */
.tag-section {
  padding: 12px 14px 14px;
  border-top: 1px dashed var(--border);
  background: #faf8f4;
}
.tag-section h4 { font-size: 12px; color: var(--muted); margin-bottom: 10px; text-transform: uppercase; letter-spacing: .04em; }
.tag-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 8px 20px; margin-bottom: 12px; }
.tag-item { display: flex; align-items: flex-start; gap: 8px; cursor: pointer; font-size: 13px; }
.tag-item input[type=checkbox] { margin-top: 2px; flex: 0 0 15px; cursor: pointer; accent-color: var(--accent); }
.tag-item .tag-label { }
.tag-item .tag-sub { font-size: 11px; color: var(--muted); display: block; }

.quality-row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-bottom: 10px; }
.quality-row .ql { font-size: 12px; color: var(--muted); margin-right: 4px; }
.qbtn {
  border-radius: 6px; padding: 4px 12px; font-size: 12px; cursor: pointer;
  border: 1px solid var(--border); background: #fff; color: var(--ink);
}
.qbtn:hover { border-color: var(--accent); }
.qbtn.sel-good { background: var(--good-bg); color: var(--good); border-color: var(--good); }
.qbtn.sel-ok   { background: var(--warn-bg); color: var(--warn); border-color: var(--warn); }
.qbtn.sel-poor { background: var(--bad-bg);  color: var(--bad);  border-color: var(--bad); }

.note-row input {
  width: 100%; border: 1px solid var(--border); border-radius: 6px;
  padding: 6px 10px; font-size: 12px; font-family: inherit;
}

/* ===== FOOTER ===== */
footer.summary {
  position: fixed; bottom: 0; left: 0; right: 0;
  background: #fff; border-top: 1px solid var(--border);
  padding: 7px 20px; font-size: 12px; color: var(--muted);
  display: flex; gap: 20px; flex-wrap: wrap; align-items: center;
  box-shadow: 0 -2px 8px rgba(0,0,0,.04);
}
footer.summary b { color: var(--ink); }
.hidden { display: none !important; }
</style>
</head>
<body>

<div class="topbar">
  <h1>Geniza OCR Quality Review</h1>
  <div class="sub">50 fragments · Princeton transcription (reference) vs NLI/MiDRaSH OCR output · aligned line-pairs shown with colour bands and inline character diff</div>
  <div class="toolbar">
    <button class="filt active" data-filter="all">All (50)</button>
    <button class="filt" data-filter="unreviewed">Unreviewed</button>
    <button class="filt" data-filter="reviewed">Reviewed</button>
    <button class="filt" data-filter="poor">Flagged poor</button>
    <select id="collFilter">
      <option value="">Any collection</option>
      <option value="Taylor-Schechter">Taylor-Schechter</option>
      <option value="ENA">ENA</option>
      <option value="other">Other</option>
    </select>
    <button id="btnExpandAll">Expand all</button>
    <button id="btnCollapseAll">Collapse all</button>
    <button id="btnExportJson">&#11015; Export (JSON)</button>
    <button id="btnExportCsv">&#11015; Export (CSV)</button>
    <div class="progress-wrap">
      <span id="progressLabel">0 / 50 reviewed</span>
      <div class="progress-bar"><div class="progress-fill" id="progressFill"></div></div>
    </div>
  </div>
</div>

<div class="legend">
  <span class="leg" style="background:var(--del-bg);color:var(--del-fg)">red strike = in reference, OCR missed it</span>
  <span class="leg" style="background:var(--ins-bg);color:var(--ins-fg)">green = OCR output not in reference</span>
  <span style="font-style:italic">plain = matching text between reference and OCR</span>
  <span>· Each colour band = one aligned pair</span>
  <span>· CER shown per pair (0 = perfect, 1 = completely wrong)</span>
</div>

<main id="main"></main>
<footer class="summary" id="summaryBar"></footer>

<script id="FDATA" type="application/json">__DATA__</script>
<script>
const FRAGS = JSON.parse(document.getElementById('FDATA').textContent);
const STORAGE_KEY = 'geniza_ocr_review_v1';
const MAX_VISIBLE = 20;

// 10 soft rotating pair colours
const PALETTE_BG = [
  '#FEF3E8','#E8F5EE','#E8F0FE','#F5E8FE','#FEFBE8',
  '#E8FEFE','#FEE8EE','#ECE8FE','#F0FEE8','#FEF0E8'
];
const PALETTE_LEFT = [
  '#C45E1A','#1A7A46','#1A4DC4','#7A1AC4','#B89A10',
  '#0F7A7A','#C41A3D','#3D1AC4','#4A7A1A','#C46A1A'
];

const OCR_ISSUES = [
  { id:'seg',     label:'Segmentation errors',      sub:'Text blocks split or merged incorrectly, wrong line breaks' },
  { id:'char',    label:'Character recognition errors', sub:'Wrong letters / characters in OCR output (CER issues)' },
  { id:'order',   label:'Wrong reading order',       sub:'Left column read before right column (RTL layout error)' },
  { id:'vert',    label:'Vertical text missing',     sub:'Marginal or rotated text (90°/diagonal) absent from OCR' },
  { id:'regions', label:'Missing text regions',      sub:'Parallel columns (3–4 columns) — only outer ones captured' },
  { id:'arabic',  label:'Arabic script problems',    sub:'Arabic-script passages poorly or incorrectly recognised' },
];

let tags = {};
try { const s = localStorage.getItem(STORAGE_KEY); if (s) tags = JSON.parse(s); } catch(e) {}
function save() { try { localStorage.setItem(STORAGE_KEY, JSON.stringify(tags)); } catch(e) {} }

function getTag(fid) {
  return tags[fid] || { quality: null, issues: {}, note: '' };
}
function setTag(fid, patch) {
  tags[fid] = Object.assign(getTag(fid), patch);
  save();
  renderProgress();
}

// ---- char-level LCS diff ----
function diffChars(a, b) {
  const n = a.length, m = b.length;
  if (n === 0 && m === 0) return { refOps:[], ocrOps:[] };
  const LIMIT = 400;
  if (n > LIMIT || m > LIMIT) {
    // for very long strings just show plain (no diff to avoid freeze)
    return {
      refOps: Array.from(a, c => ({t:'eq',c})),
      ocrOps: Array.from(b, c => ({t:'eq',c}))
    };
  }
  const dp = [];
  for (let i = 0; i <= n; i++) { dp.push(new Uint16Array(m + 1)); }
  for (let i = n-1; i >= 0; i--)
    for (let j = m-1; j >= 0; j--)
      dp[i][j] = a[i]===b[j] ? dp[i+1][j+1]+1 : Math.max(dp[i+1][j], dp[i][j+1]);
  const ro=[], oo=[]; let i=0, j=0;
  while (i<n && j<m) {
    if (a[i]===b[j]) { ro.push({t:'eq',c:a[i]}); oo.push({t:'eq',c:b[j]}); i++; j++; }
    else if (dp[i+1][j] >= dp[i][j+1]) { ro.push({t:'del',c:a[i]}); i++; }
    else { oo.push({t:'ins',c:b[j]}); j++; }
  }
  while (i<n) { ro.push({t:'del',c:a[i++]}); }
  while (j<m) { oo.push({t:'ins',c:b[j++]}); }
  return { refOps:ro, ocrOps:oo };
}

function opsHtml(ops) {
  let out='', i=0;
  while (i<ops.length) {
    const t=ops[i].t; let run='';
    while (i<ops.length && ops[i].t===t) run += ops[i++].c;
    const e = run.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
    if (t==='eq')  out += e;
    else if (t==='del') out += `<del class="dd">${e}</del>`;
    else            out += `<ins class="di">${e}</ins>`;
  }
  return out;
}

function cerClass(cer) {
  const v = parseFloat(cer);
  if (v < 0.2) return 'color:var(--good)';
  if (v < 0.5) return 'color:var(--warn)';
  return 'color:var(--bad)';
}

function buildCard(frag, fi) {
  const t = getTag(frag.fragment_id);

  // --- pair rows ---
  const pairRowsHtml = frag.pairs.map((p, pi) => {
    const bg = PALETTE_BG[pi % PALETTE_BG.length];
    const border = PALETTE_LEFT[pi % PALETTE_LEFT.length];
    const {refOps, ocrOps} = diffChars(p.ref, p.ocr);
    const hidden = pi >= MAX_VISIBLE ? 'class="extra-row hidden"' : '';
    return `<tr style="background:${bg}; border-left: 3px solid ${border}" ${hidden}>
      <td class="idx-col">${pi+1}</td>
      <td>${opsHtml(refOps)}<span class="cer-badge" style="${cerClass(p.cer)}">CER ${p.cer}</span></td>
      <td>${opsHtml(ocrOps)}</td>
    </tr>`;
  }).join('');

  const extraCount = Math.max(0, frag.pairs.length - MAX_VISIBLE);
  const showMoreHtml = extraCount > 0
    ? `<tr class="show-more-row hidden"><td colspan="3" class="show-more">
        <button onclick="showAll(this, '${frag.fragment_id}')">Show ${extraCount} more pairs</button>
       </td></tr>`
    : '';
  const showMoreBtn = extraCount > 0
    ? `<tr class="show-more-trigger"><td colspan="3" class="show-more">
        <button onclick="showAll(this, '${frag.fragment_id}')">&#9660; Show ${extraCount} more pairs</button>
       </td></tr>`
    : '';

  // --- issue checkboxes ---
  const checksHtml = OCR_ISSUES.map(issue => {
    const chk = (t.issues && t.issues[issue.id]) ? 'checked' : '';
    return `<label class="tag-item">
      <input type="checkbox" ${chk} data-fid="${frag.fragment_id}" data-issue="${issue.id}">
      <span><span class="tag-label">${issue.label}</span><span class="tag-sub">${issue.sub}</span></span>
    </label>`;
  }).join('');

  // --- quality buttons ---
  const quals = [{v:'good',l:'Good OCR'},{v:'ok',l:'Acceptable'},{v:'poor',l:'Poor OCR'}];
  const qualHtml = quals.map(q =>
    `<button class="qbtn ${t.quality===q.v ? 'sel-'+q.v : ''}" data-fid="${frag.fragment_id}" data-qual="${q.v}">${q.l}</button>`
  ).join('');

  // badge for quality if already set
  const qualBadge = t.quality
    ? `<span class="badge badge-quality-${t.quality}">${t.quality}</span>`
    : '';
  const taggedBadge = (t.quality || Object.values(t.issues||{}).some(Boolean))
    ? `<span class="badge badge-tagged">reviewed</span>` : '';

  const srcBadge = frag.source === 'anchor_rescue'
    ? `<span class="badge badge-src-anc">anchor_rescue</span>`
    : `<span class="badge badge-src-dp">dp_aligned</span>`;

  return `
  <div class="fcard" id="fc-${fi}" data-fid="${frag.fragment_id}" data-collection="${frag.collection}">
    <div class="fcard-head" onclick="toggleCard(${fi})">
      <span class="fcard-num">${fi+1}</span>
      <span class="fcard-title">${frag.fragment_id}</span>
      <span class="badge badge-coll">${frag.collection}</span>
      <span class="badge badge-type">${frag.doc_type||'—'}</span>
      ${srcBadge}
      <span class="badge badge-pairs">${frag.npairs} pairs</span>
      ${taggedBadge}
      ${qualBadge}
      <span class="caret" id="caret-${fi}">▼</span>
    </div>
    <div class="fcard-body">
      <table class="pair-table">
        <colgroup><col><col><col></colgroup>
        <thead>
          <tr>
            <th>#</th>
            <th>Princeton reference (ground truth) ←</th>
            <th>NLI / MiDRaSH OCR output ←</th>
          </tr>
        </thead>
        <tbody id="tbody-${fi}">
          ${pairRowsHtml}
          ${showMoreBtn}
        </tbody>
      </table>
      <div class="tag-section">
        <h4>Tag OCR problems observed in this fragment</h4>
        <div class="tag-grid">${checksHtml}</div>
        <div class="quality-row">
          <span class="ql">Overall OCR quality:</span>
          ${qualHtml}
        </div>
        <div class="note-row">
          <input type="text" placeholder="Optional notes (e.g. specific line issue, Arabic content, etc.)" value="${(t.note||'').replace(/"/g,'&quot;')}" data-fid="${frag.fragment_id}" data-note>
        </div>
      </div>
    </div>
  </div>`;
}

function showAll(btn, fid) {
  const card = document.querySelector(`[data-fid="${fid}"]`);
  card.querySelectorAll('.extra-row').forEach(r => r.classList.remove('hidden'));
  btn.closest('tr').remove();
}

function toggleCard(fi) {
  const c = document.getElementById('fc-' + fi);
  const caret = document.getElementById('caret-' + fi);
  c.classList.toggle('open');
  caret.textContent = c.classList.contains('open') ? '▲' : '▼';
}

function render() {
  document.getElementById('main').innerHTML = FRAGS.map(buildCard).join('');
  attachHandlers();
  renderProgress();
  renderSummary();
  // open first card
  toggleCard(0);
}

function attachHandlers() {
  // checkboxes
  document.querySelectorAll('input[type=checkbox][data-issue]').forEach(cb => {
    cb.addEventListener('change', () => {
      const fid = cb.dataset.fid, issue = cb.dataset.issue;
      const t = getTag(fid);
      if (!t.issues) t.issues = {};
      t.issues[issue] = cb.checked;
      setTag(fid, { issues: t.issues });
      syncCardBadges(fid);
    });
  });
  // quality buttons
  document.querySelectorAll('.qbtn').forEach(btn => {
    btn.addEventListener('click', () => {
      const fid = btn.dataset.fid, q = btn.dataset.qual;
      const cur = getTag(fid).quality;
      setTag(fid, { quality: cur === q ? null : q });
      // update button states
      const card = document.querySelector(`.fcard[data-fid="${fid}"]`);
      card.querySelectorAll('.qbtn').forEach(b => {
        b.className = 'qbtn' + (tags[fid]&&tags[fid].quality===b.dataset.qual ? ' sel-'+b.dataset.qual : '');
      });
      syncCardBadges(fid);
    });
  });
  // notes
  document.querySelectorAll('input[data-note]').forEach(inp => {
    inp.addEventListener('input', () => setTag(inp.dataset.fid, { note: inp.value }));
  });
}

function syncCardBadges(fid) {
  const card = document.querySelector(`.fcard[data-fid="${fid}"]`);
  const t = getTag(fid);
  const head = card.querySelector('.fcard-head');
  // remove old dynamic badges
  head.querySelectorAll('.badge-tagged,.badge-quality-good,.badge-quality-ok,.badge-quality-poor').forEach(b=>b.remove());
  if (t.quality) {
    const qb = document.createElement('span');
    qb.className = `badge badge-quality-${t.quality}`;
    qb.textContent = t.quality;
    head.querySelector('.caret').before(qb);
  }
  if (t.quality || Object.values(t.issues||{}).some(Boolean)) {
    const tb = document.createElement('span');
    tb.className = 'badge badge-tagged';
    tb.textContent = 'reviewed';
    head.querySelector('.caret').before(tb);
  }
  renderProgress();
  renderSummary();
  applyFilter();
}

let currentFilter = 'all';
function applyFilter() {
  const coll = document.getElementById('collFilter').value;
  document.querySelectorAll('.fcard').forEach(card => {
    const fid = card.dataset.fid;
    const t = getTag(fid);
    const reviewed = !!(t.quality || Object.values(t.issues||{}).some(Boolean));
    let show = true;
    if (currentFilter === 'unreviewed') show = !reviewed;
    else if (currentFilter === 'reviewed') show = reviewed;
    else if (currentFilter === 'poor') show = t.quality === 'poor';
    if (show && coll) show = card.dataset.collection === coll;
    card.classList.toggle('hidden', !show);
  });
}

document.querySelectorAll('.filt').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.filt').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    currentFilter = btn.dataset.filter;
    applyFilter();
  });
});
document.getElementById('collFilter').addEventListener('change', applyFilter);
document.getElementById('btnExpandAll').addEventListener('click', () => {
  FRAGS.forEach((_, i) => {
    const c = document.getElementById('fc-' + i);
    if (!c.classList.contains('open')) toggleCard(i);
  });
});
document.getElementById('btnCollapseAll').addEventListener('click', () => {
  FRAGS.forEach((_, i) => {
    const c = document.getElementById('fc-' + i);
    if (c.classList.contains('open')) toggleCard(i);
  });
});

function renderProgress() {
  let rev = 0;
  FRAGS.forEach(f => {
    const t = getTag(f.fragment_id);
    if (t.quality || Object.values(t.issues||{}).some(Boolean)) rev++;
  });
  document.getElementById('progressLabel').textContent = `${rev} / ${FRAGS.length} reviewed`;
  document.getElementById('progressFill').style.width = (rev / FRAGS.length * 100) + '%';
}

function renderSummary() {
  const counts = { good:0, ok:0, poor:0 };
  const issueCounts = {};
  OCR_ISSUES.forEach(i => issueCounts[i.id] = 0);
  FRAGS.forEach(f => {
    const t = getTag(f.fragment_id);
    if (t.quality) counts[t.quality] = (counts[t.quality]||0) + 1;
    OCR_ISSUES.forEach(i => { if (t.issues && t.issues[i.id]) issueCounts[i.id]++; });
  });
  const top = OCR_ISSUES
    .map(i => ({ label: i.label, n: issueCounts[i.id] }))
    .filter(x => x.n > 0)
    .sort((a,b) => b.n - a.n)
    .slice(0,3)
    .map(x => `${x.label}: <b>${x.n}</b>`)
    .join(' · ');
  document.getElementById('summaryBar').innerHTML =
    `<span>Quality: <b style="color:var(--good)">${counts.good||0} good</b> · <b style="color:var(--warn)">${counts.ok||0} ok</b> · <b style="color:var(--bad)">${counts.poor||0} poor</b></span>` +
    (top ? `<span>Top issues: ${top}</span>` : '') ;
}

function downloadBlob(filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = Object.assign(document.createElement('a'), { href: url, download: filename });
  document.body.appendChild(a); a.click();
  document.body.removeChild(a); URL.revokeObjectURL(url);
}

document.getElementById('btnExportJson').addEventListener('click', () => {
  const out = FRAGS.map(f => ({
    fragment_id: f.fragment_id, collection: f.collection, doc_type: f.doc_type,
    source: f.source, npairs: f.npairs,
    review: getTag(f.fragment_id)
  }));
  downloadBlob('ocr_review_tags.json', JSON.stringify(out, null, 2), 'application/json');
});

document.getElementById('btnExportCsv').addEventListener('click', () => {
  const cols = ['fragment_id','collection','doc_type','source','npairs','quality',
    ...OCR_ISSUES.map(i=>i.id), 'note'];
  const esc = v => '"' + String(v==null?'':v).replace(/"/g,'""') + '"';
  const lines = [cols.join(',')];
  FRAGS.forEach(f => {
    const t = getTag(f.fragment_id);
    lines.push([
      f.fragment_id, f.collection, f.doc_type, f.source, f.npairs,
      t.quality||'',
      ...OCR_ISSUES.map(i => (t.issues&&t.issues[i.id]) ? 1 : 0),
      t.note||''
    ].map(esc).join(','));
  });
  downloadBlob('ocr_review_tags.csv', '﻿' + lines.join('\n'), 'text/csv;charset=utf-8');
});

render();
</script>
</body>
</html>
""".replace("__DATA__", DATA_JSON)

with open(OUT_FILE, "w", encoding="utf-8") as f:
    f.write(HTML)

import os
print(f"wrote {OUT_FILE}  ({os.path.getsize(OUT_FILE)//1024} KB)")
