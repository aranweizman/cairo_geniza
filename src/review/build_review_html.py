"""
Builds a single self-contained HTML review tool for manually QA-ing the
aligned OCR/Princeton-reference line pairs. Reads review_sample.csv
(100 rows, 96 distinct fragments, stratified across source x confidence)
and embeds it as JSON inside the page. All diffing and tagging logic runs
client-side in vanilla JS -- no external dependencies, no network calls,
works by just opening the file in a browser.
"""
import csv
import json

SRC = "review_sample.csv"
OUT = "alignment_review.html"

rows = []
with open(SRC, encoding="utf-8-sig", newline="") as f:
    for i, r in enumerate(csv.DictReader(f)):
        rows.append({
            "idx": i,
            "fragment_id": r["fragment_id"],
            "shelfmark": r["shelfmark"],
            "collection": r["collection"],
            "doc_type": r["doc_type"],
            "line_id": r["line_id"],
            "source": r["source"],
            "confidence": r["alignment_confidence"],
            "cer": r["line_cer"],
            "split": r["split"],
            "ocr_line": r["ocr_line"],
            "ref_line": r["ref_line"],
        })

DATA_JSON = json.dumps(rows, ensure_ascii=False)

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Geniza OCR Alignment Review — 100 samples / __NFRAG__ fragments</title>
<style>
  :root {
    --bg: #faf8f4;
    --card-bg: #ffffff;
    --border: #e0dcd3;
    --ink: #2b2620;
    --muted: #8a8275;
    --accent: #8c5a3c;
    --good: #3f8f5f;
    --good-bg: #e7f5ec;
    --bad: #c0392b;
    --bad-bg: #fbeae8;
    --warn: #b7791f;
    --warn-bg: #fdf3df;
    --del: #c0392b;
    --del-bg: #fbe3e0;
    --ins: #1f7a4d;
    --ins-bg: #e2f4ea;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
    background: var(--bg);
    color: var(--ink);
  }
  header {
    position: sticky; top: 0; z-index: 50;
    background: #fff;
    border-bottom: 1px solid var(--border);
    padding: 14px 20px;
    box-shadow: 0 1px 6px rgba(0,0,0,0.04);
  }
  header h1 { margin: 0 0 4px; font-size: 18px; }
  header .sub { color: var(--muted); font-size: 13px; }
  .toolbar {
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
    margin-top: 10px;
  }
  .toolbar button, .toolbar select {
    border: 1px solid var(--border);
    background: #fff;
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 13px;
    cursor: pointer;
    color: var(--ink);
  }
  .toolbar button.active { background: var(--accent); color: #fff; border-color: var(--accent); }
  .toolbar button:hover { border-color: var(--accent); }
  #exportBtn { background: var(--accent); color: #fff; border-color: var(--accent); font-weight: 600; }
  .progress-wrap {
    margin-left: auto;
    display: flex; align-items: center; gap: 8px;
    font-size: 13px; color: var(--muted);
  }
  .progress-bar {
    width: 140px; height: 8px; border-radius: 4px;
    background: var(--border); overflow: hidden;
  }
  .progress-fill { height: 100%; background: var(--accent); width: 0%; transition: width .2s; }

  main { max-width: 920px; margin: 0 auto; padding: 18px 20px 80px; }

  .card {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 10px;
    margin-bottom: 16px;
    padding: 14px 16px;
  }
  .card.tagged { border-color: #d8cdbb; }
  .card-head {
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
    margin-bottom: 10px; font-size: 12px;
  }
  .badge {
    border-radius: 5px; padding: 2px 8px; font-weight: 600;
    background: #f1ede4; color: var(--muted);
  }
  .badge.frag { color: var(--ink); background: #ece4d6; }
  .badge.conf-high { background: var(--good-bg); color: var(--good); }
  .badge.conf-medium { background: var(--warn-bg); color: var(--warn); }
  .badge.conf-low { background: var(--bad-bg); color: var(--bad); }
  .badge.src-dp_aligned { background: #e6eef7; color: #2c5d8a; }
  .badge.src-anchor_rescue { background: #f3e6f7; color: #7a3d8c; }
  .idxnum { color: var(--muted); font-size: 12px; margin-right: 4px; }

  .lines { font-size: 17px; line-height: 1.9; }
  .line-row { display: flex; gap: 10px; margin: 4px 0; align-items: baseline; }
  .line-label {
    flex: 0 0 78px; font-size: 11px; color: var(--muted);
    text-transform: uppercase; letter-spacing: .03em; padding-top: 4px;
  }
  .line-text { direction: rtl; text-align: right; flex: 1; unicode-bidi: plaintext; word-break: break-word; }
  .line-text.ocr { color: #444; }
  del.diffdel { color: var(--del); background: var(--del-bg); text-decoration: line-through; border-radius: 3px; padding: 0 1px; }
  ins.diffins { color: var(--ins); background: var(--ins-bg); text-decoration: none; border-radius: 3px; padding: 0 1px; }

  .tagrow {
    display: flex; flex-wrap: wrap; gap: 14px;
    margin-top: 12px; padding-top: 10px; border-top: 1px dashed var(--border);
    font-size: 13px;
  }
  .taggroup { display: flex; align-items: center; gap: 6px; }
  .taggroup .gl { color: var(--muted); margin-right: 2px; }
  .tagbtn {
    border: 1px solid var(--border); background: #fff; border-radius: 6px;
    padding: 4px 10px; cursor: pointer; font-size: 12px; color: var(--ink);
  }
  .tagbtn:hover { border-color: var(--accent); }
  .tagbtn.sel-correct { background: var(--good-bg); color: var(--good); border-color: var(--good); }
  .tagbtn.sel-incorrect { background: var(--bad-bg); color: var(--bad); border-color: var(--bad); }
  .tagbtn.sel-unsure { background: var(--warn-bg); color: var(--warn); border-color: var(--warn); }
  .tagbtn.sel-good { background: var(--good-bg); color: var(--good); border-color: var(--good); }
  .tagbtn.sel-poor { background: var(--bad-bg); color: var(--bad); border-color: var(--bad); }
  .note-input {
    flex: 1 1 100%;
    margin-top: 8px;
    border: 1px solid var(--border); border-radius: 6px;
    padding: 5px 8px; font-size: 12px; font-family: inherit;
  }

  .legend {
    font-size: 12px; color: var(--muted); display: flex; gap: 16px; flex-wrap: wrap;
    margin-top: 8px;
  }
  .legend span.lg { padding: 1px 6px; border-radius: 4px; }

  footer.summary {
    position: fixed; bottom: 0; left: 0; right: 0;
    background: #fff; border-top: 1px solid var(--border);
    padding: 8px 20px; font-size: 12px; color: var(--muted);
    display: flex; gap: 18px; flex-wrap: wrap; align-items: center;
    box-shadow: 0 -2px 8px rgba(0,0,0,0.04);
  }
  footer.summary b { color: var(--ink); }
  .hidden { display: none !important; }
</style>
</head>
<body>

<header>
  <h1>Geniza OCR &harr; Princeton Alignment Review</h1>
  <div class="sub">100 sampled line-pairs across __NFRAG__ distinct fragments &middot; stratified by source (dp_aligned / anchor_rescue) &times; confidence (high/medium/low) &middot; review and tag each pair below</div>
  <div class="toolbar">
    <button data-filter="all" class="filt active">All (100)</button>
    <button data-filter="untagged" class="filt">Untagged</button>
    <button data-filter="tagged" class="filt">Tagged</button>
    <button data-filter="incorrect" class="filt">Flagged incorrect</button>
    <select id="srcFilter">
      <option value="">Any source</option>
      <option value="dp_aligned">dp_aligned only</option>
      <option value="anchor_rescue">anchor_rescue only</option>
    </select>
    <select id="confFilter">
      <option value="">Any confidence</option>
      <option value="high">high</option>
      <option value="medium">medium</option>
      <option value="low">low</option>
    </select>
    <button id="exportBtn">&#11015; Export tags (JSON)</button>
    <button id="exportCsvBtn">&#11015; Export tags (CSV)</button>
    <div class="progress-wrap">
      <span id="progressLabel">0 / 100 tagged</span>
      <div class="progress-bar"><div class="progress-fill" id="progressFill"></div></div>
    </div>
  </div>
  <div class="legend">
    <span class="lg" style="background:var(--del-bg);color:var(--del)">red strike = in reference, missing from OCR</span>
    <span class="lg" style="background:var(--ins-bg);color:var(--ins)">green = in OCR, not in reference (OCR-added)</span>
    <span class="lg">plain text = matches between OCR and reference</span>
  </div>
</header>

<main id="cards"></main>

<footer class="summary" id="summaryBar"></footer>

<script id="rowdata" type="application/json">__DATA__</script>
<script>
const ROWS = JSON.parse(document.getElementById('rowdata').textContent);
const STORAGE_KEY = 'geniza_alignment_tags_v1';

let tags = {};
try {
  const saved = localStorage.getItem(STORAGE_KEY);
  if (saved) tags = JSON.parse(saved);
} catch (e) { /* localStorage unavailable (e.g. some file:// contexts) -- fine, export still works */ }

function saveTags() {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(tags)); } catch (e) {}
}

function getTag(idx) {
  return tags[idx] || { alignment: null, ocrQuality: null, note: '' };
}
function setTag(idx, patch) {
  tags[idx] = Object.assign(getTag(idx), patch);
  saveTags();
  renderSummary();
}

// ---- character-level diff (simple LCS-based) ----
function diffChars(a, b) {
  const n = a.length, m = b.length;
  const dp = new Array(n + 1);
  for (let i = 0; i <= n; i++) dp[i] = new Uint16Array(m + 1);
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      dp[i][j] = a[i] === b[j] ? dp[i+1][j+1] + 1 : Math.max(dp[i+1][j], dp[i][j+1]);
    }
  }
  const refOps = [], ocrOps = [];
  let i = 0, j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) {
      refOps.push({t:'eq', c:a[i]}); ocrOps.push({t:'eq', c:b[j]});
      i++; j++;
    } else if (dp[i+1][j] >= dp[i][j+1]) {
      refOps.push({t:'del', c:a[i]}); i++;
    } else {
      ocrOps.push({t:'ins', c:b[j]}); j++;
    }
  }
  while (i < n) { refOps.push({t:'del', c:a[i]}); i++; }
  while (j < m) { ocrOps.push({t:'ins', c:b[j]}); j++; }
  return { refOps, ocrOps };
}

function opsToHtml(ops, kind) {
  // collapse consecutive same-type ops into runs for cleaner markup
  let out = '', i = 0;
  while (i < ops.length) {
    const t = ops[i].t;
    let run = '';
    while (i < ops.length && ops[i].t === t) { run += ops[i].c; i++; }
    const esc = run.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
    if (t === 'eq') out += esc;
    else if (t === 'del') out += `<del class="diffdel">${esc}</del>`;
    else if (t === 'ins') out += `<ins class="diffins">${esc}</ins>`;
    out += '‎'; // mark to keep RTL ordering stable across runs
  }
  return out;
}

function confBadgeClass(c) { return 'badge conf-' + c; }
function srcBadgeClass(s) { return 'badge src-' + s; }

function cardHtml(row) {
  const { refOps, ocrOps } = diffChars(row.ref_line, row.ocr_line);
  const refHtml = opsToHtml(refOps, 'ref');
  const ocrHtml = opsToHtml(ocrOps, 'ocr');
  return `
  <div class="card" data-idx="${row.idx}" data-source="${row.source}" data-conf="${row.confidence}">
    <div class="card-head">
      <span class="idxnum">#${row.idx + 1}</span>
      <span class="badge frag">${row.fragment_id}</span>
      <span class="${srcBadgeClass(row.source)}">${row.source}</span>
      <span class="${confBadgeClass(row.confidence)}">${row.confidence} conf</span>
      <span class="badge">CER ${row.cer}</span>
      <span class="badge">${row.doc_type || 'unknown type'}</span>
      <span class="badge">${row.collection}</span>
      <span class="badge">split: ${row.split}</span>
      <span class="badge">line_id: ${row.line_id}</span>
    </div>
    <div class="lines">
      <div class="line-row"><div class="line-label">Reference</div><div class="line-text ref">${refHtml}</div></div>
      <div class="line-row"><div class="line-label">OCR</div><div class="line-text ocr">${ocrHtml}</div></div>
    </div>
    <div class="tagrow">
      <div class="taggroup">
        <span class="gl">Alignment:</span>
        <button class="tagbtn" data-group="alignment" data-val="correct">&check; correct</button>
        <button class="tagbtn" data-group="alignment" data-val="incorrect">&cross; misaligned</button>
        <button class="tagbtn" data-group="alignment" data-val="unsure">? unsure</button>
      </div>
      <div class="taggroup">
        <span class="gl">OCR quality:</span>
        <button class="tagbtn" data-group="ocrQuality" data-val="good">good</button>
        <button class="tagbtn" data-group="ocrQuality" data-val="poor">poor</button>
      </div>
      <input class="note-input" type="text" placeholder="optional note..." data-note="${row.idx}">
    </div>
  </div>`;
}

function render() {
  const cardsEl = document.getElementById('cards');
  cardsEl.innerHTML = ROWS.map(cardHtml).join('');
  ROWS.forEach(row => syncCardUI(row.idx));
  attachHandlers();
  renderSummary();
}

function syncCardUI(idx) {
  const card = document.querySelector(`.card[data-idx="${idx}"]`);
  if (!card) return;
  const t = getTag(idx);
  card.querySelectorAll('.tagbtn').forEach(btn => {
    const grp = btn.dataset.group, val = btn.dataset.val;
    btn.classList.toggle('sel-' + val, t[grp] === val);
  });
  const noteInput = card.querySelector('.note-input');
  if (noteInput) noteInput.value = t.note || '';
  card.classList.toggle('tagged', !!(t.alignment || t.ocrQuality));
}

function attachHandlers() {
  document.querySelectorAll('.tagbtn').forEach(btn => {
    btn.addEventListener('click', () => {
      const card = btn.closest('.card');
      const idx = card.dataset.idx;
      const grp = btn.dataset.group, val = btn.dataset.val;
      const current = getTag(idx);
      const next = current[grp] === val ? null : val; // click again to clear
      setTag(idx, { [grp]: next });
      syncCardUI(idx);
      applyFilter();
    });
  });
  document.querySelectorAll('.note-input').forEach(inp => {
    inp.addEventListener('input', () => setTag(inp.dataset.note, { note: inp.value }));
  });
}

let currentFilter = 'all';
function applyFilter() {
  const srcVal = document.getElementById('srcFilter').value;
  const confVal = document.getElementById('confFilter').value;
  document.querySelectorAll('.card').forEach(card => {
    const idx = card.dataset.idx;
    const t = getTag(idx);
    let show = true;
    if (currentFilter === 'untagged') show = !(t.alignment || t.ocrQuality);
    else if (currentFilter === 'tagged') show = !!(t.alignment || t.ocrQuality);
    else if (currentFilter === 'incorrect') show = t.alignment === 'incorrect';
    if (show && srcVal) show = card.dataset.source === srcVal;
    if (show && confVal) show = card.dataset.conf === confVal;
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
document.getElementById('srcFilter').addEventListener('change', applyFilter);
document.getElementById('confFilter').addEventListener('change', applyFilter);

function renderSummary() {
  let taggedCount = 0, correct = 0, incorrect = 0, unsure = 0, good = 0, poor = 0;
  ROWS.forEach(row => {
    const t = getTag(row.idx);
    if (t.alignment || t.ocrQuality) taggedCount++;
    if (t.alignment === 'correct') correct++;
    if (t.alignment === 'incorrect') incorrect++;
    if (t.alignment === 'unsure') unsure++;
    if (t.ocrQuality === 'good') good++;
    if (t.ocrQuality === 'poor') poor++;
  });
  document.getElementById('progressLabel').textContent = `${taggedCount} / ${ROWS.length} tagged`;
  document.getElementById('progressFill').style.width = (taggedCount / ROWS.length * 100) + '%';
  document.getElementById('summaryBar').innerHTML =
    `<span><b>${correct}</b> aligned correctly</span>` +
    `<span><b>${incorrect}</b> misaligned</span>` +
    `<span><b>${unsure}</b> unsure</span>` +
    `<span>&middot;</span>` +
    `<span><b>${good}</b> OCR good</span>` +
    `<span><b>${poor}</b> OCR poor</span>`;
}

function download(filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = filename;
  document.body.appendChild(a); a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

document.getElementById('exportBtn').addEventListener('click', () => {
  const out = ROWS.map(row => Object.assign({}, row, { tag: getTag(row.idx) }));
  download('alignment_review_tags.json', JSON.stringify(out, null, 2), 'application/json');
});

document.getElementById('exportCsvBtn').addEventListener('click', () => {
  const cols = ['idx','fragment_id','shelfmark','collection','doc_type','line_id','source','confidence','cer','split','ocr_line','ref_line','alignment_tag','ocr_quality_tag','note'];
  const esc = v => '"' + String(v == null ? '' : v).replace(/"/g,'""') + '"';
  const lines = [cols.join(',')];
  ROWS.forEach(row => {
    const t = getTag(row.idx);
    lines.push([
      row.idx, row.fragment_id, row.shelfmark, row.collection, row.doc_type, row.line_id,
      row.source, row.confidence, row.cer, row.split, row.ocr_line, row.ref_line,
      t.alignment || '', t.ocrQuality || '', t.note || ''
    ].map(esc).join(','));
  });
  download('alignment_review_tags.csv', '﻿' + lines.join('\\n'), 'text/csv;charset=utf-8');
});

render();
</script>
</body>
</html>
"""

n_frag = len({r["fragment_id"] for r in rows})
HTML = HTML.replace("__NFRAG__", str(n_frag)).replace("__DATA__", DATA_JSON)

with open(OUT, "w", encoding="utf-8") as f:
    f.write(HTML)

print(f"wrote {OUT}, {len(rows)} rows, {n_frag} fragments")
