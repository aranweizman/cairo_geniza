"""
Builds the v2 OCR quality review HTML.
Shows FULL text of each fragment in file order (Princeton vs OCR),
with the complete DP-alignment sequence: matched pairs, OCR-missed Princeton
lines (ref_only), and extra OCR lines (ocr_only). Each row is independently
taggable. Fragment-level checkboxes cover the NLI-stated OCR failure modes.
"""
import json, os

DATA_FILE = "ocr_review_v2_data.json"
OUT_FILE  = "ocr_quality_review_v2.html"

with open(DATA_FILE, encoding="utf-8") as f:
    data = json.load(f)

DATA_JSON = json.dumps(data, ensure_ascii=False)
N = len(data)

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>OCR Quality Review v2 — Full Text View</title>
<style>
:root {
  --bg: #f5f2ec;
  --card: #ffffff;
  --border: #ddd8ce;
  --ink: #231f1a;
  --muted: #7a756b;
  --accent: #7c4a28;
  --good: #1e6b3f;  --good-bg: #e4f2eb;
  --bad:  #a52b1c;  --bad-bg:  #fae8e6;
  --warn: #8a5c0a;  --warn-bg: #fdf1d9;
  --del-fg: #a52b1c; --del-bg: #fae4e1;
  --ins-fg: #1a6b3a; --ins-bg: #e3f3e9;
  /* row type colours */
  --ref-only-bg: #fffbeb; --ref-only-border: #d4a017; --ref-only-fg: #8a5c0a;
  --ocr-only-bg: #eff6ff; --ocr-only-border: #3b82f6; --ocr-only-fg: #1e4c8a;
  --flagged-bg:  #fff0f0;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
       background: var(--bg); color: var(--ink); }

/* ── top bar ── */
.topbar {
  position: sticky; top: 0; z-index: 100;
  background: #fff; border-bottom: 1px solid var(--border);
  padding: 11px 20px; box-shadow: 0 1px 8px rgba(0,0,0,.05);
}
.topbar h1 { font-size: 15px; font-weight: 700; margin-bottom: 2px; }
.topbar .sub { font-size: 11px; color: var(--muted); margin-bottom: 9px; }
.toolbar { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; }
.toolbar button, .toolbar select {
  border: 1px solid var(--border); border-radius: 6px;
  padding: 5px 10px; font-size: 12px; cursor: pointer;
  background: #fff; color: var(--ink);
}
.toolbar button:hover { border-color: var(--accent); }
.toolbar button.active { background: var(--accent); color: #fff; border-color: var(--accent); }
#btnExJ,#btnExC { background:var(--accent); color:#fff; border-color:var(--accent); font-weight:600; }
.prog-wrap { margin-left:auto; display:flex; align-items:center; gap:7px; font-size:12px; color:var(--muted); }
.prog-bar { width:120px; height:6px; border-radius:3px; background:var(--border); overflow:hidden; }
.prog-fill { height:100%; background:var(--accent); width:0%; transition:width .2s; }

/* ── legend ── */
.legend {
  display:flex; gap:14px; flex-wrap:wrap; font-size:11px; color:var(--muted);
  padding:7px 20px; border-bottom:1px solid var(--border); background:#f8f5f0;
}
.leg { padding:2px 8px; border-radius:4px; font-weight:500; }

/* ── main ── */
main { max-width:1160px; margin:0 auto; padding:16px 20px 80px; }

/* ── fragment card ── */
.fcard {
  background:var(--card); border:1px solid var(--border);
  border-radius:10px; margin-bottom:14px; overflow:hidden;
}
.fcard-head {
  display:flex; flex-wrap:wrap; gap:7px; align-items:center;
  padding:10px 14px; cursor:pointer; user-select:none;
  border-bottom:1px solid transparent; transition:background .1s;
}
.fcard-head:hover { background:#faf7f2; }
.fcard.open .fcard-head { background:#faf7f2; border-bottom-color:var(--border); }
.fi { font-size:11px; color:var(--muted); min-width:22px; }
.ftitle { font-size:14px; font-weight:700; }
.badge { border-radius:5px; padding:2px 7px; font-size:11px; font-weight:600; }
.bc { background:#ece5d7; color:#5c4825; }
.bt { background:#e8eaf6; color:#3537a0; }
.bm { background:#f0f0f0; color:#555; }
.bro { background:var(--ref-only-bg); color:var(--ref-only-fg); border:1px solid var(--ref-only-border); }
.boo { background:var(--ocr-only-bg); color:var(--ocr-only-fg); border:1px solid var(--ocr-only-border); }
.b-rev { background:var(--good-bg); color:var(--good); }
.b-poor { background:var(--bad-bg); color:var(--bad); }
.b-ok { background:var(--warn-bg); color:var(--warn); }
.caret { margin-left:auto; font-size:11px; color:var(--muted); }
.fcard-body { display:none; }
.fcard.open .fcard-body { display:block; }

/* ── fragment-level tag section ── */
.frag-tags {
  padding:11px 14px; background:#faf8f4;
  border-bottom:1px solid var(--border);
}
.frag-tags h4 { font-size:11px; text-transform:uppercase; letter-spacing:.04em; color:var(--muted); margin-bottom:8px; }
.issue-grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(270px,1fr)); gap:6px 18px; margin-bottom:10px; }
.issue-item { display:flex; align-items:flex-start; gap:7px; font-size:12px; cursor:pointer; }
.issue-item input { margin-top:2px; cursor:pointer; accent-color:var(--accent); }
.issue-sub { font-size:10px; color:var(--muted); display:block; }
.qual-row { display:flex; gap:7px; align-items:center; flex-wrap:wrap; margin-bottom:8px; }
.ql { font-size:11px; color:var(--muted); }
.qbtn { border:1px solid var(--border); border-radius:6px; padding:3px 11px; font-size:12px; cursor:pointer; background:#fff; }
.qbtn:hover { border-color:var(--accent); }
.qbtn.sq-good { background:var(--good-bg); color:var(--good); border-color:var(--good); }
.qbtn.sq-ok   { background:var(--warn-bg); color:var(--warn); border-color:var(--warn); }
.qbtn.sq-poor { background:var(--bad-bg);  color:var(--bad);  border-color:var(--bad);  }
.frag-note { width:100%; border:1px solid var(--border); border-radius:6px; padding:5px 9px; font-size:12px; font-family:inherit; }

/* ── alignment table ── */
.al-table {
  width:100%; border-collapse:collapse; font-size:14.5px; line-height:1.75;
}
.al-table colgroup .col-n  { width:36px; }
.al-table colgroup .col-ref { width:47%; }
.al-table colgroup .col-ocr { width:47%; }
.al-table colgroup .col-tag { width:48px; }
.al-table thead th {
  font-size:10.5px; text-transform:uppercase; letter-spacing:.04em; color:var(--muted);
  padding:6px 10px; border-bottom:1px solid var(--border); font-weight:700;
  text-align:right;
}
.al-table thead th.th-n, .al-table thead th.th-tag { text-align:center; }
.al-table tr.row-matched td { border-bottom:1px solid rgba(0,0,0,.04); }
.al-table tr.row-ref_only td { background:var(--ref-only-bg) !important; }
.al-table tr.row-ocr_only td { background:var(--ocr-only-bg) !important; }
.al-table tr.row-flagged { outline:2px solid var(--bad); outline-offset:-1px; }
.al-table td {
  padding:4px 10px; vertical-align:top;
  direction:rtl; text-align:right; unicode-bidi:plaintext;
  word-break:break-word;
}
.al-table td.td-n { direction:ltr; text-align:center; font-size:10px; color:var(--muted); vertical-align:middle; }
.al-table td.td-tag { direction:ltr; text-align:center; vertical-align:middle; }

/* diff markup */
del.dd { color:var(--del-fg); background:var(--del-bg); text-decoration:line-through; border-radius:2px; padding:0 1px; }
ins.di { color:var(--ins-fg); background:var(--ins-bg); text-decoration:none; border-radius:2px; padding:0 1px; }

/* label chips for ref_only / ocr_only */
.miss-label {
  font-size:10px; font-weight:700; padding:1px 6px; border-radius:3px;
  letter-spacing:.03em; vertical-align:middle; margin-inline-end:6px;
}
.miss-ref { background:var(--ref-only-bg); color:var(--ref-only-fg); border:1px solid var(--ref-only-border); }
.miss-ocr { background:var(--ocr-only-bg); color:var(--ocr-only-fg); border:1px solid var(--ocr-only-border); }

/* CER pill */
.cer { font-size:10px; vertical-align:middle; padding:1px 5px; border-radius:3px; margin-inline-start:4px; font-weight:600; }
.cer-h { background:var(--good-bg); color:var(--good); }
.cer-m { background:var(--warn-bg); color:var(--warn); }
.cer-l { background:var(--bad-bg);  color:var(--bad); }

/* per-row flag & note */
.row-flag-btn {
  background:none; border:none; cursor:pointer; font-size:14px;
  opacity:.35; transition:opacity .15s, transform .1s;
  display:block; width:100%;
}
.row-flag-btn:hover { opacity:.7; }
.row-flag-btn.flagged { opacity:1; }
.row-note-wrap { display:none; }
.row-note-wrap.open { display:block; }
.row-note-inp {
  width:100%; border:1px solid var(--border); border-radius:5px;
  padding:3px 7px; font-size:11px; font-family:inherit; margin-top:3px;
  direction:ltr; text-align:left;
}

/* ── footer ── */
footer.summary {
  position:fixed; bottom:0; left:0; right:0;
  background:#fff; border-top:1px solid var(--border);
  padding:6px 20px; font-size:12px; color:var(--muted);
  display:flex; gap:18px; flex-wrap:wrap; align-items:center;
  box-shadow:0 -2px 8px rgba(0,0,0,.04);
}
footer.summary b { color:var(--ink); }
.hidden { display:none !important; }
</style>
</head>
<body>

<div class="topbar">
  <h1>Geniza OCR Quality Review — Full Text View</h1>
  <div class="sub">
    50 fragments · Princeton transcription vs NLI/MiDRaSH OCR · full DP-alignment sequence in file order ·
    <span style="color:var(--ref-only-fg);font-weight:600">amber rows = text in Princeton that OCR missed</span> ·
    <span style="color:var(--ocr-only-fg);font-weight:600">blue rows = extra text OCR produced</span> ·
    <span>colour bands = matched pairs</span>
  </div>
  <div class="toolbar">
    <button class="filt active" data-f="all">All (50)</button>
    <button class="filt" data-f="unreviewed">Unreviewed</button>
    <button class="filt" data-f="reviewed">Reviewed</button>
    <button class="filt" data-f="poor">Flagged poor</button>
    <button class="filt" data-f="flagged-rows">Has flagged rows</button>
    <select id="collF">
      <option value="">Any collection</option>
      <option value="Taylor-Schechter">Taylor-Schechter</option>
      <option value="ENA">ENA</option>
      <option value="other">Other</option>
    </select>
    <button id="btnExp">Expand all</button>
    <button id="btnColl">Collapse all</button>
    <button id="btnExJ">&#11015; JSON</button>
    <button id="btnExC">&#11015; CSV</button>
    <div class="prog-wrap">
      <span id="progLbl">0 / __N__ reviewed</span>
      <div class="prog-bar"><div class="prog-fill" id="progFill"></div></div>
    </div>
  </div>
</div>

<div class="legend">
  <span class="leg" style="background:var(--del-bg);color:var(--del-fg)">red strike = chars in Princeton missing from OCR</span>
  <span class="leg" style="background:var(--ins-bg);color:var(--ins-fg)">green = chars OCR added not in Princeton</span>
  <span class="leg" style="background:var(--ref-only-bg);color:var(--ref-only-fg);border:1px solid var(--ref-only-border)">amber row = full Princeton line OCR missed</span>
  <span class="leg" style="background:var(--ocr-only-bg);color:var(--ocr-only-fg);border:1px solid var(--ocr-only-border)">blue row = extra line OCR produced</span>
  <span style="font-size:11px">🚩 per-row flag button on the right of each row</span>
</div>

<main id="main"></main>
<footer class="summary" id="sumBar"></footer>

<script id="FD" type="application/json">__DATA__</script>
<script>
const FRAGS = JSON.parse(document.getElementById('FD').textContent);
const SK = 'geniza_ocr_v2';

const PALETTE_BG = [
  '#FEF3E8','#E8F5EE','#E8F0FE','#F5E8FE','#FEFBE8',
  '#E8FEFE','#FEE8EE','#ECE8FE','#F0FEE8','#FEF0E8'
];
const PALETTE_BD = [
  '#C45E1A','#1A7A46','#1A4DC4','#7A1AC4','#B89A10',
  '#0F7A7A','#C41A3D','#3D1AC4','#4A7A1A','#C46A1A'
];

const ISSUES = [
  { id:'seg',     lbl:'Segmentation errors',      sub:'Text blocks split or merged incorrectly' },
  { id:'char',    lbl:'Character recognition errors', sub:'Wrong letters / characters in the OCR text' },
  { id:'order',   lbl:'Wrong reading order',       sub:'Left column read before right (RTL layout error)' },
  { id:'vert',    lbl:'Vertical text missing',     sub:'Marginal or rotated text absent from OCR' },
  { id:'regions', lbl:'Missing text regions',      sub:'Parallel columns — only outer ones captured' },
  { id:'arabic',  lbl:'Arabic script problems',    sub:'Arabic-script passages poorly recognised' },
];

/* ── state ── */
let S = {};   // fragment-level tags: { [fid]: {quality, issues, note} }
let RS = {};  // row-level flags:    { [fid+'_'+ri]: {flagged, note} }
try { const s=localStorage.getItem(SK); if(s){const p=JSON.parse(s);S=p.S||{};RS=p.RS||{};} } catch(e){}
function save(){ try{localStorage.setItem(SK, JSON.stringify({S,RS}));}catch(e){} }

function getFT(fid){ return S[fid]||{quality:null,issues:{},note:''}; }
function setFT(fid,p){ S[fid]=Object.assign(getFT(fid),p); save(); updateProgress(); renderSummary(); }
function getRT(key){ return RS[key]||{flagged:false,note:''}; }
function setRT(key,p){ RS[key]=Object.assign(getRT(key),p); save(); }

/* ── char diff ── */
function diffChars(a,b){
  const n=a.length,m=b.length;
  if(!n&&!m) return {ro:[],oo:[]};
  if(n>450||m>450) return {ro:[...a].map(c=>({t:'eq',c})),oo:[...b].map(c=>({t:'eq',c}))};
  const dp=[];
  for(let i=0;i<=n;i++) dp.push(new Uint16Array(m+1));
  for(let i=n-1;i>=0;i--) for(let j=m-1;j>=0;j--)
    dp[i][j]=a[i]===b[j]?dp[i+1][j+1]+1:Math.max(dp[i+1][j],dp[i][j+1]);
  const ro=[],oo=[];let i=0,j=0;
  while(i<n&&j<m){
    if(a[i]===b[j]){ro.push({t:'eq',c:a[i]});oo.push({t:'eq',c:b[j]});i++;j++;}
    else if(dp[i+1][j]>=dp[i][j+1]){ro.push({t:'del',c:a[i]});i++;}
    else{oo.push({t:'ins',c:b[j]});j++;}
  }
  while(i<n){ro.push({t:'del',c:a[i++]});}
  while(j<m){oo.push({t:'ins',c:b[j++]});}
  return{ro,oo};
}
function ops2html(ops){
  let out='',i=0;
  while(i<ops.length){
    const t=ops[i].t;let run='';
    while(i<ops.length&&ops[i].t===t) run+=ops[i++].c;
    const e=run.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
    out+=t==='eq'?e:t==='del'?`<del class="dd">${e}</del>`:`<ins class="di">${e}</ins>`;
  }
  return out;
}
function cerClass(v){
  const f=parseFloat(v);
  return f<0.2?'cer-h':f<0.5?'cer-m':'cer-l';
}

/* ── build one card ── */
function buildCard(frag, fi){
  const fid = frag.fragment_id;
  const t = getFT(fid);
  const rows = frag.rows;

  /* pair table */
  let matchedIdx = 0;
  const rowsHtml = rows.map((row, ri) => {
    const rkey = fid+'_'+ri;
    const rt = getRT(rkey);
    let bgStyle='', borderStyle='';
    let refCell='', ocrCell='';
    let rowClass='row-'+row.type;
    if(rt.flagged) rowClass+=' row-flagged';

    if(row.type==='matched'){
      const ci = matchedIdx++ % PALETTE_BG.length;
      bgStyle = `background:${PALETTE_BG[ci]}`;
      borderStyle = `border-left:3px solid ${PALETTE_BD[ci]}`;
      const {ro,oo} = diffChars(row.ref, row.ocr);
      const cerHtml = row.cer!=null
        ? `<span class="cer ${cerClass(row.cer)}">${row.cer}</span>` : '';
      refCell = ops2html(ro) + cerHtml;
      ocrCell = ops2html(oo);
    } else if(row.type==='ref_only'){
      bgStyle = 'background:var(--ref-only-bg)';
      borderStyle = 'border-left:3px solid var(--ref-only-border)';
      const e=row.ref.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
      refCell = `<span class="miss-label miss-ref">OCR MISSED</span>${e}`;
      ocrCell = `<span style="color:var(--muted);font-size:11px;font-style:italic">— not found in OCR —</span>`;
    } else { // ocr_only
      bgStyle = 'background:var(--ocr-only-bg)';
      borderStyle = 'border-left:3px solid var(--ocr-only-border)';
      const e=row.ocr.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
      refCell = `<span style="color:var(--muted);font-size:11px;font-style:italic">— not in Princeton —</span>`;
      ocrCell = `<span class="miss-label miss-ocr">OCR EXTRA</span>${e}`;
    }
    const flagged = rt.flagged;
    const noteOpen = rt.note ? ' open' : '';
    const noteVal = (rt.note||'').replace(/"/g,'&quot;');
    return `<tr class="${rowClass}" style="${bgStyle};${borderStyle}" data-rkey="${rkey}">
      <td class="td-n">${ri+1}</td>
      <td>${refCell}</td>
      <td>${ocrCell}</td>
      <td class="td-tag">
        <button class="row-flag-btn${flagged?' flagged':''}" title="Flag this row" onclick="toggleFlag('${rkey}',this)">🚩</button>
      </td>
    </tr>
    <tr class="note-tr${noteOpen?'':' hidden'}" id="nr-${rkey}" style="${bgStyle}">
      <td></td><td colspan="2">
        <input class="row-note-inp" placeholder="Note about this row…" value="${noteVal}" oninput="setRT('${rkey}',{note:this.value});save()">
      </td><td></td>
    </tr>`;
  }).join('');

  /* fragment issue checkboxes */
  const checksHtml = ISSUES.map(iss => {
    const ch = (t.issues&&t.issues[iss.id]) ? 'checked' : '';
    return `<label class="issue-item">
      <input type="checkbox" ${ch} data-fid="${fid}" data-iss="${iss.id}" onchange="toggleIssue('${fid}','${iss.id}',this.checked)">
      <span><span>${iss.lbl}</span><span class="issue-sub">${iss.sub}</span></span>
    </label>`;
  }).join('');

  const quals = [{v:'good',l:'Good OCR'},{v:'ok',l:'Acceptable'},{v:'poor',l:'Poor OCR'}];
  const qualHtml = quals.map(q =>
    `<button class="qbtn${t.quality===q.v?' sq-'+q.v:''}" onclick="setQual('${fid}','${q.v}',this)">${q.l}</button>`
  ).join('');

  /* dynamic badges built fresh on re-render */
  const revBadge = isReviewed(fid) ? `<span class="badge b-rev">reviewed</span>` : '';
  const qualBadge = t.quality ? `<span class="badge b-${t.quality}">${t.quality}</span>` : '';

  return `
<div class="fcard" id="fc-${fi}" data-fid="${fid}" data-coll="${frag.collection}">
  <div class="fcard-head" onclick="toggleCard(${fi})">
    <span class="fi">${fi+1}</span>
    <span class="ftitle">${fid}</span>
    <span class="badge bc">${frag.collection}</span>
    <span class="badge bt">${frag.doc_type||'—'}</span>
    <span class="badge bm" title="Matched pairs">${frag.n_matched} matched</span>
    <span class="badge bro" title="Princeton lines OCR missed">▲${frag.n_ref_only} missed</span>
    <span class="badge boo" title="Extra OCR lines">▼${frag.n_ocr_only} extra</span>
    ${revBadge}${qualBadge}
    <span class="caret" id="ct-${fi}">▼</span>
  </div>
  <div class="fcard-body">
    <div class="frag-tags">
      <h4>OCR problems in this fragment (check all that apply)</h4>
      <div class="issue-grid">${checksHtml}</div>
      <div class="qual-row">
        <span class="ql">Overall quality:</span>${qualHtml}
      </div>
      <input class="frag-note" type="text"
        placeholder="Fragment-level notes…"
        value="${(t.note||'').replace(/"/g,'&quot;')}"
        oninput="setFT('${fid}',{note:this.value})">
    </div>
    <table class="al-table">
      <colgroup>
        <col class="col-n"><col class="col-ref"><col class="col-ocr"><col class="col-tag">
      </colgroup>
      <thead>
        <tr>
          <th class="th-n">#</th>
          <th>Princeton reference (ground truth) ←</th>
          <th>NLI / MiDRaSH OCR output ←</th>
          <th class="th-tag">🚩</th>
        </tr>
      </thead>
      <tbody>${rowsHtml}</tbody>
    </table>
  </div>
</div>`;
}

function toggleFlag(rkey, btn){
  const t = getRT(rkey);
  const nf = !t.flagged;
  setRT(rkey, {flagged: nf});
  btn.classList.toggle('flagged', nf);
  btn.closest('tr').classList.toggle('row-flagged', nf);
  // show note row
  const noteRow = document.getElementById('nr-'+rkey);
  if(nf) noteRow.classList.remove('hidden');
  updateProgress();
}

function toggleIssue(fid, issId, checked){
  const t = getFT(fid);
  if(!t.issues) t.issues={};
  t.issues[issId] = checked;
  setFT(fid, {issues: t.issues});
  syncBadges(fid);
}

function setQual(fid, q, btn){
  const cur = getFT(fid).quality;
  const nq = cur===q ? null : q;
  setFT(fid, {quality: nq});
  // update sibling buttons
  btn.closest('.qual-row').querySelectorAll('.qbtn').forEach(b => {
    b.className = 'qbtn' + (getFT(fid).quality===b.textContent.toLowerCase().replace('ocr ','') ||
      (b.textContent==='Good OCR'&&getFT(fid).quality==='good') ||
      (b.textContent==='Acceptable'&&getFT(fid).quality==='ok') ||
      (b.textContent==='Poor OCR'&&getFT(fid).quality==='poor') ? ' sq-'+getFT(fid).quality : '');
  });
  // simpler re-apply:
  btn.closest('.qual-row').querySelectorAll('.qbtn').forEach(b=>{
    b.className='qbtn';
    const map={'Good OCR':'good','Acceptable':'ok','Poor OCR':'poor'};
    if(map[b.textContent]===getFT(fid).quality) b.className+=' sq-'+getFT(fid).quality;
  });
  syncBadges(fid);
}

function syncBadges(fid){
  const card = document.querySelector(`.fcard[data-fid="${fid}"]`);
  if(!card) return;
  const head = card.querySelector('.fcard-head');
  head.querySelectorAll('.b-rev,.b-good,.b-ok,.b-poor').forEach(b=>b.remove());
  const t = getFT(fid);
  const caret = head.querySelector('.caret');
  if(isReviewed(fid)){
    const rb=document.createElement('span');rb.className='badge b-rev';rb.textContent='reviewed';
    caret.before(rb);
  }
  if(t.quality){
    const qb=document.createElement('span');qb.className=`badge b-${t.quality}`;qb.textContent=t.quality;
    caret.before(qb);
  }
  applyFilter();
}

function isReviewed(fid){
  const t=getFT(fid);
  return !!(t.quality || Object.values(t.issues||{}).some(Boolean));
}
function hasFlaggedRows(fid){
  return Object.entries(RS).some(([k,v])=>k.startsWith(fid+'_')&&v.flagged);
}

let currentFilter='all';
function applyFilter(){
  const coll=document.getElementById('collF').value;
  document.querySelectorAll('.fcard').forEach(card=>{
    const fid=card.dataset.fid;
    let show=true;
    if(currentFilter==='unreviewed') show=!isReviewed(fid);
    else if(currentFilter==='reviewed') show=isReviewed(fid);
    else if(currentFilter==='poor') show=getFT(fid).quality==='poor';
    else if(currentFilter==='flagged-rows') show=hasFlaggedRows(fid);
    if(show&&coll) show=card.dataset.coll===coll;
    card.classList.toggle('hidden',!show);
  });
}
document.querySelectorAll('.filt').forEach(btn=>{
  btn.addEventListener('click',()=>{
    document.querySelectorAll('.filt').forEach(b=>b.classList.remove('active'));
    btn.classList.add('active');
    currentFilter=btn.dataset.f;
    applyFilter();
  });
});
document.getElementById('collF').addEventListener('change',applyFilter);

function toggleCard(fi){
  const c=document.getElementById('fc-'+fi);
  const ct=document.getElementById('ct-'+fi);
  c.classList.toggle('open');
  ct.textContent=c.classList.contains('open')?'▲':'▼';
}
document.getElementById('btnExp').onclick=()=>FRAGS.forEach((_,i)=>{const c=document.getElementById('fc-'+i);if(!c.classList.contains('open'))toggleCard(i);});
document.getElementById('btnColl').onclick=()=>FRAGS.forEach((_,i)=>{const c=document.getElementById('fc-'+i);if(c.classList.contains('open'))toggleCard(i);});

function updateProgress(){
  const rev=FRAGS.filter(f=>isReviewed(f.fragment_id)).length;
  document.getElementById('progLbl').textContent=`${rev} / ${FRAGS.length} reviewed`;
  document.getElementById('progFill').style.width=(rev/FRAGS.length*100)+'%';
}
function renderSummary(){
  const counts={good:0,ok:0,poor:0};
  const ic={};ISSUES.forEach(i=>ic[i.id]=0);
  FRAGS.forEach(f=>{
    const t=getFT(f.fragment_id);
    if(t.quality)counts[t.quality]=(counts[t.quality]||0)+1;
    ISSUES.forEach(i=>{if(t.issues&&t.issues[i.id])ic[i.id]++;});
  });
  const flaggedRows=Object.values(RS).filter(v=>v.flagged).length;
  const top=ISSUES.map(i=>({l:i.lbl,n:ic[i.id]})).filter(x=>x.n>0)
    .sort((a,b)=>b.n-a.n).slice(0,3).map(x=>`${x.l}: <b>${x.n}</b>`).join(' · ');
  document.getElementById('sumBar').innerHTML=
    `<span>Quality: <b style="color:var(--good)">${counts.good} good</b> · <b style="color:var(--warn)">${counts.ok} ok</b> · <b style="color:var(--bad)">${counts.poor} poor</b></span>`+
    `<span>Flagged rows: <b>${flaggedRows}</b></span>`+
    (top?`<span>Issues: ${top}</span>`:'');
}

/* ── export ── */
function dlBlob(fn,content,mime){
  const b=new Blob([content],{type:mime});
  const u=URL.createObjectURL(b);
  const a=Object.assign(document.createElement('a'),{href:u,download:fn});
  document.body.appendChild(a);a.click();document.body.removeChild(a);URL.revokeObjectURL(u);
}
document.getElementById('btnExJ').onclick=()=>{
  const out=FRAGS.map(f=>{
    const rowTags=f.rows.map((_,ri)=>getRT(f.fragment_id+'_'+ri));
    return{fragment_id:f.fragment_id,collection:f.collection,doc_type:f.doc_type,
      source:f.source,n_matched:f.n_matched,n_ref_only:f.n_ref_only,n_ocr_only:f.n_ocr_only,
      fragment_review:getFT(f.fragment_id),row_tags:rowTags};
  });
  dlBlob('ocr_quality_tags.json',JSON.stringify(out,null,2),'application/json');
};
document.getElementById('btnExC').onclick=()=>{
  const esc=v=>'"'+String(v==null?'':v).replace(/"/g,'""')+'"';
  const cols=['fragment_id','row_idx','row_type','ref_text','ocr_text','cer','flagged','row_note',
    'frag_quality',...ISSUES.map(i=>i.id),'frag_note'];
  const lines=[cols.join(',')];
  FRAGS.forEach(f=>{
    const ft=getFT(f.fragment_id);
    f.rows.forEach((row,ri)=>{
      const rt=getRT(f.fragment_id+'_'+ri);
      lines.push([
        f.fragment_id,ri+1,row.type,row.ref,row.ocr,row.cer??'',
        rt.flagged?1:0, rt.note||'',
        ft.quality||'', ...ISSUES.map(i=>ft.issues&&ft.issues[i.id]?1:0),
        ft.note||''
      ].map(esc).join(','));
    });
  });
  dlBlob('ocr_quality_tags.csv','﻿'+lines.join('\n'),'text/csv;charset=utf-8');
};

/* ── init ── */
document.getElementById('main').innerHTML = FRAGS.map(buildCard).join('');
toggleCard(0);
updateProgress();
renderSummary();
</script>
</body>
</html>
""".replace("__N__", str(N)).replace("__DATA__", DATA_JSON)

with open(OUT_FILE, "w", encoding="utf-8") as f:
    f.write(HTML)

print(f"wrote {OUT_FILE}  ({os.path.getsize(OUT_FILE)//1024} KB)")
