"""Interactive local web demo for LiveJev (CPU-only, zero extra dependencies).

    python examples/demo_app.py

Opens http://127.0.0.1:8765 in your browser. Loads the released LiveJev weights
(`aj4700/LiveJev`) and the captured 57.9 s sample call (`harbor_bank_call`),
lets you play/scrub frame-by-frame at 12.5 Hz, and lets you type ANY custom
plain-English Caller or Agent questions (yes/no, multiple choice, or a 0-5 score) and run LiveJev live on your computer.
Preset buttons load the call cards, the vocal-tone cards (angry, calm, 0-5 upset) or a
14-option topic picker (option-aware choice prefix).
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List
from urllib.parse import urlsplit

import numpy as np
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from livejev import (  # noqa: E402
    HF_REPO,
    VALID_EDGE_BACKENDS,
    EdgeTurboStreamingLiveJev,
    StreamingUnifiedLiveJev,
    format_question_prefix,
    load_pretrained,
)

HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>LiveJev — Interactive Local Demo</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: radial-gradient(960px 640px at 14% 12%, rgba(52,224,137,.12), transparent 60%),
                radial-gradient(820px 600px at 88% 84%, rgba(255,184,92,.10), transparent 62%),
                #070a10;
    color: #eef2fa;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", sans-serif;
    min-height: 100vh;
    padding: 22px 28px 36px;
  }
  .wrap { max-width: 1380px; margin: 0 auto; }
  header {
    display: flex; align-items: center; justify-content: space-between; gap: 16px;
    flex-wrap: wrap; margin-bottom: 18px;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .dot { width: 14px; height: 14px; border-radius: 50%; background: #34e089; box-shadow: 0 0 18px #34e089; }
  .brand h1 { font-size: 26px; font-weight: 900; letter-spacing: -.8px; }
  .brand span { font-size: 13px; color: #8b9bb6; font-weight: 600; }
  .telemetry {
    display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
    background: rgba(15,20,32,.9); border: 1px solid #232f46; border-radius: 999px;
    padding: 8px 16px; font-size: 12.5px; font-weight: 700; color: #cbd5e1;
  }
  .gate-pill {
    padding: 3px 10px; border-radius: 999px; font-size: 11px; font-weight: 800;
    letter-spacing: .8px; text-transform: uppercase; background: #1a2234; color: #94a3b8;
    transition: background .08s, color .08s;
  }
  .gate-pill.fired { background: rgba(139,92,246,.28); color: #ddd6fe; box-shadow: 0 0 14px rgba(139,92,246,.45); }

  .controls {
    display: flex; align-items: center; gap: 14px; flex-wrap: wrap;
    background: rgba(13,18,29,.92); border: 1px solid #222e44; border-radius: 16px;
    padding: 12px 16px; margin-bottom: 18px;
  }
  button {
    cursor: pointer; border: none; border-radius: 10px; font-weight: 800;
    font-size: 13.5px; padding: 9px 16px; transition: transform .08s, opacity .12s;
  }
  button:active { transform: scale(.97); }
  .btn-primary { background: #34e089; color: #041b0f; }
  .btn-sec { background: #1a2438; color: #e2e8f0; border: 1px solid #2b3a56; }
  .btn-amber { background: #ffb85c; color: #1d1204; }
  .btn-sm { padding: 5px 10px; font-size: 12px; }
  .scrub { flex: 1; min-width: 240px; accent-color: #34e089; cursor: pointer; }
  .time-lbl { font-family: "SF Mono", Menlo, monospace; font-size: 13px; color: #94a3b8; min-width: 116px; text-align: right; }

  .main-grid { display: grid; grid-template-columns: 1.45fr 1fr; gap: 18px; align-items: start; }
  @media (max-width: 980px) { .main-grid { grid-template-columns: 1fr; } }

  .main-grid > * { min-width: 0; }
  .log-item > span:last-child { min-width: 0; flex: 1; }
  .panel {
    background: rgba(12,16,26,.92); border: 1px solid #202c42; border-radius: 18px;
    padding: 16px 18px;
  }
  .sec-hd {
    display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;
  }
  .sec-hd h2 { font-size: 13px; font-weight: 900; letter-spacing: 1.4px; text-transform: uppercase; }
  .sec-hd h2.c { color: #6ee7b7; }
  .sec-hd h2.a { color: #fcd34d; }
  .sec-hd small { color: #64748b; font-size: 12px; }

  .cards { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 11px; margin-bottom: 18px; }
  @media (max-width: 640px) { .cards { grid-template-columns: 1fr; } }
  .card {
    background: #101624; border: 1.5px solid #222e44; border-radius: 14px;
    padding: 12px 14px; transition: border-color .12s, box-shadow .12s, background .12s;
  }
  .card.ready-yes.caller { border-color: #34e089; background: rgba(12,42,27,.72); box-shadow: 0 0 22px rgba(52,224,137,.2); }
  .card.ready-yes.agent { border-color: #ffb85c; background: rgba(46,29,11,.72); box-shadow: 0 0 22px rgba(255,184,92,.22); }
  .card.ready-no { border-color: #32415c; }
  .card-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; margin-bottom: 9px; }
  .qtxt { font-size: 13px; font-weight: 700; color: #e2e8f0; line-height: 1.3; }
  .badge {
    font-size: 10.5px; font-weight: 900; letter-spacing: .8px; padding: 3px 8px;
    border-radius: 999px; white-space: nowrap; background: #1b2436; color: #64748b;
  }
  .badge.rdy-c { background: rgba(52,224,137,.18); color: #34e089; }
  .badge.rdy-a { background: rgba(255,184,92,.18); color: #ffb85c; }
  .bar-row { display: flex; align-items: center; gap: 10px; margin-bottom: 6px; }
  .track {
    flex: 1; height: 8px; border-radius: 999px; background: #1d2638; position: relative; overflow: hidden;
  }
  .track::after {
    content: ""; position: absolute; left: 50%; top: 0; bottom: 0; width: 1.5px; background: rgba(255,255,255,.35);
  }
  .fill { height: 100%; width: 0%; border-radius: 999px; background: #475569; transition: width .06s linear; }
  .card.caller .fill.hi { background: #34e089; }
  .card.agent .fill.hi { background: #ffb85c; }
  .pct { font-family: "SF Mono", Menlo, monospace; font-size: 12px; color: #94a3b8; width: 38px; text-align: right; }
  .ans { font-size: 18px; font-weight: 900; letter-spacing: -.3px; color: #64748b; }
  .card.ready-yes.caller .ans { color: #34e089; }
  .card.ready-yes.agent .ans { color: #ffb85c; }
  .card.ready-no .ans { color: #94a3b8; }

  .log-list {
    max-height: 220px; overflow-y: auto; display: flex; flex-direction: column; gap: 6px;
    font-size: 12.5px; font-family: "SF Mono", Menlo, monospace;
  }
  .log-item {
    display: flex; gap: 8px; align-items: baseline; padding: 6px 10px; border-radius: 9px;
    background: #101624; border: 1px solid #1e293d;
  }
  .log-item.yes.caller { border-color: rgba(52,224,137,.45); }
  .log-item.yes.agent { border-color: rgba(255,184,92,.5); }
  .log-t { color: #64748b; min-width: 46px; }
  .log-side { font-weight: 800; min-width: 54px; text-transform: uppercase; font-size: 11px; }
  .log-side.caller { color: #6ee7b7; }
  .log-side.agent { color: #fcd34d; }
  .log-ans { font-weight: 900; min-width: 34px; }
  .log-ans.yes { color: #34e089; }
  .log-item.agent .log-ans.yes { color: #ffb85c; }

  .q-editor { display: flex; flex-direction: column; gap: 8px; max-height: 360px; overflow-y: auto; margin-bottom: 12px; }
  .q-row { display: flex; gap: 6px; align-items: center; }
  .q-row select, .q-row input {
    background: #0e1422; border: 1px solid #25334d; color: #eef2fa;
    border-radius: 9px; padding: 8px 10px; font-size: 12.5px; font-family: inherit;
  }
  .q-row select { width: 132px; font-weight: 700; }
  .q-row input { flex: 1; }
  .presets { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-bottom: 12px; }
  .presets span { font-size: 12px; color: #64748b; font-weight: 700; }
  .btn-tone { background: rgba(244,114,182,.16); color: #f9a8d4; border: 1px solid rgba(244,114,182,.45); }
  .card.score .ans { font-variant-numeric: tabular-nums; }
  .card.ready-yes.score { border-color: #f472b6; background: rgba(48,14,34,.7); box-shadow: 0 0 22px rgba(244,114,182,.2); }
  .card.ready-yes.score .ans { color: #f9a8d4; }
  .card.score .fill.hi { background: #f472b6; }
  .card.choice { grid-column: 1 / -1; }
  .card.ready-yes.choice { border-color: #7fb8ff; background: rgba(14,30,58,.72); box-shadow: 0 0 22px rgba(127,184,255,.2); }
  .card.ready-yes.choice .ans { color: #a9cfff; }
  .opts { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 5px 12px; margin-bottom: 8px; }
  .opt { position: relative; overflow: hidden; border-radius: 7px; background: #161f31; padding: 4px 9px; font-size: 12px; font-weight: 650; color: #94a3b8; display: flex; justify-content: space-between; gap: 8px; }
  .opt i { position: absolute; left: 0; top: 0; bottom: 0; width: 0; background: rgba(127,184,255,.28); transition: width .06s linear; }
  .opt span { position: relative; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  @media (max-width: 640px) { .opts { grid-template-columns: 1fr; } }
  .opt span:last-child { flex: none; }
  .opt.top { color: #fff; }
  .opt.pick { box-shadow: inset 0 0 0 1.5px #7fb8ff; }
  .q-row { flex-wrap: wrap; }
  .q-row input.q-opts { flex-basis: 100%; display: none; }
  .q-row.is-choice input.q-opts { display: block; }
  .btn-pick { background: rgba(127,184,255,.16); color: #a9cfff; border: 1px solid rgba(127,184,255,.45); }
  .status-msg { font-size: 12.5px; color: #94a3b8; margin-top: 8px; min-height: 18px; }
  .note { font-size: 11.5px; color: #64748b; margin-top: 12px; line-height: 1.45; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <span class="dot"></span>
      <div>
        <h1>LiveJev Interactive Demo</h1>
        <span>24.71M trained params · 7.04 ms (6.04 ms int8wo) active / 0.47 ms idle on L4 GPU · 10.8 ms on Apple Silicon MLX · zero ASR · fixed 0.5 cut</span>
      </div>
    </div>
    <div class="telemetry">
      <span class="gate-pill" id="gatePill">READY CHECK</span>
      <span style="color:#64748b">this machine:</span>
      <span id="statAvg">— ms avg</span>
      <span>·</span>
      <span id="statEv">— ms update</span>
      <span>·</span>
      <span id="statNonEv">— ms idle</span>
      <span>·</span>
      <span id="statRate">—% events</span>
    </div>
  </header>

  <div class="controls">
    <button class="btn-primary" id="btnPlay">▶ Play</button>
    <button class="btn-sec" id="btnRestart">↺ Restart</button>
    <button class="btn-sec" id="btnSpeed">1.0×</button>
    <input type="range" class="scrub" id="scrub" min="0" max="1" value="0" step="1" />
    <span class="time-lbl" id="timeLbl">0.0 s / 0.0 s</span>
  </div>

  <div class="main-grid">
    <div class="panel">
      <div class="sec-hd"><h2 class="c">Caller Cards</h2><small>raw P(READY) ≥ 0.5 · zero speaking rule</small></div>
      <div class="cards" id="callerCards"></div>
      <div class="sec-hd" id="agentHd"><h2 class="a">Agent Cards</h2><small>same model · same batched pass</small></div>
      <div class="cards" id="agentCards"></div>
      <div class="sec-hd"><h2 style="color:#93c5fd">Decisions Fired (Each Time a Card Turns READY)</h2><small id="fireCount">0 events</small></div>
      <div class="log-list" id="fireLog"></div>
    </div>

    <div class="panel">
      <div class="sec-hd">
        <h2 style="color:#cbd5e1">Ask Any Custom Questions</h2>
        <button class="btn-sec btn-sm" id="btnAdd">+ Add Question</button>
      </div>
      <div class="presets"><span>Presets</span>
        <button class="btn-sec btn-sm" id="btnPresetCall">Call cards</button>
        <button class="btn-tone btn-sm" id="btnPresetTone">Vocal tone</button>
        <button class="btn-pick btn-sm" id="btnPresetTopic">14-option topic</button>
      </div>
      <div class="q-editor" id="qEditor"></div>
      <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">
        <button class="btn-amber" id="btnRun">⚡ Run LiveJev on These Questions</button>
        <button class="btn-sec btn-sm" id="btnResetQ">Reset Defaults</button>
      </div>
      <div class="status-msg" id="statusMsg">Loading sample call…</div>
      <div class="note">
        Runs the real <b>LiveJev</b> checkpoint (<code>aj4700/LiveJev</code>) frame-by-frame over the
        captured 57.9 s Moshi hidden-state call (<code>harbor_bank_call.safetensors</code>) on your computer.
        Edit or add any plain-English question to test zero-shot generalization yourself.
        <b>14-option topic</b> picks one answer from your own list of options.
        <b>Vocal tone</b> asks how the caller sounds (angry, calm, 0–5 upset), which a transcript cannot show.
        <br/><br/>
        <i>Sample call summary:</i> Caller reports a suspicious bank alert and asks to freeze their card (T1),
        reports an unfamiliar payment (T2), gets frustrated (T3), confirms card replacement (T4), and asks
        for a human specialist (T5).
      </div>
    </div>
  </div>
</div>

<audio id="callAudio" preload="auto"></audio>

<script>
let DATA = null;
let DEFAULTS = [];
let TONE = [];
let TOPIC = [];
let idx = 0;
let playing = false;
let speed = 1.0;
let timer = null;
let hasAudio = false;

const el = id => document.getElementById(id);
const esc = s => String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/"/g,'&quot;');

function buildCards(questions) {
  const cBox = el('callerCards'), aBox = el('agentCards');
  cBox.innerHTML = ''; aBox.innerHTML = '';
  questions.forEach((q, i) => {
    const side = q.side === 'agent' ? 'agent' : 'caller';
    const d = document.createElement('div');
    d.className = `card ${side}` + (q.kind === 'score' ? ' score' : q.kind === 'choice' ? ' choice' : '');
    d.id = `card_${i}`;
    d.innerHTML = `
      <div class="card-top">
        <div class="qtxt">${q.question.replace(/</g,'&lt;')}</div>
        <span class="badge" id="b_${i}">DEFER</span>
      </div>
      ${q.kind === 'choice'
        ? `<div class="opts">${q.options.map((o, j) => `<div class="opt" id="o_${i}_${j}"><i></i><span>${esc(o)}</span><span>0%</span></div>`).join('')}</div>`
        : `<div class="bar-row"><div class="track"><div class="fill" id="f_${i}"></div></div><div class="pct" id="p_${i}">0%</div></div>`}
      <div class="ans" id="a_${i}">—</div>`;
    (side === 'agent' ? aBox : cBox).appendChild(d);
  });
  const hasAgent = questions.some(q => q.side === 'agent');
  el('agentHd').style.display = hasAgent ? '' : 'none';
  aBox.style.display = hasAgent ? '' : 'none';
}

function renderEditor(questions) {
  const box = el('qEditor');
  box.innerHTML = '';
  questions.forEach(q => addEditorRow(q.kind === 'score' ? 'score' : q.kind === 'choice' ? 'choice' : q.side, q.question, q.options || []));
}

function addEditorRow(side='caller', text='', options=[]) {
  const row = document.createElement('div');
  row.className = 'q-row';
  row.innerHTML = `
    <select>
      <option value="caller" ${side==='caller'?'selected':''}>Caller</option>
      <option value="agent" ${side==='agent'?'selected':''}>Agent</option>
      <option value="score" ${side==='score'?'selected':''}>Caller 0–5</option>
      <option value="choice" ${side==='choice'?'selected':''}>Caller choice</option>
    </select>
    <input type="text" maxlength="300" value="${text.replace(/"/g,'&quot;')}" placeholder="Plain-English question…" />
    <button class="btn-sec btn-sm" title="Remove">✕</button>
    <input type="text" class="q-opts" maxlength="1200" value="${esc(options.join(', '))}" placeholder="Options, separated by commas" />`;
  row.querySelector('button').onclick = () => row.remove();
  const sel = row.querySelector('select'), sync = () => row.classList.toggle('is-choice', sel.value === 'choice');
  sel.onchange = sync; sync();
  el('qEditor').appendChild(row);
}

function readEditor() {
  const out = [];
  el('qEditor').querySelectorAll('.q-row').forEach((row, i) => {
    const q = row.querySelector('input').value.trim();
    const v = row.querySelector('select').value;
    if (!q) return;
    const item = {side: v === 'agent' ? 'agent' : 'caller', kind: v === 'score' || v === 'choice' ? v : 'yes_no', id: `q${i}`, question: q};
    if (v === 'choice') item.options = row.querySelector('.q-opts').value.split(',').map(s => s.trim()).filter(Boolean);
    out.push(item);
  });
  return out;
}

function renderFrame(t) {
  if (!DATA) return;
  const n = DATA.n_frames;
  idx = Math.max(0, Math.min(n - 1, t));
  el('scrub').value = idx;
  el('timeLbl').textContent = `${(idx * 0.08).toFixed(1)} s / ${((n - 1) * 0.08).toFixed(1)} s`;

  const fired = DATA.fired[idx];
  const gp = el('gatePill');
  gp.textContent = fired ? 'EVENT GATE · LM' : 'READY CHECK';
  gp.className = fired ? 'gate-pill fired' : 'gate-pill';

  const py = DATA.p_yes[idx];
  const pr = DATA.p_ready[idx];
  DATA.questions.forEach((q, i) => {
    const side = q.side === 'agent' ? 'agent' : 'caller';
    const isScore = q.kind === 'score';
    if (q.kind === 'choice') {
      const ps = py[i], ok = pr[i] >= 0.5, best = ps.indexOf(Math.max(...ps)), sure = ok && ps[best] >= 0.5;  // below half: show "Unsure"
      el(`card_${i}`).className = `card ${side} choice` + (ok ? (sure ? ' ready-yes' : ' ready-no') : '');
      const bd = el(`b_${i}`);
      bd.textContent = ok ? 'READY' : 'DEFER';
      bd.className = 'badge' + (ok ? (side === 'agent' ? ' rdy-a' : ' rdy-c') : '');
      ps.forEach((v, j) => {
        const o = el(`o_${i}_${j}`);
        o.className = 'opt' + (j === best ? ' top' : '') + (sure && j === best ? ' pick' : '');
        o.children[0].style.width = `${Math.round(v * 100)}%`;
        o.children[2].textContent = `${Math.round(v * 100)}%`;
      });
      el(`a_${i}`).textContent = ok ? (sure ? q.options[best] : 'Unsure') : '—';
      return;
    }
    const yesP = isScore ? py[i] / 5 : py[i], rdy = pr[i] >= 0.5, isYes = isScore ? true : yesP >= 0.5;
    const card = el(`card_${i}`);
    card.className = `card ${side}` + (isScore ? ' score' : '') + (rdy ? (isYes ? ' ready-yes' : ' ready-no') : '');
    const b = el(`b_${i}`);
    b.textContent = rdy ? 'READY' : 'DEFER';
    b.className = 'badge' + (rdy ? (side === 'agent' ? ' rdy-a' : ' rdy-c') : '');
    const f = el(`f_${i}`);
    f.style.width = `${Math.round(yesP * 100)}%`;
    f.className = 'fill' + (isYes ? ' hi' : '');
    el(`p_${i}`).textContent = isScore ? py[i].toFixed(1) : `${Math.round(yesP * 100)}%`;
    el(`a_${i}`).textContent = rdy ? (isScore ? `${py[i].toFixed(1)} / 5` : (isYes ? 'YES' : 'NO')) : '—';
  });

  // Update fired events up to current frame
  const evs = DATA.events.filter(e => e.frame <= idx);
  el('fireCount').textContent = `${evs.length} events`;
  el('fireLog').innerHTML = evs.slice(-14).reverse().map(e => { const hit = e.ans === 'YES' || (e.choice && e.p >= 0.5); return `
    <div class="log-item ${hit ? 'yes' : ''} ${e.side}">
      <span class="log-t">${e.time.toFixed(1)}s</span>
      <span class="log-side ${e.side}">${e.side}</span>
      <span class="log-ans ${hit ? 'yes' : ''}">${e.choice && !hit ? 'Unsure' : esc(e.ans)}</span>
      <span style="color:#94a3b8">${e.score ? '' : `(${e.choice && !hit ? esc(e.ans) + ' ' : ''}${Math.round(e.p * 100)}%)`}</span>
      <span style="color:#e2e8f0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${e.question.replace(/</g,'&lt;')}</span>
    </div>`; }).join('');
}

function stopPlay() {
  playing = false;
  el('btnPlay').textContent = '▶ Play';
  if (timer) { clearInterval(timer); timer = null; }
  if (hasAudio) el('callAudio').pause();
}

function startPlay() {
  if (!DATA) return;
  if (idx >= DATA.n_frames - 1) idx = 0;
  playing = true;
  el('btnPlay').textContent = '⏸ Pause';
  if (hasAudio) {
    const a = el('callAudio');
    a.currentTime = idx * 0.08;
    a.playbackRate = speed;
    a.play().catch(() => {});
  }
  timer = setInterval(() => {
    if (hasAudio && !el('callAudio').paused) {
      const f = Math.floor(el('callAudio').currentTime / 0.08);
      if (f >= DATA.n_frames - 1) { renderFrame(DATA.n_frames - 1); stopPlay(); return; }
      renderFrame(f);
    } else {
      if (idx >= DATA.n_frames - 1) { stopPlay(); return; }
      renderFrame(idx + 1);
    }
  }, Math.max(16, Math.round(80 / speed)));
}

async function runQuestions(questions) {
  stopPlay();
  el('btnRun').disabled = true;
  el('statusMsg').textContent = `Running LiveJev on ${questions.length} questions over ${DATA ? DATA.n_frames : 724} frames…`;
  try {
    const res = await fetch('/api/run', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({questions}),
    });
    const d = await res.json();
    if (!res.ok) throw new Error(d.error || 'Run failed');
    DATA = d;
    el('scrub').max = d.n_frames - 1;
    el('statAvg').textContent = `${d.timing.mean_ms.toFixed(1)} ms avg`;
    el('statEv').textContent = `${d.timing.event_med_ms.toFixed(1)} ms update`;
    el('statNonEv').textContent = `${d.timing.nonev_med_ms.toFixed(1)} ms idle`;
    el('statRate').textContent = `${d.timing.event_pct.toFixed(1)}% events`;
    buildCards(d.questions);
    renderFrame(0);
    el('statusMsg').textContent = `Done in ${d.timing.total_s.toFixed(2)} s (${d.questions.length} questions, ${d.n_frames} frames). Press Play!`;
  } catch (err) {
    el('statusMsg').textContent = `Error: ${err.message}`;
  } finally {
    el('btnRun').disabled = false;
  }
}

el('btnPlay').onclick = () => playing ? stopPlay() : startPlay();
el('btnRestart').onclick = () => { stopPlay(); renderFrame(0); startPlay(); };
el('btnSpeed').onclick = () => {
  speed = speed === 1.0 ? 2.0 : 1.0;
  el('btnSpeed').textContent = `${speed.toFixed(1)}×`;
  if (playing) { stopPlay(); startPlay(); }
};
el('scrub').oninput = e => {
  const f = parseInt(e.target.value, 10);
  renderFrame(f);
  if (hasAudio) el('callAudio').currentTime = f * 0.08;
};
el('btnAdd').onclick = () => addEditorRow('caller', '');
el('btnResetQ').onclick = () => renderEditor(DEFAULTS);
el('btnPresetCall').onclick = () => { renderEditor(DEFAULTS); runQuestions(DEFAULTS); };
el('btnPresetTone').onclick = () => { renderEditor(TONE); runQuestions(TONE); };
el('btnPresetTopic').onclick = () => { renderEditor(TOPIC); runQuestions(TOPIC); };
el('btnRun').onclick = () => {
  const qs = readEditor();
  if (!qs.length) { el('statusMsg').textContent = 'Add at least one question.'; return; }
  runQuestions(qs);
};

(async () => {
  const info = await (await fetch('/api/info')).json();
  DEFAULTS = info.default_questions;
  TONE = info.tone_questions;
  TOPIC = info.topic_questions;
  hasAudio = !!info.has_audio;
  if (hasAudio) el('callAudio').src = '/audio.wav';
  renderEditor(DEFAULTS);
  await runQuestions(DEFAULTS);
})();
</script>
</body>
</html>
"""


def _fetch_file(repo_or_dir: str, rel: str) -> str:
    p = Path(repo_or_dir)
    if p.is_dir():
        return str(p / rel)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_or_dir, rel)


SCORE_OPTIONS = [str(i) for i in range(6)]
UPSET_Q = "How upset does the caller sound (0 calm or neutral, 5 furious)? Answer on a scale from 0 to 5."
TONE_QUESTIONS = [
    {"side": "caller", "kind": "yes_no", "id": "tone_angry", "question": "Does the caller sound angry?"},
    {"side": "caller", "kind": "yes_no", "id": "tone_calm", "question": "Does the caller sound calm and neutral?"},
    {"side": "caller", "kind": "score", "id": "tone_upset", "question": UPSET_Q},
]
TOPIC_QUESTIONS = [
    {"side": "caller", "kind": "choice", "id": "topic", "question": "What does the caller need help with?", "options": [
        "Freeze a card", "Check account balance", "Pay a bill", "Open a joint account", "Change address",
        "Using a card abroad", "App is not working", "ATM withdrawal limit", "Business loan", "Card is not working",
        "Deposit cash", "Set up a direct debit", "Make a large payment", "See recent transactions"]},
]
MAX_OPTIONS = 20
MAX_OPTION_CHARS = 120


def _hypothesis(question: str, option: str) -> str:
    return question.split("?")[0] + "? " + option


class QuestionStream:
    """Streams yes/no, choice and 0-5 score questions (caller or agent) in one batched LiveJev pass.

    step(frame) -> (value [R], p_ready [R], fired): value is P(yes) for yes/no questions, the
    expected 0-5 level (from the model's CORAL level probabilities) for score questions, and the
    list of option probabilities for choice questions."""

    def __init__(self, model, tok, questions: List[Dict[str, str]], normalizer,
                 backend: str | None = None):
        dev = next(model.bridge.parameters()).device
        # A previous stream on this model leaves its fast-route LoRA and streaming layer indices set.
        model._clear_fast_route()
        for li, layer in enumerate(model.qwen.layers[model.start_layer:model.end_layer]):
            layer.self_attn.layer_idx = model.start_layer + li
        R = len(questions)
        opts = [
            SCORE_OPTIONS if q.get("kind") == "score"
            else (list(q["options"]) if q.get("kind") == "choice" and q.get("options") else ["yes", "no"])
            for q in questions
        ]
        texts = sorted({q["question"] for q in questions} | {o for os_ in opts for o in os_}
                       | {_hypothesis(q["question"], o) for q, os_ in zip(questions, opts) for o in os_})
        vecs = model.embed_texts_qwen(texts, tok, dev)
        K = max(len(o) for o in opts)
        qe = torch.from_numpy(np.stack([vecs[q["question"]] for q in questions]).astype(np.float32))
        oe = torch.zeros(R, K, 2048, dtype=torch.float32)
        om = torch.zeros(R, K, dtype=torch.bool)
        for i, (q, os_) in enumerate(zip(questions, opts)):
            for j, o in enumerate(os_):
                oe[i, j, :1024] = torch.from_numpy(vecs[o])
                oe[i, j, 1024:] = torch.from_numpy(vecs[_hypothesis(q["question"], o)])
                om[i, j] = True
        self.is_score = torch.tensor([q.get("kind") == "score" for q in questions], dtype=torch.bool)
        self.n_choice = [len(o) if q.get("kind") == "choice" else 0 for q, o in zip(questions, opts)]
        self.is_yn = torch.tensor([q.get("kind", "yes_no") == "yes_no" for q in questions], dtype=torch.bool)
        with torch.no_grad():
            prefixes = [
                model.encode_question_prefix(
                    tok(
                        format_question_prefix(q["question"], options=os_, q_type=q.get("kind", "yes_no")),
                        add_special_tokens=False,
                    ).input_ids,
                    dev,
                )
                for q, os_ in zip(questions, opts)
            ]
        self.norm = normalizer
        if backend and backend != "eager":
            self._stream = EdgeTurboStreamingLiveJev(
                model, prefixes, qe, oe, om, backend=backend,
                is_yn=self.is_yn, is_score=self.is_score, Ks=[len(o) for o in opts],
            )
        else:
            self._stream = StreamingUnifiedLiveJev(
                model, prefixes, qe, oe, om, dev, is_yn=self.is_yn,
                is_score=self.is_score, Ks=[len(o) for o in opts],
            )

    def step(self, frame):
        out = self._stream.step(self.norm(frame), return_full=True)
        vals = []
        for i, p in enumerate(out["probs"]):
            p = np.asarray(p, dtype=np.float64)
            if self.n_choice[i]:
                vals.append([float(v) for v in p[:self.n_choice[i]]])
                continue
            vals.append(float((p * np.arange(len(p))).sum()) if bool(self.is_score[i]) else float(p[0]))
        return vals, [float(x) for x in out["p_ready"]], bool(out["fired"])

    def close(self):
        self._stream.close()


class DemoState:
    def __init__(self, model_src: str, audio_path: str | None, threads: int,
                 base_lm: str | None = None, backend: str = "cpu_fused_fp32"):
        torch.set_num_threads(threads)
        self.backend = backend
        print(f"Loading LiveJev from {model_src} ({threads} CPU threads, backend={backend})…", flush=True)
        self.model, self.tok, self.norm = load_pretrained(model_src, device="cpu", base_lm=base_lm)
        call_json = json.loads(Path(_fetch_file(model_src, "examples/harbor_bank_call.json")).read_text())
        self.states = load_file(_fetch_file(model_src, "examples/harbor_bank_call.safetensors"))["states"]
        self.default_questions: List[Dict[str, str]] = (
            [dict(q, kind="yes_no") for q in call_json["questions"]]
            + [{"side": "caller", "kind": "score", "id": "upset", "question": UPSET_Q}])
        self.audio_path = Path(audio_path) if audio_path and Path(audio_path).is_file() else None
        self.lock = threading.Lock()
        self._cache: Dict[str, dict] = {}
        print(f"Loaded sample call: {tuple(self.states.shape)} ({self.states.shape[0] * 0.08:.1f} s)", flush=True)

    def run(self, questions: List[Dict[str, str]]) -> dict:
        key = json.dumps(questions, sort_keys=True)
        if key in self._cache:
            return self._cache[key]
        with self.lock:
            if key in self._cache:
                return self._cache[key]
            stream = QuestionStream(self.model, self.tok, questions, self.norm, backend=self.backend)
            T = int(self.states.shape[0])
            p_yes_all, p_rdy_all, fired_all = [], [], []
            ev_ms, nonev_ms = [], []
            events = []
            was_ready = [False] * len(questions)
            t_start = time.perf_counter()
            for t in range(T):
                t0 = time.perf_counter()
                py, pr, fired = stream.step(self.states[t])
                dt = (time.perf_counter() - t0) * 1000.0
                (ev_ms if fired else nonev_ms).append(dt)
                py_l = [[round(v, 4) for v in x] if isinstance(x, list) else round(float(x), 4) for x in py]
                sc = [q.get("kind") == "score" for q in questions]
                pr_l = [round(float(x), 4) for x in pr]
                p_yes_all.append(py_l)
                p_rdy_all.append(pr_l)
                fired_all.append(bool(fired))
                for i, q in enumerate(questions):
                    rdy = pr_l[i] >= 0.5
                    if rdy and not was_ready[i]:
                        is_choice = q.get("kind") == "choice"
                        top = max(py_l[i]) if is_choice else py_l[i]
                        events.append({
                            "frame": t,
                            "time": round(t * 0.08, 2),
                            "side": q.get("side", "caller"),
                            "ans": (q["options"][py_l[i].index(top)] if is_choice
                                    else f"{top:.1f}/5" if sc[i] else ("YES" if top >= 0.5 else "NO")),
                            "p": top,
                            "choice": is_choice,
                            "score": sc[i],
                            "question": q["question"],
                        })
                    was_ready[i] = rdy
            total_s = time.perf_counter() - t_start
            stream.close()
            out = {
                "n_frames": T,
                "questions": questions,
                "p_yes": p_yes_all,
                "p_ready": p_rdy_all,
                "fired": fired_all,
                "events": events,
                "timing": {
                    "total_s": round(total_s, 3),
                    "mean_ms": round((total_s * 1000.0) / max(1, T), 2),
                    "event_med_ms": round(statistics.median(ev_ms), 2) if ev_ms else 0.0,
                    "nonev_med_ms": round(statistics.median(nonev_ms), 2) if nonev_ms else 0.0,
                    "event_pct": round(100.0 * len(ev_ms) / max(1, T), 1),
                },
            }
            self._cache[key] = out
            while len(self._cache) > 16:  # keep memory bounded when many question sets are tried
                self._cache.pop(next(iter(self._cache)))
            return out


LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
MAX_QUESTION_CHARS = 300


def clean_options(options) -> List[str]:
    """Trimmed, de-duplicated choice options; raises ValueError when they cannot be scored."""
    if not isinstance(options, list):
        raise ValueError("Choice questions need a list of options")
    out = list(dict.fromkeys(str(o).strip() for o in options if str(o).strip()))
    if not 2 <= len(out) <= MAX_OPTIONS:
        raise ValueError(f"Give each choice question 2 to {MAX_OPTIONS} different options")
    if any(len(o) > MAX_OPTION_CHARS for o in out):
        raise ValueError(f"Each option must be {MAX_OPTION_CHARS} characters or fewer")
    return out


def make_handler(state: DemoState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _is_local(self) -> bool:
            """Only answer requests addressed to this machine and, when a browser says where the
            request came from, made by this page. Keeps other websites from driving the demo."""
            try:
                host = urlsplit("//" + (self.headers.get("Host") or "")).hostname
                origin = self.headers.get("Origin")
                origin_host = urlsplit(origin).hostname if origin else None
            except ValueError:
                return False
            return host in LOCAL_HOSTS and (origin is None or origin_host in LOCAL_HOSTS)

        def _send(self, payload, mime="application/json", status=200):
            data = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if not self._is_local():
                self._send({"error": "forbidden"}, status=403)
            elif self.path == "/":
                self._send(HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif self.path == "/api/info":
                self._send({
                    "default_questions": state.default_questions,
                    "tone_questions": TONE_QUESTIONS,
                    "topic_questions": TOPIC_QUESTIONS,
                    "has_audio": state.audio_path is not None,
                    "n_frames": int(state.states.shape[0]),
                })
            elif self.path == "/audio.wav" and state.audio_path is not None:
                self._send(state.audio_path.read_bytes(), "audio/wav")
            else:
                self._send({"error": "not found"}, status=404)

        def do_POST(self):
            if not self._is_local():
                self._send({"error": "forbidden"}, status=403)
                return
            if self.path != "/api/run":
                self._send({"error": "not found"}, status=404)
                return
            if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
                self._send({"error": "Content-Type must be application/json"}, status=415)
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 65536:
                    raise ValueError("Invalid body size")
                body = json.loads(self.rfile.read(n))
                qs = body.get("questions", [])
                if not isinstance(qs, list) or not (1 <= len(qs) <= 24):
                    raise ValueError("Provide between 1 and 24 questions")
                clean = [
                    {
                        "side": "agent" if str(q.get("side")) == "agent" else "caller",
                        "kind": str(q.get("kind")) if str(q.get("kind")) in ("score", "choice") else "yes_no",
                        "id": str(q.get("id", f"q{i}")),
                        "question": str(q["question"]).strip(),
                        **({"options": clean_options(q.get("options"))} if str(q.get("kind")) == "choice" else {}),
                    }
                    for i, q in enumerate(qs)
                    if str(q.get("question", "")).strip()
                ]
                if not clean:
                    raise ValueError("No non-empty questions provided")
                if any(len(q["question"]) > MAX_QUESTION_CHARS for q in clean):
                    raise ValueError(f"Each question must be {MAX_QUESTION_CHARS} characters or fewer")
                self._send(state.run(clean))
            except Exception as exc:
                self._send({"error": str(exc)}, status=400)

    return Handler


def main():
    ap = argparse.ArgumentParser(description="LiveJev Interactive Local Web Demo")
    ap.add_argument("--model", default=HF_REPO, help="HF repo id or local checkpoint directory")
    ap.add_argument("--audio", default=None, help="Optional WAV file matching the sample call")
    ap.add_argument("--base-lm", default=None, help="Optional local Qwen3-Embedding-0.6B folder (default: pinned Hub revision)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--backend", default="cpu_fused_fp32",
                    choices=("eager",) + VALID_EDGE_BACKENDS,
                    help="Streaming backend (default: cpu_fused_fp32; try mlx_fp16 or mps_fused_fp16 on Apple Silicon)")
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()

    state = DemoState(args.model, args.audio, args.threads, args.base_lm, backend=args.backend)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state))
    url = f"http://127.0.0.1:{args.port}"
    print(f"LiveJev Interactive Demo running at {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_open:
        try:
            if sys.platform == "darwin":
                subprocess.run(["/usr/bin/open", url], check=False, timeout=5)
            else:
                webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
