"use strict";

// ---------------------------------------------------------------- helpers
const $ = (id) => document.getElementById(id);
const MHz = (hz) => hz / 1e6;
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const NO_DATA = -190;

function fmtMHz(hz, digits = 3) { return (hz / 1e6).toFixed(digits); }
function fmtHz(hz) {
  if (hz >= 1e6) return (hz / 1e6).toFixed(2) + " MHz";
  if (hz >= 1e3) return (hz / 1e3).toFixed(hz >= 1e4 ? 1 : 2) + " kHz";
  return hz.toFixed(0) + " Hz";
}

// ---------------------------------------------------------------- display prefs (persist in browser)
const prefs = Object.assign(
  { dbMin: -110, dbMax: -20, palette: "classic", peakHold: false, rowH: 4, thr: 10 },
  JSON.parse(localStorage.getItem("airspyWfPrefs") || "{}")
);
const savePrefs = () => localStorage.setItem("airspyWfPrefs", JSON.stringify(prefs));

// ---------------------------------------------------------------- palettes
function buildLut(name) {
  const stops = {
    classic: [[0, 0, 0, 0], [0.15, 0, 0, 80], [0.35, 0, 60, 200], [0.55, 0, 200, 220], [0.75, 250, 230, 0], [0.9, 255, 60, 0], [1, 255, 255, 255]],
    heat: [[0, 0, 0, 0], [0.35, 140, 0, 0], [0.65, 255, 120, 0], [0.85, 255, 230, 60], [1, 255, 255, 255]],
    gray: [[0, 0, 0, 0], [1, 255, 255, 255]],
  }[name];
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let r, g, b;
    if (name === "turbo") {
      // polynomial approximation of Google's Turbo colormap
      r = 34.61 + t * (1172.33 - t * (10793.56 - t * (33300.12 - t * (38394.49 - t * 14825.05))));
      g = 23.31 + t * (557.33 + t * (1225.33 - t * (3574.96 - t * (1073.77 + t * 707.56))));
      b = 27.2 + t * (3211.1 - t * (15327.97 - t * (27814 - t * (22569.18 - t * 6838.66))));
    } else {
      let k = 0;
      while (k < stops.length - 2 && t > stops[k + 1][0]) k++;
      const [t0, r0, g0, b0] = stops[k], [t1, r1, g1, b1] = stops[k + 1];
      const f = clamp((t - t0) / (t1 - t0), 0, 1);
      r = r0 + (r1 - r0) * f; g = g0 + (g1 - g0) * f; b = b0 + (b1 - b0) * f;
    }
    lut[i * 3] = r; lut[i * 3 + 1] = g; lut[i * 3 + 2] = b;
  }
  return lut;
}
let lut = buildLut(prefs.palette);

// ---------------------------------------------------------------- state
let ws = null;
let cfg = null;          // engine config from server
let frame = null;        // {hdr, data}
let peak = null;         // Float32Array peak-hold trace
let spanKey = "";
let lastSweepId = -1;
let hover = null;        // {x (0..1)}
let drag = null;         // {x0, x1} in 0..1
let frames = 0, fps = 0, lastFpsT = performance.now();
let dropped = 0;
let lastSweepSeconds = null;

// ---------------------------------------------------------------- websocket
function connect() {
  const port = (+location.port || 80) + 1;
  ws = new WebSocket(`ws://${location.hostname}:${port}/`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => {
    setConn(true);
    send({ width: desiredWidth() });
  };
  ws.onclose = () => { setConn(false); setTimeout(connect, 1500); };
  ws.onerror = () => ws.close();
  ws.onmessage = (ev) => {
    if (typeof ev.data === "string") onJson(JSON.parse(ev.data));
    else onBinary(ev.data);
  };
}
function setConn(ok) {
  const el = $("conn");
  el.textContent = ok ? "connected" : "offline";
  el.className = "pill " + (ok ? "good" : "bad");
}
function send(values) {
  if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: "set", values }));
}

function onJson(msg) {
  if (msg.type === "status") {
    cfg = msg.cfg;
    dropped = msg.dropped || 0;
    lastSweepSeconds = msg.last_sweep_seconds;
    fillControls(msg);
  } else if (msg.type === "error") {
    showError(msg.message);
  }
}

function onBinary(buf) {
  const dv = new DataView(buf);
  const hlen = dv.getUint32(0, true);
  const hdr = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hlen)));
  const data = new Float32Array(buf.slice(4 + hlen));
  frame = { hdr, data };
  frames++;

  const key = `${hdr.type}:${Math.round(hdr.start)}:${Math.round(hdr.stop)}:${data.length}`;
  if (key !== spanKey) { spanKey = key; peak = null; lastSweepId = -1; clearWaterfall(); }

  if (prefs.peakHold) {
    if (!peak || peak.length !== data.length) peak = Float32Array.from(data);
    else for (let i = 0; i < data.length; i++) if (data[i] > peak[i]) peak[i] = data[i];
  }

  if (hdr.type === "live") {
    addWaterfallRow(data, 1, true);
    $("progress").style.width = "0";
  } else {
    const sweepId = hdr.done ? hdr.sweep_count - 1 : hdr.sweep_count;
    const isNew = sweepId !== lastSweepId;
    lastSweepId = sweepId;
    addWaterfallRow(data, prefs.rowH, isNew);
    $("progress").style.width = (hdr.progress * 100).toFixed(1) + "%";
    if (hdr.done) lastSweepSeconds = hdr.elapsed;
    updateSweepInfo(hdr);
  }
  needDraw = true;
}

// ---------------------------------------------------------------- canvases
const spec = $("spec"), axis = $("axis"), wf = $("wf");
const sctx = spec.getContext("2d"), actx = axis.getContext("2d"), wctx = wf.getContext("2d");
let needDraw = true;

function desiredWidth() { return clamp(Math.round($("wfWrap").clientWidth), 256, 8192); }

function resize() {
  const dpr = window.devicePixelRatio || 1;
  for (const c of [spec, axis]) {
    c.width = Math.round(c.clientWidth * dpr);
    c.height = Math.round(c.clientHeight * dpr);
  }
  const w = desiredWidth(), h = Math.max(1, $("wfWrap").clientHeight);
  if (wf.width !== w || wf.height !== h) {
    // keep existing waterfall content, stretched
    const tmp = document.createElement("canvas");
    tmp.width = wf.width; tmp.height = wf.height;
    tmp.getContext("2d").drawImage(wf, 0, 0);
    wf.width = w; wf.height = h;
    wctx.fillStyle = "#000"; wctx.fillRect(0, 0, w, h);
    wctx.imageSmoothingEnabled = false;
    if (tmp.width && tmp.height) wctx.drawImage(tmp, 0, 0, tmp.width, tmp.height, 0, 0, w, tmp.height);
    send({ width: w });
  }
  needDraw = true;
}
let resizeTimer = null;
window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(resize, 120); });

function clearWaterfall() {
  wctx.fillStyle = "#000";
  wctx.fillRect(0, 0, wf.width, wf.height);
}

function addWaterfallRow(data, rowH, scroll) {
  const w = wf.width, h = wf.height;
  if (scroll) wctx.drawImage(wf, 0, 0, w, h - rowH, 0, rowH, w, h - rowH);
  const img = wctx.createImageData(w, 1);
  const px = img.data;
  const lo = prefs.dbMin, span = Math.max(1, prefs.dbMax - prefs.dbMin);
  const n = data.length;
  for (let x = 0; x < w; x++) {
    const v = data[Math.min(n - 1, Math.floor((x * n) / w))];
    const o = x * 4;
    if (v <= NO_DATA) { px[o] = px[o + 1] = px[o + 2] = 0; px[o + 3] = 255; continue; }
    const k = clamp(Math.round(((v - lo) / span) * 255), 0, 255) * 3;
    px[o] = lut[k]; px[o + 1] = lut[k + 1]; px[o + 2] = lut[k + 2]; px[o + 3] = 255;
  }
  for (let y = 0; y < rowH; y++) wctx.putImageData(img, 0, y);
}

function niceStep(raw) {
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  const m = raw / p;
  return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p;
}

function freqTicks(start, stop, pxWidth) {
  const step = niceStep((stop - start) / Math.max(2, pxWidth / 110));
  const ticks = [];
  for (let f = Math.ceil(start / step) * step; f <= stop; f += step) ticks.push(f);
  const digits = clamp(Math.ceil(-Math.log10(step / 1e6)), 0, 4);
  return { ticks, digits };
}

function draw() {
  needDraw = false;
  const W = spec.width, H = spec.height, dpr = window.devicePixelRatio || 1;
  sctx.fillStyle = "#06090d";
  sctx.fillRect(0, 0, W, H);
  actx.fillStyle = "#0b0f14";
  actx.fillRect(0, 0, axis.width, axis.height);
  if (!frame) return;
  const { hdr, data } = frame;
  const lo = prefs.dbMin, hi = prefs.dbMax;
  const yOf = (v) => H - ((v - lo) / (hi - lo)) * H;

  // dB grid
  sctx.font = `${11 * dpr}px system-ui, sans-serif`;
  sctx.textBaseline = "middle";
  const dbStep = niceStep((hi - lo) / 8);
  for (let d = Math.ceil(lo / dbStep) * dbStep; d <= hi; d += dbStep) {
    const y = Math.round(yOf(d)) + 0.5;
    sctx.strokeStyle = "#1a2431"; sctx.lineWidth = 1;
    sctx.beginPath(); sctx.moveTo(0, y); sctx.lineTo(W, y); sctx.stroke();
    sctx.fillStyle = "#5d6d80"; sctx.fillText(d.toFixed(0), 4 * dpr, y);
  }
  // freq grid + axis labels
  const { ticks, digits } = freqTicks(hdr.start, hdr.stop, W / dpr);
  actx.font = `${11 * dpr}px system-ui, sans-serif`;
  actx.fillStyle = "#9fb0c3"; actx.textAlign = "center"; actx.textBaseline = "middle";
  for (const f of ticks) {
    const xs = Math.round(((f - hdr.start) / (hdr.stop - hdr.start)) * W) + 0.5;
    sctx.strokeStyle = "#1a2431"; sctx.beginPath(); sctx.moveTo(xs, 0); sctx.lineTo(xs, H); sctx.stroke();
    const xa = ((f - hdr.start) / (hdr.stop - hdr.start)) * axis.width;
    actx.fillText(fmtMHz(f, digits), xa, axis.height / 2);
  }

  // live center marker
  if (hdr.type === "live") {
    const xc = W / 2 + 0.5;
    sctx.strokeStyle = "rgba(255,93,93,.5)"; sctx.setLineDash([4 * dpr, 4 * dpr]);
    sctx.beginPath(); sctx.moveTo(xc, 0); sctx.lineTo(xc, H); sctx.stroke(); sctx.setLineDash([]);
  }

  // traces
  const trace = (arr, stroke, fill) => {
    const n = arr.length;
    sctx.beginPath();
    let pen = false, firstX = 0, lastX = 0;
    const segs = [];
    for (let i = 0; i < n; i++) {
      const v = arr[i];
      const x = ((i + 0.5) / n) * W;
      if (v <= NO_DATA) { if (pen) segs.push([firstX, lastX]); pen = false; continue; }
      const y = yOf(v);
      if (!pen) { sctx.moveTo(x, y); firstX = x; pen = true; } else sctx.lineTo(x, y);
      lastX = x;
    }
    if (pen) segs.push([firstX, lastX]);
    sctx.strokeStyle = stroke; sctx.lineWidth = 1.2 * dpr; sctx.stroke();
    if (fill && segs.length === 1) {
      sctx.lineTo(lastX, H); sctx.lineTo(firstX, H); sctx.closePath();
      const g = sctx.createLinearGradient(0, 0, 0, H);
      g.addColorStop(0, "rgba(63,182,255,.35)"); g.addColorStop(1, "rgba(63,182,255,.02)");
      sctx.fillStyle = g; sctx.fill();
    }
  };
  if (prefs.peakHold && peak && peak.length === data.length) trace(peak, "rgba(255,190,60,.85)", false);
  trace(data, "#7fd3ff", true);

  // sweep progress marker
  if (hdr.type === "sweep" && !hdr.done) {
    const xp = hdr.progress * W;
    sctx.fillStyle = "rgba(63,182,255,.8)"; sctx.fillRect(xp - dpr, 0, 2 * dpr, H);
  }

  // hover cursor
  if (hover) {
    const xh = hover.x * W;
    sctx.strokeStyle = "rgba(255,255,255,.6)"; sctx.lineWidth = 1;
    sctx.beginPath(); sctx.moveTo(xh, 0); sctx.lineTo(xh, H); sctx.stroke();
  }
}

// ---------------------------------------------------------------- readout, peaks, stats
function freqAt(x01) { return frame ? frame.hdr.start + x01 * (frame.hdr.stop - frame.hdr.start) : 0; }
function dbAt(x01) {
  if (!frame) return null;
  const d = frame.data, i = clamp(Math.floor(x01 * d.length), 0, d.length - 1);
  return d[i] <= NO_DATA ? null : d[i];
}
function updateReadout() {
  if (!frame) return;
  if (hover) {
    const db = dbAt(hover.x);
    $("readout").textContent = `${fmtMHz(freqAt(hover.x), 4)} MHz   ${db === null ? "—" : db.toFixed(1) + " dBFS"}`;
  } else {
    const h = frame.hdr;
    $("readout").textContent = h.type === "live"
      ? `Live @ ${fmtMHz(h.center, 4)} MHz · span ${fmtHz(h.stop - h.start)}`
      : `Sweep ${fmtMHz(h.start, 1)}–${fmtMHz(h.stop, 1)} MHz · ${(h.progress * 100).toFixed(0)}%`;
  }
}

function median(arr) {
  const v = Array.from(arr).filter((x) => x > NO_DATA).sort((a, b) => a - b);
  return v.length ? v[Math.floor(v.length / 2)] : NO_DATA;
}

function updatePeaks() {
  const tb = $("peaks").querySelector("tbody");
  if (!frame) return;
  const arr = prefs.peakHold && peak && peak.length === frame.data.length ? peak : frame.data;
  const n = arr.length, floor = median(arr), thr = prefs.thr, R = 3;
  const cands = [];
  for (let i = R; i < n - R; i++) {
    const v = arr[i];
    if (v <= NO_DATA || v < floor + thr) continue;
    let isMax = true;
    for (let k = -R; k <= R; k++) if (k && arr[i + k] > v) { isMax = false; break; }
    if (isMax) cands.push(i);
  }
  cands.sort((a, b) => arr[b] - arr[a]);
  const picked = [], minSep = Math.max(6, Math.round(n / 200));
  for (const i of cands) {
    if (picked.every((j) => Math.abs(i - j) >= minSep)) picked.push(i);
    if (picked.length >= 14) break;
  }
  const { start, stop } = frame.hdr;
  tb.innerHTML = picked.map((i) => {
    const f = start + ((i + 0.5) / n) * (stop - start);
    return `<tr data-f="${f}"><td>${fmtMHz(f, 3)}</td><td>${arr[i].toFixed(1)}</td><td>${(arr[i] - floor).toFixed(1)}</td></tr>`;
  }).join("") || `<tr><td colspan="3" class="hint">none above threshold</td></tr>`;
}
$("peaks").addEventListener("click", (e) => {
  const tr = e.target.closest("tr[data-f]");
  if (tr) tuneLive(+tr.dataset.f);
});

function updateSweepInfo(hdr) {
  const parts = [`${hdr.steps} steps`, `RBW ${fmtHz(hdr.rbw)}`];
  if (lastSweepSeconds) parts.push(`last sweep ${lastSweepSeconds.toFixed(1)} s`);
  $("sweepInfo").textContent = parts.join(" · ");
}

setInterval(() => {
  const now = performance.now();
  fps = (frames * 1000) / (now - lastFpsT); frames = 0; lastFpsT = now;
  const h = frame && frame.hdr;
  $("stats").textContent = `${fps.toFixed(1)} frames/s` + (h ? ` · RBW ${fmtHz(h.rbw)}` : "") + (dropped ? ` · dropped ${dropped}` : "");
  updatePeaks();
  if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: "get_status" }));
}, 1000);

// ---------------------------------------------------------------- mouse
function x01(e) {
  const r = e.currentTarget.getBoundingClientRect();
  return clamp((e.clientX - r.left) / r.width, 0, 1);
}
function tuneLive(f) {
  send({ mode: "live", center: Math.round(f) });
}
for (const c of [spec, wf]) {
  c.addEventListener("mousemove", (e) => {
    hover = { x: x01(e) };
    if (drag) { drag.x1 = hover.x; showSel(); }
    needDraw = true;
  });
  c.addEventListener("mouseleave", () => { hover = null; needDraw = true; });
  c.addEventListener("mousedown", (e) => { if (e.button === 0) drag = { x0: x01(e), x1: x01(e), el: c }; });
  c.addEventListener("wheel", (e) => {
    if (!cfg || !frame || frame.hdr.type !== "live") return;
    e.preventDefault();
    const stepHz = e.shiftKey ? 1e6 : 100e3;
    send({ center: cfg.center + (e.deltaY < 0 ? stepHz : -stepHz) });
  }, { passive: false });
}
window.addEventListener("mouseup", () => {
  if (!drag) return;
  const d = drag; drag = null; $("sel").style.display = "none";
  const W = d.el.getBoundingClientRect().width;
  if (Math.abs(d.x1 - d.x0) * W > 6) {
    const a = freqAt(Math.min(d.x0, d.x1)), b = freqAt(Math.max(d.x0, d.x1));
    send({ mode: "sweep", sweep_start: Math.round(a), sweep_stop: Math.round(b) });
  } else {
    tuneLive(freqAt(d.x0));
  }
});
function showSel() {
  const main = $("main").getBoundingClientRect(), r = spec.getBoundingClientRect();
  const a = Math.min(drag.x0, drag.x1), b = Math.max(drag.x0, drag.x1);
  const sel = $("sel");
  sel.style.display = "block";
  sel.style.left = (r.left - main.left + a * r.width) + "px";
  sel.style.width = ((b - a) * r.width) + "px";
}

// ---------------------------------------------------------------- controls
function fillControls(msg) {
  const c = msg.cfg;
  const set = (id, v) => { const el = $(id); if (document.activeElement !== el) el.value = v; };
  document.querySelectorAll("#modeSeg button").forEach((b) => b.classList.toggle("on", b.dataset.mode === c.mode));
  $("liveBox").classList.toggle("hidden", c.mode === "sweep");
  $("sweepBox").classList.toggle("hidden", c.mode === "live");
  set("center", MHz(c.center).toFixed(4));
  set("sweepStart", MHz(c.sweep_start).toFixed(3));
  set("sweepStop", MHz(c.sweep_stop).toFixed(3));
  set("settle", c.settle_blocks); $("settleVal").textContent = c.settle_blocks;
  set("usable", c.usable); $("usableVal").textContent = Math.round(c.usable * 100) + "%";
  const sr = $("samplerate"), rates = (msg.device && msg.device.samplerates) || [c.samplerate];
  if (sr.options.length !== rates.length) sr.innerHTML = rates.map((r) => `<option value="${r}">${r / 1e6} MSPS</option>`).join("");
  set("samplerate", c.samplerate);
  set("fft", c.fft);
  set("avg", c.avg); $("avgVal").textContent = c.avg;
  $("rbw").textContent = `RBW ${fmtHz(c.samplerate / c.fft)} · ${c.fft * c.avg} samples per frame`;
  set("gainMode", c.gain_mode);
  $("gainPreset").classList.toggle("hidden", c.gain_mode === "manual");
  $("gainManual").classList.toggle("hidden", c.gain_mode !== "manual");
  set("gain", c.gain); $("gainVal").textContent = c.gain;
  for (const k of ["lna", "mixer", "vga"]) { set(k, c[k]); $(k + "Val").textContent = c[k]; }
  $("lnaAgc").checked = c.lna_agc; $("mixerAgc").checked = c.mixer_agc;
  const d = msg.device || {};
  $("devInfo").textContent = d.firmware ? `Device: ${d.firmware}` : "";
}

document.querySelectorAll("#modeSeg button").forEach((b) =>
  b.addEventListener("click", () => send({ mode: b.dataset.mode })));
$("center").addEventListener("change", (e) => send({ center: Math.round(+e.target.value * 1e6) }));
document.querySelectorAll(".nudge").forEach((b) => b.addEventListener("click", () => {
  if (cfg) send({ center: cfg.center + Math.round(+b.dataset.d * 1e6) });
}));
$("sweepStart").addEventListener("change", (e) => send({ sweep_start: Math.round(+e.target.value * 1e6) }));
$("sweepStop").addEventListener("change", (e) => send({ sweep_stop: Math.round(+e.target.value * 1e6) }));
$("preset").addEventListener("change", (e) => {
  if (!e.target.value) return;
  const [a, b] = e.target.value.split(",").map(Number);
  send({ mode: "sweep", sweep_start: Math.round(a * 1e6), sweep_stop: Math.round(b * 1e6) });
  e.target.value = "";
});
const rangeSend = (id, key, label, fmt = (v) => v) => {
  const el = $(id);
  el.addEventListener("input", () => { if (label) $(label).textContent = fmt(+el.value); });
  el.addEventListener("change", () => send({ [key]: +el.value }));
};
rangeSend("settle", "settle_blocks", "settleVal");
rangeSend("usable", "usable", "usableVal", (v) => Math.round(v * 100) + "%");
rangeSend("avg", "avg", "avgVal");
rangeSend("gain", "gain", "gainVal");
rangeSend("lna", "lna", "lnaVal");
rangeSend("mixer", "mixer", "mixerVal");
rangeSend("vga", "vga", "vgaVal");
$("samplerate").addEventListener("change", (e) => send({ samplerate: +e.target.value }));
$("fft").addEventListener("change", (e) => send({ fft: +e.target.value }));
$("gainMode").addEventListener("change", (e) => send({ gain_mode: e.target.value }));
$("lnaAgc").addEventListener("change", (e) => send({ lna_agc: e.target.checked }));
$("mixerAgc").addEventListener("change", (e) => send({ mixer_agc: e.target.checked }));

// display controls (local only)
function bindPref(id, key, label, onChange) {
  const el = $(id);
  const isChk = el.type === "checkbox";
  if (isChk) el.checked = prefs[key]; else el.value = prefs[key];
  if (label) $(label).textContent = prefs[key];
  el.addEventListener(isChk ? "change" : "input", () => {
    prefs[key] = isChk ? el.checked : (el.type === "range" ? +el.value : el.value);
    if (label) $(label).textContent = prefs[key];
    savePrefs(); if (onChange) onChange(); needDraw = true;
  });
}
bindPref("dbMin", "dbMin", "dbMinVal", () => { if (prefs.dbMin > prefs.dbMax - 10) { prefs.dbMax = prefs.dbMin + 10; $("dbMax").value = prefs.dbMax; $("dbMaxVal").textContent = prefs.dbMax; } });
bindPref("dbMax", "dbMax", "dbMaxVal", () => { if (prefs.dbMax < prefs.dbMin + 10) { prefs.dbMin = prefs.dbMax - 10; $("dbMin").value = prefs.dbMin; $("dbMinVal").textContent = prefs.dbMin; } });
bindPref("palette", "palette", null, () => { lut = buildLut(prefs.palette); });
bindPref("peakHold", "peakHold", null, () => { peak = null; });
bindPref("rowH", "rowH", "rowHVal");
bindPref("thr", "thr", "thrVal", updatePeaks);
$("resetPeak").addEventListener("click", () => { peak = null; needDraw = true; });
$("clearWf").addEventListener("click", clearWaterfall);
$("autoRange").addEventListener("click", () => {
  if (!frame) return;
  const v = Array.from(frame.data).filter((x) => x > NO_DATA).sort((a, b) => a - b);
  if (!v.length) return;
  prefs.dbMin = Math.round(v[Math.floor(v.length * 0.1)] - 8);
  prefs.dbMax = Math.round(v[v.length - 1] + 6);
  for (const k of ["dbMin", "dbMax"]) { $(k).value = prefs[k]; $(k + "Val").textContent = prefs[k]; }
  savePrefs(); needDraw = true;
});

let errTimer = null;
function showError(m) {
  const el = $("err");
  el.textContent = m; el.classList.remove("hidden");
  clearTimeout(errTimer); errTimer = setTimeout(() => el.classList.add("hidden"), 6000);
}

// ---------------------------------------------------------------- go
let lastRender = 0;
function render() {
  if (needDraw) { draw(); updateReadout(); }
  lastRender = performance.now();
}
function loop() { render(); requestAnimationFrame(loop); }
// fallback for when the browser throttles requestAnimationFrame (e.g. window partly hidden)
setInterval(() => { if (performance.now() - lastRender > 100) render(); }, 50);
resize();
connect();
loop();
