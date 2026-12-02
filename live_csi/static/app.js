"use strict";
// Live channel-state viewer. Frames arrive over a WebSocket (port = page port + 1) ~20x per second.

const $ = (id) => document.getElementById(id);
const HIST = 600;               // heatmap columns (30 s at 20 fps)
const MHIST = 1200;             // motion history (60 s)
const C = {
  text: "#efefef", text2: "#9c9c9c", grid: "#2c2c2c", surface: "#191919",
  blue: "#338ced", gray: "#9c9c9c", warn: "#fbb315", good: "#0aac23",
};

let ws = null, status = null, labels = [];
let frames = [];                // {t, rel, amp, act}
let motion = [];                // {t, m}
let last = null, fspec = null;
let threshold = 3;
let paths = null;
const C_LIGHT = 299.792458;      // metres per microsecond

// ------------------------------------------------------------------ colour maps
function hex(h) { return [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)); }
function ramp(stops) {          // stops: [[pos, hex]...] -> 256-entry LUT
  const s = stops.map(([p, h]) => [p, hex(h)]);
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let k = 0;
    while (k < s.length - 2 && t > s[k + 1][0]) k++;
    const [p0, c0] = s[k], [p1, c1] = s[k + 1];
    const u = Math.min(1, Math.max(0, (t - p0) / (p1 - p0)));
    for (let j = 0; j < 3; j++) lut[i * 3 + j] = c0[j] + (c1[j] - c0[j]) * u;
  }
  return lut;
}
// diverging blue <-> gray <-> red ; sequential one-hue blue (dark surface: dark = low)
const DIV = ramp([[0, "#9dc8f7"], [0.25, "#338ced"], [0.5, "#383838"], [0.75, "#dc3c3d"], [1, "#f5a37a"]]);
const SEQ = ramp([[0, "#0e3d7e"], [0.5, "#338ced"], [1, "#cce3fd"]]);
function lutCss(lut, n = 12) {
  const parts = [];
  for (let i = 0; i <= n; i++) {
    const k = Math.round((i / n) * 255) * 3;
    parts.push(`rgb(${lut[k]},${lut[k + 1]},${lut[k + 2]}) ${(i / n) * 100}%`);
  }
  return `linear-gradient(90deg, ${parts.join(",")})`;
}

// ------------------------------------------------------------------ canvas helpers
function fit(cv) {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(50, cv.clientWidth), h = cv.clientHeight || +cv.getAttribute("height");
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
    cv.style.height = h + "px";
  }
  const g = cv.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  return [g, w, h];
}
function niceTicks(lo, hi, n = 5) {
  const span = hi - lo || 1, step0 = span / n;
  const mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n) || mag * 10;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(6));
  return out;
}

// Generic line chart: series [{x:[], y:[], color, width}], hover crosshair + tooltip.
function lineChart(cv, series, o) {
  const [g, W, H] = fit(cv);
  const m = { l: 46, r: 10, t: 8, b: 24 };
  g.clearRect(0, 0, W, H);
  const xs = series.flatMap((s) => s.x), ys = series.flatMap((s) => s.y).filter(Number.isFinite);
  if (!xs.length || !ys.length) { cv._chart = null; return; }
  let [x0, x1] = o.xr || [Math.min(...xs), Math.max(...xs)];
  let [y0, y1] = o.yr || [Math.min(...ys), Math.max(...ys)];
  if (o.yMin != null) y0 = Math.min(y0, o.yMin);
  if (o.yMax != null) y1 = Math.max(y1, o.yMax);
  if (y1 - y0 < (o.minSpan || 1e-6)) { const c = (y0 + y1) / 2; y0 = c - o.minSpan / 2; y1 = c + o.minSpan / 2; }
  const pad = (y1 - y0) * 0.06; y0 -= pad; y1 += pad;
  const X = (v) => m.l + ((v - x0) / (x1 - x0 || 1)) * (W - m.l - m.r);
  const Y = (v) => H - m.b - ((v - y0) / (y1 - y0)) * (H - m.t - m.b);
  // bands
  (o.bands || []).forEach((b, i) => {
    g.fillStyle = b.color; g.fillRect(X(b.from), m.t, X(b.to) - X(b.from), H - m.t - m.b);
    g.fillStyle = C.text2; g.font = "11px system-ui"; g.textAlign = "left";
    g.fillText(b.label, X(b.from) + 4, m.t + 12 + 14 * i);
  });
  g.font = "11px system-ui"; g.lineWidth = 1;
  for (const v of niceTicks(y0, y1, 4)) {
    g.strokeStyle = C.grid; g.beginPath(); g.moveTo(m.l, Y(v)); g.lineTo(W - m.r, Y(v)); g.stroke();
    g.fillStyle = C.text2; g.textAlign = "right"; g.fillText(o.yfmt ? o.yfmt(v) : v, m.l - 6, Y(v) + 4);
  }
  g.textAlign = "center";
  for (const v of niceTicks(x0, x1, o.xticks || 6)) {
    g.fillStyle = C.text2; g.fillText(o.xfmt ? o.xfmt(v) : v, X(v), H - 6);
  }
  if (o.hline != null && o.hline > y0 && o.hline < y1) {
    g.setLineDash([4, 4]); g.strokeStyle = C.text2; g.beginPath();
    g.moveTo(m.l, Y(o.hline)); g.lineTo(W - m.r, Y(o.hline)); g.stroke(); g.setLineDash([]);
  }
  for (const v of o.vlines || []) {
    if (v.x < x0 || v.x > x1) continue;
    g.setLineDash([3, 3]); g.strokeStyle = C.text2; g.lineWidth = 1; g.beginPath();
    g.moveTo(X(v.x), m.t); g.lineTo(X(v.x), H - m.b); g.stroke(); g.setLineDash([]);
    g.fillStyle = C.text; g.textAlign = "left"; g.font = "11px system-ui";
    g.fillText(v.label, Math.min(X(v.x) + 4, W - m.r - 60), m.t + 12 + 13 * (v.row || 0));
  }
  for (const s of series) {
    g.strokeStyle = s.color; g.lineWidth = s.width || 2; g.lineJoin = "round"; g.beginPath();
    let pen = false;
    s.x.forEach((x, i) => {
      const y = s.y[i];
      if (!Number.isFinite(y)) { pen = false; return; }
      pen ? g.lineTo(X(x), Y(y)) : g.moveTo(X(x), Y(y)); pen = true;
    });
    g.stroke();
  }
  cv._chart = { series, X, Y, x0, x1, m, W, H, o };
  if (cv._hover != null) drawCrosshair(cv);
}
function drawCrosshair(cv) {
  const ch = cv._chart; if (!ch) return;
  const g = cv.getContext("2d");
  const px = cv._hover;
  const xv = ch.x0 + ((px - ch.m.l) / (ch.W - ch.m.l - ch.m.r)) * (ch.x1 - ch.x0);
  const lines = [];
  g.strokeStyle = C.text2; g.lineWidth = 1; g.beginPath(); g.moveTo(px, ch.m.t); g.lineTo(px, ch.H - ch.m.b); g.stroke();
  for (const s of ch.series) {
    let bi = 0, bd = Infinity;
    s.x.forEach((x, i) => { const d = Math.abs(x - xv); if (d < bd) { bd = d; bi = i; } });
    const y = s.y[bi];
    if (!Number.isFinite(y)) continue;
    g.fillStyle = s.color; g.strokeStyle = C.surface; g.lineWidth = 2;
    g.beginPath(); g.arc(ch.X(s.x[bi]), ch.Y(y), 4, 0, 7); g.fill(); g.stroke();
    lines.push(`${s.name ? s.name + ": " : ""}${ch.o.vfmt ? ch.o.vfmt(y) : y.toFixed(2)}`);
    if (!lines.xlab) lines.xlab = ch.o.xfmt ? ch.o.xfmtTip ? ch.o.xfmtTip(s.x[bi]) : ch.o.xfmt(s.x[bi]) : s.x[bi];
  }
  cv._tip = `<b>${lines.xlab ?? ""}</b><br>${lines.join("<br>")}`;
}
function hoverable(cv, redraw) {
  cv.addEventListener("mousemove", (e) => {
    const r = cv.getBoundingClientRect();
    cv._hover = e.clientX - r.left; redraw();
    if (cv._tip) showTip(e, cv._tip);
  });
  cv.addEventListener("mouseleave", () => { cv._hover = null; cv._tip = null; hideTip(); redraw(); });
}
function showTip(e, html) {
  const t = $("tip"); t.innerHTML = html; t.style.display = "block";
  t.style.left = Math.min(e.clientX + 14, window.innerWidth - t.offsetWidth - 8) + "px";
  t.style.top = (e.clientY + 14) + "px";
}
function hideTip() { $("tip").style.display = "none"; }
function toast(msg) {
  const t = $("toast"); t.textContent = msg; t.style.display = "block";
  clearTimeout(toast._h); toast._h = setTimeout(() => (t.style.display = "none"), 6000);
}

// ------------------------------------------------------------------ heatmap
const heatOff = document.createElement("canvas");
function heatValue(f, mode) {
  if (mode === "abs") return f.amp;
  if (mode === "act") return f.act;
  if (mode === "shape") {          // divide out the common (all-channel) change: frequency-selective part only
    if (!f.shape) {
      const g = f.rel.map((r) => 1 + r / 100), mean = g.reduce((a, b) => a + b, 0) / g.length;
      f.shape = g.map((v) => (v / mean - 1) * 100);
    }
    return f.shape;
  }
  return f.rel;
}
function drawHeat() {
  const cv = $("heat"); const [g, W, H] = fit(cv);
  g.fillStyle = C.surface; g.fillRect(0, 0, W, H);
  const G = labels.length; if (!G || !frames.length) return;
  const mode = $("heatmode").value, R = Math.max(0.1, +$("heatrange").value || 30);
  let lo, hi, lut;
  if (mode === "abs") {
    const all = frames.slice(-200).flatMap((f) => f.amp).filter(Number.isFinite).sort((a, b) => a - b);
    lo = all[Math.floor(all.length * 0.02)] ?? -40; hi = all[Math.floor(all.length * 0.98)] ?? 0; lut = SEQ;
    $("heatlegend").innerHTML = `${lo.toFixed(0)} dB <span class="bar" style="background:${lutCss(SEQ)}"></span> ${hi.toFixed(0)} dB`;
  } else if (mode === "act") {
    lo = 0; hi = R; lut = SEQ;
    $("heatlegend").innerHTML = `0 % <span class="bar" style="background:${lutCss(SEQ)}"></span> ${R} %`;
  } else {
    lo = -R; hi = R; lut = DIV;
    $("heatlegend").innerHTML = `−${R} % <span class="bar" style="background:${lutCss(DIV)}"></span> +${R} %`;
  }
  heatOff.width = HIST; heatOff.height = G;
  const hg = heatOff.getContext("2d");
  const img = hg.createImageData(HIST, G);
  const start = HIST - frames.length;
  for (let c = 0; c < frames.length; c++) {
    const v = heatValue(frames[c], mode);
    for (let r = 0; r < G; r++) {
      const row = G - 1 - r;                 // highest frequency on top
      const p = (row * HIST + start + c) * 4;
      const x = v[r];
      if (!Number.isFinite(x)) { img.data[p + 3] = 0; continue; }
      const k = Math.round(Math.min(1, Math.max(0, (x - lo) / (hi - lo))) * 255) * 3;
      img.data[p] = lut[k]; img.data[p + 1] = lut[k + 1]; img.data[p + 2] = lut[k + 2]; img.data[p + 3] = 255;
    }
  }
  hg.putImageData(img, 0, 0);
  g.imageSmoothingEnabled = false;
  g.drawImage(heatOff, 0, 0, W, H - 18);
  // time axis
  g.fillStyle = C.text2; g.font = "11px system-ui"; g.textAlign = "center";
  for (let s = 0; s <= 30; s += 5) g.fillText(s === 0 ? "now" : `−${s} s`, W - (s / 30) * W + (s === 30 ? 16 : s === 0 ? -14 : 0), H - 4);
  cv._map = { W, H: H - 18, G, mode };
}
function drawHeatAxis() {
  const ax = $("heatyaxis"); ax.innerHTML = "";
  const G = labels.length; if (!G) return;
  const h = $("heat").clientHeight - 18;
  const n = 6;
  for (let i = 0; i <= n; i++) {
    const r = Math.round((i / n) * (G - 1));
    const y = (1 - (r + 0.5) / G) * h;
    const s = document.createElement("span"); s.style.top = y + "px"; s.textContent = labels[r].toFixed(2);
    ax.appendChild(s);
  }
  const u = document.createElement("span"); u.style.top = (h + 9) + "px"; u.textContent = "MHz"; ax.appendChild(u);
}
$("heat").addEventListener("mousemove", (e) => {
  const cv = $("heat"), mp = cv._map; if (!mp) return;
  const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
  if (y > mp.H) return hideTip();
  const row = Math.floor((y / mp.H) * mp.G), ch = mp.G - 1 - row;
  const col = Math.floor((x / mp.W) * HIST) - (HIST - frames.length);
  const f = frames[col]; if (!f) return hideTip();
  const ago = ((frames[frames.length - 1].t - f.t)).toFixed(1);
  showTip(e, `<b>${labels[ch].toFixed(3)} MHz</b> · ${ago} s ago<br>amplitude ${f.amp[ch].toFixed(1)} dB<br>` +
    `change ${f.rel[ch] >= 0 ? "+" : ""}${f.rel[ch].toFixed(1)} %<br>activity ${f.act[ch].toFixed(2)} %`);
});
$("heat").addEventListener("mouseleave", hideTip);

// ------------------------------------------------------------------ bars
function drawBars() {
  const cv = $("bars"); const [g, W, H] = fit(cv);
  g.clearRect(0, 0, W, H);
  if (!last || !last.act) return;
  const m = { l: 40, r: 8, t: 8, b: 24 };
  const act = last.act, ratio = last.ratio, G = act.length;
  const base = act.map((a, i) => (ratio[i] > 0 ? a / ratio[i] : NaN));
  const ymax = Math.max(1, ...act, ...base.filter(Number.isFinite)) * 1.1;
  const Y = (v) => H - m.b - (v / ymax) * (H - m.t - m.b);
  const bw = (W - m.l - m.r) / G;
  g.font = "11px system-ui";
  for (const v of niceTicks(0, ymax, 4)) {
    g.strokeStyle = C.grid; g.lineWidth = 1; g.beginPath(); g.moveTo(m.l, Y(v)); g.lineTo(W - m.r, Y(v)); g.stroke();
    g.fillStyle = C.text2; g.textAlign = "right"; g.fillText(v + "%", m.l - 6, Y(v) + 4);
  }
  for (let i = 0; i < G; i++) {
    const x = m.l + i * bw + 1, w = Math.max(1, bw - 2), y = Y(act[i]), h = H - m.b - y;   // 2px gap between bars
    g.fillStyle = cv._hi === i ? "#84b9f3" : C.blue;
    roundTop(g, x, y, w, h, Math.min(4, w / 2));
    if (Number.isFinite(base[i])) {
      g.strokeStyle = C.text; g.lineWidth = 2; g.beginPath(); g.moveTo(x, Y(base[i])); g.lineTo(x + w, Y(base[i])); g.stroke();
    }
  }
  g.fillStyle = C.text2; g.textAlign = "center";
  [0, Math.floor(G / 2), G - 1].forEach((i) => g.fillText(labels[i]?.toFixed(2) + " MHz", Math.min(Math.max(m.l + (i + 0.5) * bw, 60), W - 50), H - 6));
  g.textAlign = "left"; g.fillText("white tick = still baseline", m.l + 6, m.t + 12);
  cv._bars = { m, bw, G, base };
}
function roundTop(g, x, y, w, h, r) {
  if (h <= 0) return;
  r = Math.min(r, h);
  g.beginPath(); g.moveTo(x, y + h); g.lineTo(x, y + r); g.quadraticCurveTo(x, y, x + r, y);
  g.lineTo(x + w - r, y); g.quadraticCurveTo(x + w, y, x + w, y + r); g.lineTo(x + w, y + h); g.closePath(); g.fill();
}
$("bars").addEventListener("mousemove", (e) => {
  const cv = $("bars"), b = cv._bars; if (!b || !last) return;
  const i = Math.floor((e.clientX - cv.getBoundingClientRect().left - b.m.l) / b.bw);
  if (i < 0 || i >= b.G) { cv._hi = null; return hideTip(); }
  cv._hi = i; drawBars();
  const rdb = 20 * Math.log10(Math.max(last.ratio[i], 1e-3));
  showTip(e, `<b>${labels[i].toFixed(3)} MHz</b><br>activity ${last.act[i].toFixed(2)} %<br>` +
    `baseline ${Number.isFinite(b.base[i]) ? b.base[i].toFixed(2) : "–"} %<br>vs baseline ${rdb >= 0 ? "+" : ""}${rdb.toFixed(1)} dB`);
});
$("bars").addEventListener("mouseleave", () => { $("bars")._hi = null; hideTip(); drawBars(); });

// ------------------------------------------------------------------ line charts
function drawMotion() {
  if (!motion.length) return;
  const tN = motion[motion.length - 1].t;
  lineChart($("mhist"), [{ name: "motion", x: motion.map((p) => p.t - tN), y: motion.map((p) => p.m), color: C.blue }],
    { xr: [-60, 0], yMin: -3, yMax: threshold + 3, minSpan: 6, hline: threshold, xticks: 6,
      xfmt: (v) => (v === 0 ? "now" : `${v} s`), xfmtTip: (v) => `${v.toFixed(1)} s`, yfmt: (v) => v + " dB",
      vfmt: (v) => v.toFixed(1) + " dB" });
}
function drawCsi() {
  if (!last || !last.amp_db) return;
  const med = frames.length ? labels.map((_, i) => {
    const v = frames.slice(-200).map((f) => f.amp[i]).sort((a, b) => a - b); return v[Math.floor(v.length / 2)];
  }) : [];
  lineChart($("csi"), [
    { name: "10 s median", x: labels, y: med, color: C.gray, width: 1.5 },
    { name: "now", x: labels, y: last.amp_db, color: C.blue },
  ], { minSpan: 6, xfmt: (v) => v.toFixed(1), xfmtTip: (v) => v.toFixed(3) + " MHz", yfmt: (v) => v + " dB",
       vfmt: (v) => v.toFixed(1) + " dB" });
}
function drawFspec() {
  if (!fspec) return;
  const sel = fspec.f.map((f, i) => i).filter((i) => fspec.f[i] > 0.15);
  lineChart($("fspec"), [{ name: "power", x: sel.map((i) => fspec.f[i]), y: sel.map((i) => fspec.p[i]), color: C.blue }],
    { xr: [0, Math.max(...fspec.f)], minSpan: 10, xfmt: (v) => v + " Hz", xfmtTip: (v) => v.toFixed(2) + " Hz",
      yfmt: (v) => v + " dB", vfmt: (v) => v.toFixed(1) + " dB",
      bands: [{ from: 0.1, to: 0.5, color: "#338ced14", label: "breathing" },
              { from: 0.5, to: 3, color: "#fbb31512", label: "movement" }] });
}
// ------------------------------------------------------------------ moving paths
function drawRD() {
  const cv = $("rd"); const [g, W, H] = fit(cv);
  g.clearRect(0, 0, W, H);
  if (!paths || !paths.rd) { g.fillStyle = C.text2; g.font = "12px system-ui"; g.fillText("collecting 3.2 s of snapshots…", 10, 20); return; }
  const rd = paths.rd, m = { l: 46, r: 8, t: 6, b: 24 };
  const lo = -30;
  $("rdlegend").innerHTML = `${lo} dB <span class="bar" style="width:80px;background:${lutCss(SEQ)}"></span> 0 dB (strongest)`;
  const off = document.createElement("canvas"); off.width = rd.cols; off.height = rd.rows;
  const og = off.getContext("2d"), img = og.createImageData(rd.cols, rd.rows);
  for (let r = 0; r < rd.rows; r++) for (let c = 0; c < rd.cols; c++) {
    const v = rd.p[r * rd.cols + c], row = rd.rows - 1 - r;      // positive Doppler on top
    const k = Math.round(Math.min(1, Math.max(0, (v - lo) / -lo)) * 255) * 3, q = (row * rd.cols + c) * 4;
    img.data[q] = SEQ[k]; img.data[q + 1] = SEQ[k + 1]; img.data[q + 2] = SEQ[k + 2]; img.data[q + 3] = 255;
  }
  og.putImageData(img, 0, 0);
  g.imageSmoothingEnabled = false;
  const pw = W - m.l - m.r, ph = H - m.t - m.b;
  g.drawImage(off, m.l, m.t, pw, ph);
  const t0 = rd.tau_us[0], t1 = rd.tau_us[rd.tau_us.length - 1], f0 = rd.fd[0], f1 = rd.fd[rd.fd.length - 1];
  g.font = "11px system-ui"; g.fillStyle = C.text2; g.textAlign = "center";
  for (const v of niceTicks(t0 * C_LIGHT, t1 * C_LIGHT, 5)) g.fillText(v + " m", m.l + ((v / C_LIGHT - t0) / (t1 - t0)) * pw, H - 6);
  g.textAlign = "right";
  for (const v of niceTicks(f0, f1, 4)) g.fillText(v + " Hz", m.l - 4, m.t + (1 - (v - f0) / (f1 - f0)) * ph + 4);
  cv._rd = { m, pw, ph, t0, t1, f0, f1, rd };
}
$("rd").addEventListener("mousemove", (e) => {
  const cv = $("rd"), d = cv._rd; if (!d) return;
  const r = cv.getBoundingClientRect(), x = e.clientX - r.left - d.m.l, y = e.clientY - r.top - d.m.t;
  if (x < 0 || y < 0 || x > d.pw || y > d.ph) return hideTip();
  const c = Math.floor((x / d.pw) * d.rd.cols), row = d.rd.rows - 1 - Math.floor((y / d.ph) * d.rd.rows);
  const tau = d.rd.tau_us[c], fd = d.rd.fd[row], v = d.rd.p[row * d.rd.cols + c];
  showTip(e, `<b>${(tau * C_LIGHT).toFixed(0)} m excess path</b> (${tau.toFixed(2)} µs)<br>Doppler ${fd.toFixed(2)} Hz ` +
    `(${(fd * 0.3917).toFixed(2)} m/s path change)<br>${v.toFixed(1)} dB`);
});
$("rd").addEventListener("mouseleave", hideTip);
function drawMusic() {
  if (!paths || !paths.music) return;
  const mu = paths.music, x = paths.tau_us.map((t) => t * C_LIGHT);
  const top = mu.eig_db[0];
  $("musicinfo").textContent = top < 10 ? `· nothing clearly above noise (top eigenvalue ${top.toFixed(0)} dB)`
    : `· ${mu.paths} path${mu.paths > 1 ? "s" : ""}, strongest ${top.toFixed(0)} dB above noise`;
  lineChart($("music"), [{ name: "pseudo-spectrum", x, y: mu.p, color: C.blue }], {
    minSpan: 10, xfmt: (v) => v.toFixed(0) + " m", xfmtTip: (v) => `${v.toFixed(0)} m (${(v / C_LIGHT).toFixed(2)} µs)`,
    yfmt: (v) => v + " dB", vfmt: (v) => v.toFixed(1) + " dB",
    vlines: mu.peaks.map(([t, p], i) => ({ x: t * C_LIGHT, label: `${(t * C_LIGHT).toFixed(0)} m`, row: i })) });
}
function drawCoh() {
  if (!paths || !paths.coh) return;
  const co = paths.coh;
  $("cohinfo").textContent = co.tc == null ? "· coherence time > 5 s (ρ stays above 0.9)" : `· coherence time ${co.tc.toFixed(2)} s (ρ < 0.9)`;
  lineChart($("coh"), [{ name: "ρ", x: co.lag, y: co.rho, color: C.blue }], {
    yr: [Math.min(0.8, ...co.rho), 1], hline: 0.9, xfmt: (v) => v + " s", xfmtTip: (v) => `lag ${v.toFixed(2)} s`,
    yfmt: (v) => v.toFixed(2), vfmt: (v) => v.toFixed(3) });
}
hoverable($("music"), drawMusic);
hoverable($("coh"), drawCoh);
hoverable($("mhist"), drawMotion);
hoverable($("csi"), drawCsi);
hoverable($("fspec"), drawFspec);

// ------------------------------------------------------------------ frames & status
function onFrame(f) {
  $("lockpill").className = "pill " + (f.lock ? "ok" : "bad");
  const q = f.q || {};
  if (status && status.cfg.mode === "lte") {
    $("lockpill").textContent = f.lock ? `cell ${status.cfg.cell} locked` : "no LTE lock";
    $("info").textContent = `CFO ${q.cfo ?? "–"} Hz · PSS ${q.pss_snr ?? "–"} · pilot coherence ${q.coherence ?? "–"}`;
  } else {
    $("lockpill").textContent = "spectrum"; $("info").textContent = "";
  }
  if (!f.lock || !f.amp_db) return;
  last = f;
  frames.push({ t: f.t, amp: f.amp_db, rel: f.rel, act: f.act });
  if (frames.length > HIST) frames.shift();
  motion.push({ t: f.t, m: f.motion });
  if (motion.length > MHIST) motion.shift();
  if (f.fspec) fspec = f.fspec;
  if (f.paths) paths = f.paths;
  if (f.dyn_db != null) $("dyndb").textContent = f.dyn_db.toFixed(1) + " dB";
  $("motionval").textContent = (f.motion >= 0 ? "+" : "") + f.motion.toFixed(1) + " dB";
  const st = $("motionstate");
  if (f.calibrating) { st.className = "state"; st.textContent = "calibrating… stay still"; }
  else if (f.moving) { st.className = "state moving"; st.textContent = "Movement"; }
  else { st.className = "state still"; st.textContent = "Still"; }
}
let dirty = false;
function render() {
  if (!dirty) return; dirty = false;
  drawHeat(); drawBars(); drawMotion(); drawCsi(); drawFspec(); drawRD(); drawMusic(); drawCoh();
}
setInterval(render, 50);          // timer-driven: some embedded browsers never fire requestAnimationFrame

function onStatus(s) {
  const relabel = JSON.stringify(s.labels) !== JSON.stringify(labels);
  status = s; labels = s.labels || [];
  if (relabel) { frames = []; motion = []; fspec = null; last = null; paths = null; drawHeatAxis(); }
  $("dyndb").textContent = s.cfg.mode === "lte" ? $("dyndb").textContent : "n/a in spectrum mode";
  const c = s.cfg;
  if (document.activeElement?.tagName !== "INPUT" && document.activeElement?.tagName !== "SELECT") {
    $("mode").value = c.mode; $("freq").value = (c.freq / 1e6).toFixed(3); $("cell").value = c.cell;
    $("gain").value = c.gain; $("gainv").textContent = c.gain; $("thr").value = c.threshold;
  }
  threshold = c.threshold;
  document.querySelectorAll(".lte-only").forEach((e) => e.classList.toggle("hidden", c.mode !== "lte"));
  $("rec").textContent = s.recording ? "Stop recording" : "Record";
  $("rec").classList.toggle("on", s.recording); $("mark").disabled = !s.recording;
  $("basestate").textContent = s.calibrating ? "calibrating…" : s.calibrated ? "baseline: your 10 s calibration" : "baseline: automatic (quietest 20% of last minute)";
  $("conn").textContent = `${s.device?.firmware || "device"} · ${s.fps || "–"} fps` + (s.dropped ? ` · ${s.dropped} dropped` : "");
}

function connect() {
  ws = new WebSocket(`ws://${location.hostname}:${(+location.port || 80) + 1}/`);
  ws.onopen = () => { $("conn").className = "pill ok"; $("conn").textContent = "connected"; };
  ws.onclose = () => { $("conn").className = "pill bad"; $("conn").textContent = "disconnected – retrying"; setTimeout(connect, 1500); };
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.type === "frame") { onFrame(m); dirty = true; }
    else if (m.type === "status") { onStatus(m); dirty = true; }
    else if (m.type === "error") toast("⚠ " + m.message);
    else if (m.type === "info") toast(m.message);
  };
}
const send = (o) => ws && ws.readyState === 1 && ws.send(JSON.stringify(o));

// ------------------------------------------------------------------ controls
$("gain").oninput = () => ($("gainv").textContent = $("gain").value);
$("apply").onclick = () => send({ type: "set", values: {
  mode: $("mode").value, freq: Math.round(+$("freq").value * 1e6), cell: +$("cell").value, gain: +$("gain").value } });
$("mode").onchange = () => {
  // sensible default tune when switching source
  $("apply").click();
};
$("thr").onchange = () => send({ type: "set", values: { threshold: +$("thr").value } });
$("calib").onclick = () => send({ type: "cmd", action: "calibrate", seconds: 10 });
$("auto").onclick = () => send({ type: "cmd", action: "auto_baseline" });
$("rec").onclick = () => send({ type: "cmd", action: "record" });
$("mark").onclick = () => send({ type: "cmd", action: "mark", label: prompt("Marker label", "start moving") || "mark" });
document.addEventListener("keydown", (e) => {
  if (e.key.toLowerCase() === "m" && !["INPUT", "SELECT"].includes(document.activeElement?.tagName) && status?.recording)
    send({ type: "cmd", action: "mark", label: "mark" });
});
$("heatmode").onchange = () => {
  $("heatrange").value = $("heatmode").value === "act" ? 10 : 30; dirty = true;
};
$("heatrange").oninput = () => (dirty = true);
window.addEventListener("resize", () => { drawHeatAxis(); dirty = true; });
connect();
