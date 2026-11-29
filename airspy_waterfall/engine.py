"""DSP engine: live spectrum at one center frequency, or a stepped sweep across a range.

Runs in its own thread. Settings arrive through `update()`; finished frames go
to `on_frame(header: dict, data: np.ndarray[float32])`.
"""
from __future__ import annotations

import math
import threading
import time
import traceback

import numpy as np


def _window(n: int) -> np.ndarray:
    # 4-term Blackman-Harris: low sidelobes, good for spotting weak signals next to strong ones
    k = np.arange(n)
    a = (0.35875, 0.48829, 0.14128, 0.01168)
    w = a[0] - a[1] * np.cos(2 * np.pi * k / n) + a[2] * np.cos(4 * np.pi * k / n) - a[3] * np.cos(6 * np.pi * k / n)
    return w.astype(np.float32)


def max_decimate(arr: np.ndarray, width: int) -> np.ndarray:
    """Shrink to `width` points keeping the max of each group (peaks stay visible)."""
    n = len(arr)
    if n <= width:
        return arr.astype(np.float32)
    edges = np.linspace(0, n, width + 1).astype(np.int64)
    return np.maximum.reduceat(arr, edges[:-1]).astype(np.float32)


DEFAULTS = {
    "mode": "live",              # live | sweep | stopped
    "center": 100_000_000,
    "samplerate": 6_000_000,
    "fft": 4096,
    "avg": 8,                    # FFTs averaged per frame / per sweep step
    "fps": 20,                   # live mode frame cap
    "sweep_start": 88_000_000,
    "sweep_stop": 108_000_000,
    "usable": 0.75,              # fraction of each capture kept in sweep mode (edges roll off)
    "settle_blocks": 2,          # callback blocks thrown away after each retune
    "width": 2048,               # points sent to the browser
    "gain_mode": "linearity",
    "gain": 12,
    "lna": 8, "mixer": 8, "vga": 8, "lna_agc": False, "mixer_agc": False,
}

INT_KEYS = {"center", "samplerate", "fft", "avg", "fps", "sweep_start", "sweep_stop", "settle_blocks",
            "width", "gain", "lna", "mixer", "vga"}


class Engine:
    def __init__(self, device, on_frame, on_status):
        self.dev = device
        self.on_frame = on_frame
        self.on_status = on_status
        self.cfg = dict(DEFAULTS)
        self._lock = threading.Lock()
        self._pending: dict = {}
        self._changed = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="engine", daemon=True)
        self._win_cache: dict[int, np.ndarray] = {}
        self.sweep_count = 0
        self.last_sweep_seconds = None

    # ------------------------------------------------------------ public
    def start(self):
        self._thread.start()

    def shutdown(self):
        self._stop.set()
        self._changed.set()
        if self._thread.is_alive():
            self._thread.join(timeout=3)

    def update(self, changes: dict):
        clean = {}
        for k, v in changes.items():
            if k not in DEFAULTS:
                continue
            if k in INT_KEYS:
                v = int(round(float(v)))
            elif k == "usable":
                v = float(min(max(float(v), 0.3), 0.95))
            elif k in ("lna_agc", "mixer_agc"):
                v = bool(v)
            clean[k] = v
        if "fft" in clean:
            clean["fft"] = 1 << int(round(math.log2(min(max(clean["fft"], 256), 65536))))
        if "avg" in clean:
            clean["avg"] = min(max(clean["avg"], 1), 256)
        if "width" in clean:
            clean["width"] = min(max(clean["width"], 256), 16384)
        with self._lock:
            self._pending.update(clean)
        self._changed.set()

    def status(self) -> dict:
        c = self.cfg
        return {
            "type": "status",
            "cfg": c,
            "device": getattr(self.dev, "info", {}),
            "freq_min": self.dev.FREQ_MIN, "freq_max": self.dev.FREQ_MAX,
            "dropped": self.dev.dropped,
            "sweep_count": self.sweep_count,
            "last_sweep_seconds": self.last_sweep_seconds,
        }

    # ------------------------------------------------------------ internals
    def _win(self, n):
        w = self._win_cache.get(n)
        if w is None:
            w = self._win_cache[n] = _window(n)
        return w

    def _psd(self, x: np.ndarray, n: int) -> np.ndarray:
        """Averaged power spectrum in dBFS, DC in the middle."""
        frames = len(x) // n
        x = x[: frames * n].reshape(frames, n)
        w = self._win(n)
        X = np.fft.fft(x * w, axis=1)
        p = (X.real ** 2 + X.imag ** 2).mean(axis=0)
        p /= (w.sum() ** 2)
        p = np.fft.fftshift(p)
        return (10 * np.log10(p + 1e-20)).astype(np.float32)

    def _apply_pending(self, first=False) -> set:
        with self._lock:
            changes = dict(self._pending)
            self._pending.clear()
            self._changed.clear()
        old = dict(self.cfg)
        self.cfg.update(changes)
        c = self.cfg
        changed = {k for k in changes if old.get(k) != c[k]} if not first else set(c)
        try:
            if "samplerate" in changed:
                rates = getattr(self.dev, "info", {}).get("samplerates") or [c["samplerate"]]
                if c["samplerate"] not in rates:
                    c["samplerate"] = min(rates, key=lambda r: abs(r - c["samplerate"]))
                self.dev.set_samplerate(c["samplerate"])
            if changed & {"gain_mode", "gain", "lna", "mixer", "vga", "lna_agc", "mixer_agc"}:
                self.dev.set_gain(c["gain_mode"], c["gain"], c["lna"], c["mixer"], c["vga"],
                                  c["lna_agc"], c["mixer_agc"])
            if "center" in changed or ("mode" in changed and c["mode"] == "live"):
                c["center"] = self.dev.set_freq(c["center"])
            if c["sweep_stop"] < c["sweep_start"]:
                c["sweep_start"], c["sweep_stop"] = c["sweep_stop"], c["sweep_start"]
            c["sweep_start"] = max(c["sweep_start"], self.dev.FREQ_MIN)
            c["sweep_stop"] = min(c["sweep_stop"], self.dev.FREQ_MAX)
            if c["sweep_stop"] - c["sweep_start"] < 100_000:
                c["sweep_stop"] = c["sweep_start"] + 100_000
            if "mode" in changed:
                if c["mode"] == "stopped":
                    self.dev.stop()
                else:
                    self.dev.start()
        except Exception as e:  # report but keep running
            self.on_status({"type": "error", "message": str(e)})
        if changed:
            self.on_status(self.status())
        return changed

    def _run(self):
        try:
            self._apply_pending(first=True)
            self.dev.start()
            while not self._stop.is_set():
                if self._changed.is_set():
                    self._apply_pending()
                mode = self.cfg["mode"]
                if mode == "live":
                    self._live_frame()
                elif mode == "sweep":
                    self._sweep()
                else:
                    self._changed.wait(0.5)
        except Exception as e:
            traceback.print_exc()
            self.on_status({"type": "error", "message": f"engine crashed: {e}"})

    def _live_frame(self):
        c = self.cfg
        t0 = time.perf_counter()
        n = c["fft"]
        x = self.dev.collect(n * c["avg"], skip_blocks=0, timeout=2.0)
        if x is None:
            self.on_status({"type": "error", "message": "no samples from device (timeout)"})
            return
        db = self._psd(x, n)
        fs = c["samplerate"]
        start = c["center"] - fs / 2
        self.on_frame({"type": "live", "start": start, "stop": start + fs, "center": c["center"],
                       "rbw": fs / n, "bins": n}, max_decimate(db, c["width"]))
        # pace to fps
        dt = 1.0 / max(c["fps"], 1) - (time.perf_counter() - t0)
        if dt > 0:
            self._changed.wait(dt)

    def _sweep(self):
        c = dict(self.cfg)
        fs, n = c["samplerate"], c["fft"]
        rbw = fs / n
        keep = int(n * c["usable"]) & ~1          # bins kept per step
        step = keep * rbw                        # Hz covered per step
        start, stop = c["sweep_start"], c["sweep_stop"]
        steps = max(1, math.ceil((stop - start) / step))
        total = steps * keep
        acc = np.full(total, np.nan, dtype=np.float32)
        lo = n // 2 - keep // 2
        t0 = time.perf_counter()
        last_push = 0.0
        need = n * c["avg"]
        for i in range(steps):
            if self._stop.is_set() or self._changed.is_set():
                return  # settings changed: restart the sweep with new parameters
            # center of this step's kept window, aligned to the bin grid
            center = start + i * step + step / 2
            tuned = self.dev.set_freq(int(round(center)))
            x = self.dev.collect(need, skip_blocks=c["settle_blocks"], timeout=2.0)
            if x is None:
                self.on_status({"type": "error", "message": "no samples from device during sweep (timeout)"})
                return
            db = self._psd(x, n)
            acc[i * keep:(i + 1) * keep] = db[lo:lo + keep]
            now = time.perf_counter()
            if now - last_push > 0.2 or i == steps - 1:
                last_push = now
                self._push_sweep(acc, start, total, rbw, stop, (i + 1) / steps, done=(i == steps - 1),
                                 elapsed=now - t0, steps=steps)
        self.sweep_count += 1
        self.last_sweep_seconds = time.perf_counter() - t0

    def _push_sweep(self, acc, start, total, rbw, stop, progress, done, elapsed, steps):
        used = min(total, int(math.ceil((stop - start) / rbw)))
        arr = acc[:used]
        filled = np.where(np.isnan(arr), np.float32(-200.0), arr)
        data = max_decimate(filled, self.cfg["width"])
        self.on_frame({"type": "sweep", "start": start, "stop": start + used * rbw, "rbw": rbw,
                       "bins": int(used), "progress": progress, "done": done,
                       "elapsed": round(elapsed, 2), "steps": steps, "sweep_count": self.sweep_count + (1 if done else 0)},
                      data)
