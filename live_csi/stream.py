"""Continuous sample streaming into a ring buffer, so the engine can always grab the newest
few milliseconds without waiting for block boundaries.

  RingAirspy   real Airspy Mini via airspy.dll (reuses ../airspy_waterfall/airspy.py)
  LteSimDevice synthetic LTE downlink (PSS/SSS/CRS of cell 388 + random data) through a
               two-path channel, with a simulated person who alternates 15 s moving / 15 s still.
"""
from __future__ import annotations

import ctypes as C
import os
import sys
import threading
import time

import numpy as np
from scipy.signal import resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "airspy_waterfall"))
sys.path.append(os.path.join(HERE, "..", "lte_passive_radar"))
import airspy  # noqa: E402
import lte  # noqa: E402

RING = 1 << 21          # 2M samples = 0.35 s at 6 MSPS


class _Ring:
    def __init__(self):
        self.ring = np.zeros(RING, np.complex64)
        self.total = 0                       # samples written since start
        self.rlock = threading.Lock()

    def _write(self, block: np.ndarray):
        n = len(block)
        with self.rlock:
            i = self.total % RING
            first = min(n, RING - i)
            self.ring[i:i + first] = block[:first]
            if first < n:
                self.ring[: n - first] = block[first:]
            self.total += n

    def latest(self, n: int, after: int = 0, timeout: float = 1.0):
        """Newest n contiguous samples, all written after sample count `after`. None on timeout."""
        t_end = time.time() + timeout
        while True:
            with self.rlock:
                tot = self.total
                if tot - n >= after:
                    i = (tot - n) % RING
                    if i + n <= RING:
                        return self.ring[i:i + n].copy(), tot
                    return np.concatenate([self.ring[i:], self.ring[: (i + n) - RING]]), tot
            if time.time() > t_end:
                return None, tot
            time.sleep(0.002)


class RingAirspy(_Ring, airspy.AirspyDevice):
    def __init__(self, dll=None):
        _Ring.__init__(self)
        airspy.AirspyDevice.__init__(self, dll)

    def _on_samples(self, transfer_p):
        try:
            t = transfer_p.contents
            self.blocks += 1
            if t.dropped_samples:
                self.dropped += int(t.dropped_samples)
            if t.samples:
                n = int(t.sample_count)
                fp = C.cast(t.samples, C.POINTER(C.c_float))
                self._write(np.ctypeslib.as_array(fp, shape=(2 * n,)).view(np.complex64))
        except Exception:
            pass
        return 0


def _lte_frame(cell=388, seed=0):
    """One 10 ms LTE downlink frame at 7.68 MSPS (NFFT 512), port-0 CRS + PSS/SSS + QPSK data,
    occupying subcarriers |k| <= 200 (a 6 MHz slice of a wider carrier)."""
    rng = np.random.default_rng(seed)
    nid1, nid2 = cell // 3, cell % 3
    KM = 200
    out = []
    for ns in range(20):
        for l in range(7):
            ks = np.arange(-KM, KM)
            g = np.zeros(lte.NFFT, complex)
            q = (rng.choice([-1, 1], len(ks)) + 1j * rng.choice([-1, 1], len(ks))) / np.sqrt(2)
            g[lte.signed_to_bin(ks)] = q * 0.8
            if l in (0, 4):
                for port in (0, 1):
                    k = lte.crs_positions(cell, l, port)
                    sel = np.abs(k) < KM
                    if port == 0:
                        g[lte.signed_to_bin(k[sel])] = lte.crs_symbols(cell, ns, l)[sel]
                    else:
                        g[lte.signed_to_bin(k[sel])] = 0
            if ns in (0, 10) and l == 6:
                g[:] = np.where(np.abs(lte.map62(np.ones(62))) > 0, 0, g)
                g += lte.map62(lte.pss_seq(nid2))
            if ns in (0, 10) and l == 5:
                g[:] = np.where(np.abs(lte.map62(np.ones(62))) > 0, 0, g)
                g += lte.map62(lte.sss_seq(nid1, nid2, ns == 10))
            g[0] = 0
            s = np.fft.ifft(g) * np.sqrt(lte.NFFT)
            cp = lte.CP0 if l == 0 else lte.CP
            out.append(np.concatenate([s[-cp:], s]))
    f = np.concatenate(out)
    f3 = resample_poly(np.tile(f, 3), 25, 32)          # 7.68 -> 6 MSPS, periodic edges
    n = len(f3) // 3
    return f3[n:2 * n].astype(np.complex64)


class LteSimDevice(_Ring):
    FREQ_MIN = airspy.AirspyDevice.FREQ_MIN
    FREQ_MAX = airspy.AirspyDevice.FREQ_MAX

    def __init__(self):
        _Ring.__init__(self)
        self.info = {"firmware": "simulated LTE cell 388", "dll": "-", "samplerates": [3_000_000, 6_000_000]}
        self.fs = 6_000_000
        self.freq = 765_400_000
        self.dropped = 0
        self.blocks = 0
        self.streaming = False
        self._thread = None
        self.frame = _lte_frame()
        self.rng = np.random.default_rng(2)

    def open(self): pass
    def close(self): self.stop()
    def samplerates(self): return self.info["samplerates"]
    def set_samplerate(self, hz): self.fs = int(hz)

    def set_freq(self, hz):
        self.freq = int(min(max(hz, self.FREQ_MIN), self.FREQ_MAX))
        return self.freq

    def set_gain(self, *a, **k): pass

    def moving(self, t):
        return (t % 30) < 15

    def _run(self):
        N = len(self.frame)
        prev = self.frame.copy()
        n0 = 0
        t_start = time.time()
        while self.streaming:
            t = n0 / 6e6
            x = self.frame
            ext = np.concatenate([prev[-64:], x])
            d1, d2 = 9, 23
            a1 = 0.55 * np.exp(1j * (0.6 + 0.04 * np.sin(2 * np.pi * 0.25 * t)))   # a still person breathing
            y = ext[64:] + a1 * ext[64 - d1: -d1]
            if self.moving(t):
                tt = t + np.arange(N) / 6e6
                ph = 2 * np.pi * (0.5 * np.sin(2 * np.pi * 0.9 * tt) + 0.25 * np.sin(2 * np.pi * 1.7 * tt + 1))
                y = y + 0.15 * np.exp(1j * ph) * ext[64 - d2: -d2]
            tune_off = 765_500_000 - self.freq + 1300.0
            on = abs(tune_off) < 2.9e6
            nn = n0 + np.arange(N)
            sig = (y * np.exp(2j * np.pi * tune_off / 6e6 * nn)) * 0.02 if on else 0
            noise = (self.rng.standard_normal(N) + 1j * self.rng.standard_normal(N)) * 0.003
            self._write((sig + noise).astype(np.complex64))
            prev = x
            n0 += N
            self.blocks += 1
            lag = t_start + n0 / 6e6 - time.time()
            if lag > 0:
                time.sleep(lag)

    def start(self):
        if not self.streaming:
            self.streaming = True
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def stop(self):
        self.streaming = False
        if self._thread:
            self._thread.join(timeout=1)
            self._thread = None
