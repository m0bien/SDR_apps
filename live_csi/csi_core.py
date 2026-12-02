"""Channel-state extraction for the live CSI app.

Two ways to turn a short Airspy capture into a vector of per-"channel" amplitudes:

  LteCsi       Proper channel estimate from an LTE downlink cell's reference signals (CRS):
               H(k) = Y(k) / CRS(k) on every port-0 pilot subcarrier, grouped into ~57
               sub-bands of 90 kHz.  This is the closest thing to WiFi CSI an Airspy can get:
               the pilots are known, so H(k) is pure propagation (your body changes it),
               not the cell's traffic.
  SpectrumCsi  Fallback for any frequency: power in N equal FFT sub-bands.  Works on any
               transmitter but also follows the transmitter's own modulation, so it is noisier.

MotionTracker turns the stream of amplitude vectors into per-channel activity, a motion score
and a fluctuation spectrum (what the earlier offline march test measured: 0.3-5 Hz RMS).
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
from scipy.signal import fftconvolve, resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "lte_passive_radar"))
import lte  # noqa: E402

FS_IN = 6_000_000


def cfo_cp(x: np.ndarray) -> float:
    """Carrier offset from the LTE cyclic prefix (|CFO| < 7.5 kHz)."""
    d = x[:-lte.NFFT] * np.conj(x[lte.NFFT:])
    acc = np.convolve(d, np.ones(36), "valid")
    k = min(4000, len(acc) // 4)
    idx = np.argpartition(np.abs(acc), -k)[-k:]
    return float(-np.angle(np.sum(acc[idx])) / (2 * np.pi) * 15e3)


class LteCsi:
    """Per-chunk LTE CRS channel estimate.  Each chunk is self-contained (no tracking state
    that can get lost): PSS gives the 5 ms timing, and the slot-0 vs slot-10 ambiguity is
    settled by which CRS hypothesis gives a smooth channel across neighbouring pilots."""

    CHUNK_S = 0.012                 # 12 ms: one full 5 ms PSS window + >= 10 ms of slots
    BACKOFF = 8                     # FFT window starts 8 samples into the cyclic prefix

    def __init__(self, cell: int = 388, shift_hz: float = 100e3, kmax: int = 170, group_sc: int = 6):
        self.cell = cell
        self.nid2 = cell % 3
        self.shift = shift_hz
        self.kmax = kmax
        self.need = int(self.CHUNK_S * FS_IN)
        self.pss_t = np.conj(lte.pss_time(self.nid2)[::-1]).astype(np.complex64)
        self.ngroups = (2 * kmax + 1 + group_sc - 1) // group_sc
        self.pil = {}
        for l in (0, 4):
            k = lte.crs_positions(cell, 0 if l == 0 else 4, 0)
            sel = np.abs(k) <= kmax
            ks = k[sel]
            bins = lte.signed_to_bin(ks)
            bsig = np.where(bins > lte.NFFT // 2, bins - lte.NFFT, bins)
            grp = (ks + kmax) // group_sc
            self.pil[l] = dict(sel=sel, ks=ks, bins=bins, grp=grp,
                               rot=np.exp(2j * np.pi * bsig * self.BACKOFF / lte.NFFT).astype(np.complex64),
                               order=np.argsort(ks))
        self.crs = {(ns, l): lte.crs_symbols(cell, ns, l)[self.pil[l]["sel"]].astype(np.complex64)
                    for ns in range(20) for l in (0, 4)}
        # physical subcarrier index of each group's centre -> frequency offset from the LTE carrier
        centres = (np.arange(self.ngroups) * group_sc - kmax) + (group_sc - 1) / 2
        self.freq_offsets = centres * 15e3
        self.cnt = np.zeros(self.ngroups)
        for l in (0, 4):
            self.cnt += np.bincount(self.pil[l]["grp"], minlength=self.ngroups)
        self.prev_hyp = 0
        # complex channel on all port-0 pilots, both patterns interleaved (3-subcarrier = 45 kHz grid,
        # with LTE's unused DC subcarrier making a 1-subcarrier step at 0)
        allk = np.concatenate([self.pil[0]["ks"], self.pil[4]["ks"]])
        self.pilot_order = np.argsort(allk)
        ks = allk[self.pilot_order]
        self.pilot_k = ks
        self.pilot_f = np.where(ks >= 0, ks + 1, ks) * 15e3          # Hz from the LTE carrier
        self.last_H = None

    def process(self, x6: np.ndarray):
        x6 = x6 - x6.mean()
        x = lte.to_lte_rate(x6, self.shift)
        cfo = cfo_cp(x)
        x = (x * np.exp(-2j * np.pi * cfo / lte.FS * np.arange(len(x)))).astype(np.complex64)
        L = 38400
        seg = x[: L + 600 + lte.NFFT]
        c = np.abs(fftconvolve(seg, self.pss_t, "valid"))
        win = c[600: 600 + L]
        p = int(np.argmax(win)) + 600
        pss_snr = float(win.max() / (np.median(win) + 1e-12))
        s0 = p - 3328                                   # start of slot 0 or slot 10
        j0 = -((s0) // lte.SLOT)                        # earliest whole slot in the chunk
        Ysyms = []                                      # (j, l, Y on pilots)
        j = j0
        while True:
            st = s0 + j * lte.SLOT
            if st + lte.SLOT > len(x):
                break
            for l in (0, 4):
                pos = st + lte.SYM_START[l] + lte.SYM_LEN[l] - lte.NFFT - self.BACKOFF
                Y = np.fft.fft(x[pos: pos + lte.NFFT])
                d = self.pil[l]
                Ysyms.append((j, l, Y[d["bins"]] * d["rot"]))
            j += 1
        best = None
        for hyp in (0, 10):
            Hs, num, den = [], 0.0, 0.0
            for j, l, Yp in Ysyms:
                H = Yp / self.crs[((j + hyp) % 20, l)]
                Ho = H[self.pil[l]["order"]]
                num += np.abs(np.sum(Ho[1:] * np.conj(Ho[:-1])))
                den += np.sum(np.abs(Ho) ** 2)
                Hs.append((l, H))
            coh = num / (den + 1e-20)
            if best is None or coh > best[0]:
                best = (coh, hyp, Hs)
        coh, hyp, Hs = best
        # Coherent average over the ~23 symbols of each pilot pattern: the channel is static over
        # 10 ms, while interference from neighbour cells' traffic on our pilot REs averages away.
        # Each symbol's common phase (LO phase noise, residual CFO) is aligned first.
        pw = np.zeros(self.ngroups)
        refs = {}
        for l in (0, 4):
            M = np.array([H for ll, H in Hs if ll == l])
            ref = M[0]
            for _ in range(2):
                ph = np.angle(M @ np.conj(ref))
                Mc = M * np.exp(-1j * ph)[:, None]
                ref = Mc.mean(0)
            noise = np.mean(np.abs(Mc - ref) ** 2, axis=0) / len(M)
            refs[l] = ref
            p = np.maximum(np.abs(ref) ** 2 - noise, 1e-12)
            pw += np.bincount(self.pil[l]["grp"], weights=p, minlength=self.ngroups)
        pw /= np.maximum(self.cnt, 1)
        amp = np.sqrt(pw)
        # The two patterns were phase-aligned separately: rotate pattern l=4 onto l=0 using l=0
        # interpolated at the l=4 frequencies (they interleave 3 subcarriers apart).
        k0, k4 = self.pil[0]["ks"], self.pil[4]["ks"]
        o0 = self.pil[0]["order"]
        h0 = refs[0][o0]
        i0 = np.interp(k4, k0[o0], h0.real) + 1j * np.interp(k4, k0[o0], h0.imag)
        r4 = refs[4] * np.exp(-1j * np.angle(np.vdot(i0, refs[4])))
        self.last_H = np.concatenate([refs[0], r4])[self.pilot_order].astype(np.complex64)
        return amp, dict(cfo=round(cfo, 1), pss_snr=round(pss_snr, 1), coherence=round(float(coh), 3),
                         symbols=len(Hs), lock=bool(coh > 0.4 and pss_snr > 6))


class SpectrumCsi:
    """Power in `ngroups` equal sub-bands of the central `usable` fraction of the capture."""

    def __init__(self, samplerate: int = FS_IN, ngroups: int = 64, nfft: int = 1024, avg: int = 24,
                 usable: float = 0.8):
        self.fs, self.nfft, self.avg = samplerate, nfft, avg
        self.need = nfft * avg
        k = np.arange(nfft)
        self.win = (0.5 - 0.5 * np.cos(2 * np.pi * k / nfft)).astype(np.float32)
        keep = int(nfft * usable)
        lo = nfft // 2 - keep // 2
        self.edges = np.linspace(lo, lo + keep, ngroups + 1).astype(int)
        self.ngroups = ngroups
        centres = (self.edges[:-1] + self.edges[1:]) / 2 - nfft / 2
        self.freq_offsets = centres * samplerate / nfft
        self.dc = nfft // 2

    def process(self, x6: np.ndarray):
        x = (x6 - x6.mean())[: self.need].reshape(self.avg, self.nfft)
        P = np.fft.fftshift(np.mean(np.abs(np.fft.fft(x * self.win, axis=1)) ** 2, axis=0))
        P[self.dc - 1: self.dc + 2] = np.nan            # DC spike
        pw = np.array([np.nanmean(P[a:b]) for a, b in zip(self.edges[:-1], self.edges[1:])])
        return np.sqrt(pw), dict(lock=True)


class MotionTracker:
    """Rolling per-channel statistics at the frame rate `fr`.

    rel      amplitude relative to the channel's own 10 s median (percent)
    act      RMS of the 0.3..~5 Hz part of rel over the last `win_s` seconds (percent):
             what a moving body does to that channel
    motion   median over channels of act / quiet baseline (dB).  ~0 dB with nobody moving.
    """

    def __init__(self, ngroups: int, fr: float = 20.0, hist_s: float = 60.0, win_s: float = 2.0):
        self.n, self.fr = ngroups, fr
        self.H = int(hist_s * fr)
        self.buf = np.full((self.H, ngroups), np.nan, np.float32)
        self.i = 0
        self.count = 0
        self.win = int(win_s * fr)
        self.act_hist = np.full((int(60 * fr), ngroups), np.nan, np.float32)
        self.ai = 0
        self.baseline = None               # locked by calibrate()
        self.cal_until = None
        self.cal_acc: list = []
        self.motion_hist: list = []

    def reset(self, ngroups: int | None = None):
        self.__init__(ngroups or self.n, self.fr)

    def calibrate(self, seconds: float = 10.0):
        self.cal_until = time.time() + seconds
        self.cal_acc = []

    def clear_calibration(self):
        self.baseline = None
        self.cal_until = None

    def _last(self, n):
        n = min(n, self.count, self.H)
        idx = (self.i - n + np.arange(n)) % self.H
        return self.buf[idx]

    def push(self, amp: np.ndarray):
        self.buf[self.i % self.H] = amp
        self.i = (self.i + 1) % self.H
        self.count += 1
        recent = self._last(int(10 * self.fr))
        med = np.nanmedian(recent, axis=0)
        rel = (amp / med - 1) * 100
        w = self._last(self.win + int(self.fr))                     # 1 s extra for the trend filter
        act = np.zeros(self.n)
        if len(w) > int(self.fr):
            r = w / med - 1
            k3 = np.ones(3) / 3
            kt = np.ones(int(self.fr)) / int(self.fr)
            sm = np.apply_along_axis(lambda v: np.convolve(v, k3, "same"), 0, r)
            tr = np.apply_along_axis(lambda v: np.convolve(v, kt, "same"), 0, r)
            hp = (sm - tr)[int(self.fr) // 2: -int(self.fr) // 2 or None]
            hp = hp[-self.win:]
            act = np.sqrt(np.nanmean(hp ** 2, axis=0)) * 100
        self.act_hist[self.ai % len(self.act_hist)] = act
        self.ai += 1
        if self.cal_until is not None:
            if time.time() < self.cal_until:
                self.cal_acc.append(act)
            else:
                if self.cal_acc:
                    self.baseline = np.maximum(np.median(np.array(self.cal_acc), axis=0), 1e-3)
                self.cal_until = None
        if self.baseline is not None:
            base = self.baseline
        else:   # automatic: quiet level = 20th percentile of the last minute
            h = self.act_hist[: min(self.ai, len(self.act_hist))]
            base = np.maximum(np.nanpercentile(h, 20, axis=0), 1e-3) if len(h) > self.fr * 3 else np.maximum(act, 1e-3)
        ratio = act / base
        motion = float(10 * np.log10(np.nanmedian(ratio) + 1e-9) * 2)   # amplitude ratio in dB
        return rel, act, ratio, motion

    def fluctuation_spectrum(self, seconds: float = 6.4):
        n = int(seconds * self.fr)
        w = self._last(n)
        if len(w) < n:
            return None
        r = w / np.nanmedian(w, axis=0) - 1
        r = r - r.mean(axis=0)
        r = np.nan_to_num(r)
        P = np.abs(np.fft.rfft(r * np.hanning(n)[:, None], axis=0)) ** 2
        f = np.fft.rfftfreq(n, 1 / self.fr)
        p = np.median(P, axis=1)
        return f, 10 * np.log10(p + 1e-12)
