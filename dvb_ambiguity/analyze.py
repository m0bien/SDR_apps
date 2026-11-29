"""Self-ambiguity analysis of a captured IQ file (passive-radar illuminator check).

    python analyze.py iq_765.400MHz.npy

Writes PNGs + results.json next to the input.
Delay -> bistatic range difference: R = c * tau  (one sample at 6 MSPS = 50 m).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = 299_792_458.0
FS = 6_000_000
DB = lambda v: 20 * np.log10(np.abs(v) + 1e-30)


def local_peaks(m: np.ndarray, excl, n=12, nb=2):
    """Top-n local maxima of a 2-D magnitude map; excl(i,j)->True to skip (main lobe)."""
    from scipy.ndimage import maximum_filter
    mx = maximum_filter(m, size=2 * nb + 1, mode="nearest")
    cand = np.argwhere((m == mx) & (m > 0))
    vals = m[cand[:, 0], cand[:, 1]]
    out = []
    for k in np.argsort(vals)[::-1]:
        i, j = cand[k]
        if excl(i, j):
            continue
        out.append((int(i), int(j), float(vals[k])))
        if len(out) >= n:
            break
    return out


def main(path):
    out = os.path.dirname(os.path.abspath(path))
    meta = json.load(open(path.replace(".npy", ".json")))
    fc = meta["freq_mhz"]
    x = np.load(path).astype(np.complex64)
    x -= x.mean()                                  # remove Airspy DC/LO residue
    x /= np.sqrt(np.mean(np.abs(x) ** 2))
    N = len(x)
    res = dict(file=os.path.basename(path), center_mhz=fc, fs=FS, seconds=N / FS,
               range_bin_m=C / FS)
    tag = f"{fc:.1f} MHz"

    # ---------------- 1. spectrum ----------------
    nfft = 8192
    seg = x[: (N // nfft) * nfft].reshape(-1, nfft)
    w = np.hanning(nfft).astype(np.float32)
    S = np.fft.fftshift((np.abs(np.fft.fft(seg * w, axis=1)) ** 2).mean(0))
    f = np.fft.fftshift(np.fft.fftfreq(nfft, 1 / FS))
    SdB = 10 * np.log10(S / S.max())
    occ = f[SdB > -10]
    res["occupied_slice_mhz"] = [float(fc + occ.min() / 1e6), float(fc + occ.max() / 1e6)]

    tf = np.arange(0, 6, 0.01)
    Rf = np.abs(np.exp(2j * np.pi * np.outer(tf, f / FS)) @ S); Rf /= Rf[0]
    res["range_res_3db_interp_m"] = float(2 * tf[np.argmax(Rf < 10 ** (-3 / 20))] * C / FS)

    # ---------------- 2. wide zero-Doppler autocorrelation (FFT, full capture) ----------------
    T1 = min(N, 2 ** 23)
    X = np.fft.fft(x[:T1], 2 * T1)
    P = np.abs(X) ** 2
    r = np.fft.ifft(P)[: T1 // 2]
    r = np.abs(r) / np.abs(r[0])
    # whitened (flat spectrum inside the passband, Hann taper) version
    fr = np.fft.fftfreq(2 * T1, 1 / FS)
    k = 4001
    Psm = np.convolve(P, np.ones(k) / k, mode="same")
    band = np.abs(fr) < 0.47 * FS
    W = np.zeros_like(P)
    W[band] = (0.5 + 0.5 * np.cos(np.pi * fr[band] / (0.47 * FS)))
    rw = np.fft.ifft(P / (Psm + 1e-9) * W)[: T1 // 2]
    rw = np.abs(rw) / np.abs(rw[0])
    lag = np.arange(T1 // 2)
    # strongest structured peak beyond the main lobe (e.g. cyclic prefix -> useful symbol time Tu)
    j0 = 20
    jpk = j0 + int(np.argmax(r[j0:200_000]))
    res["zero_doppler_strongest_peak"] = dict(lag_samples=int(jpk), lag_us=jpk / FS * 1e6,
                                              bistatic_km=jpk * C / FS / 1e3, level_db=float(DB(r[jpk])))
    # list periodic peaks
    from scipy.signal import find_peaks
    pk, _ = find_peaks(DB(r[:200_000]), height=-40, distance=50)
    pk = pk[pk >= j0]
    pk = pk[np.argsort(r[pk])[::-1][:12]]
    res["zero_doppler_peaks"] = [dict(lag_samples=int(p), lag_us=round(p / FS * 1e6, 2),
                                      bistatic_km=round(p * C / FS / 1e3, 2),
                                      level_db=round(float(DB(r[p])), 1)) for p in sorted(pk)]

    # ---------------- 3. fine direct AF near origin ----------------
    D, Tint, B = 200, 0.5, 2000           # +-200 samples (+-10 km), 0.5 s, block-sum 2000 -> +-1500 Hz
    n0 = int(0.2 * FS); L = int(Tint * FS)
    ref = x[n0: n0 + L]
    nb = L // B
    nf = 4 * nb
    fd = np.fft.fftshift(np.fft.fftfreq(nf, B / FS))
    keepf = np.abs(fd) <= 500
    fd = fd[keepf]
    taus = np.arange(-D, D + 1)
    A = np.empty((len(taus), keepf.sum()), np.float32)
    Ar = np.empty_like(A)
    hw = np.hanning(nb).astype(np.float32)
    for i, t in enumerate(taus):
        p = ref * np.conj(x[n0 - t: n0 - t + L])
        q = p[: nb * B].reshape(nb, B).sum(1)
        Ar[i] = np.abs(np.fft.fftshift(np.fft.fft(q, nf)))[keepf]       # textbook (rectangular) AF
        A[i] = np.abs(np.fft.fftshift(np.fft.fft(q * hw, nf)))[keepf]   # Hann-tapered Doppler (as used in practice)
    Ar /= Ar.max()
    A /= A.max()
    # rectangular-window PSLR (dominated by the sinc Doppler sidelobe at ~1.43/T)
    ir = int(np.argmax(Ar.max(1))); jr = int(np.argmax(Ar[ir]))
    lo_ = jr
    while lo_ > 0 and Ar[ir, lo_ - 1] < Ar[ir, lo_]: lo_ -= 1
    hi_ = jr
    while hi_ < Ar.shape[1] - 1 and Ar[ir, hi_ + 1] < Ar[ir, hi_]: hi_ += 1
    Arm = Ar.copy(); Arm[ir - 1: ir + 2, lo_: hi_ + 1] = 0
    res["fine_map_rect_window_pslr_db"] = float(-DB(Arm.max()))
    i0 = int(np.argmax(A.max(1))); j0f = int(np.argmax(A[i0]))
    # main lobe: -3 dB widths
    rc = A[:, j0f]; dc = A[i0]
    def width(v, c, th):
        lo = c
        while lo > 0 and v[lo] > th: lo -= 1
        hi = c
        while hi < len(v) - 1 and v[hi] > th: hi += 1
        return lo, hi
    lo, hi = width(rc, i0, 10 ** (-3 / 20)); res["range_res_3db_m"] = float((hi - lo - 1) * C / FS)
    lo, hi = width(dc, j0f, 10 ** (-3 / 20)); res["doppler_res_3db_hz"] = float((hi - lo - 1) * (fd[1] - fd[0]))
    # main lobe exclusion = first nulls/minima
    rl, rh = width(rc, i0, 0.5 * rc.min() + 1e-3 if rc.min() > 0 else 1e-3)
    def first_min(v, c):
        lo = c
        while lo > 0 and v[lo - 1] < v[lo]: lo -= 1
        hi = c
        while hi < len(v) - 1 and v[hi + 1] < v[hi]: hi += 1
        return lo, hi
    rl, rh = first_min(rc, i0); dl, dh = first_min(dc, j0f)
    excl = lambda i, j: rl <= i <= rh and dl <= j <= dh
    peaks_f = local_peaks(A, excl, n=10)
    side = peaks_f[0][2]
    res["fine_map"] = dict(delay_span_km=[-D * C / FS / 1e3, D * C / FS / 1e3], doppler_span_hz=[-500, 500],
                           integration_s=Tint, doppler_bin_hz=float(fd[1] - fd[0]),
                           pslr_db=float(-DB(side)),
                           top_sidelobes=[dict(bistatic_km=round(taus[i] * C / FS / 1e3, 3),
                                               doppler_hz=round(float(fd[j]), 1), level_db=round(float(DB(v)), 1))
                                          for i, j, v in peaks_f])
    # range-cut-only and Doppler-cut-only PSLR
    rmask = np.ones(len(rc), bool); rmask[rl:rh + 1] = False
    dmask = np.ones(len(dc), bool); dmask[dl:dh + 1] = False
    res["zero_doppler_cut_pslr_db"] = float(-DB(rc[rmask].max()))
    res["zero_delay_cut_pslr_db"] = float(-DB(dc[dmask].max()))
    # average sidelobe floor
    res["fine_map_median_floor_db"] = float(np.median(DB(A)))

    # ---------------- 4. wide AF via batches (0..M delay, +-fs/2M Doppler) ----------------
    M = 8192
    K = N // M - 2
    Rk = np.empty((K, M), np.complex64)
    for kk in range(K):
        s = (kk + 1) * M
        a = np.zeros(2 * M, np.complex64); a[:M] = x[s: s + M]
        b = x[s - M: s + M]
        c = np.fft.ifft(np.fft.fft(a) * np.conj(np.fft.fft(b)))
        Rk[kk] = c[M: 2 * M]            # tau = 0..M-1
    Wd = np.fft.fftshift(np.fft.fft(Rk * np.hanning(K)[:, None].astype(np.float32), axis=0), axes=0)   # Doppler x delay
    Wm = np.abs(Wd).astype(np.float32); Wm /= Wm.max()
    fdw = np.fft.fftshift(np.fft.fftfreq(K, M / FS))
    jz = int(np.argmin(np.abs(fdw)))
    exclw = lambda i, j: abs(i - jz) <= 3 and j <= 3
    peaks_w = local_peaks(Wm, exclw, n=15, nb=3)
    res["wide_map"] = dict(delay_span_km=[0, M * C / FS / 1e3], doppler_span_hz=[float(fdw[0]), float(fdw[-1])],
                           doppler_bin_hz=float(fdw[1] - fdw[0]), integration_s=K * M / FS,
                           pslr_db=float(-DB(peaks_w[0][2])),
                           top_sidelobes=[dict(delay_us=round(j / FS * 1e6, 2), bistatic_km=round(j * C / FS / 1e3, 2),
                                               doppler_hz=round(float(fdw[i]), 1), level_db=round(float(DB(v)), 1))
                                          for i, j, v in peaks_w])

    # ---------------- 5. zero-delay Doppler cut, wide (FFT of |x|^2) ----------------
    e = np.abs(x) ** 2
    Bz = 100
    ez = e[: (N // Bz) * Bz].reshape(-1, Bz).sum(1)
    Ez = np.abs(np.fft.fftshift(np.fft.fft(ez * np.hanning(len(ez)))))
    fz = np.fft.fftshift(np.fft.fftfreq(len(ez), Bz / FS))
    Ez /= Ez.max()
    keepz = np.abs(fz) <= 3000
    pz, _ = find_peaks(DB(Ez[keepz]), distance=20)
    fzk = fz[keepz]; Ezk = Ez[keepz]
    pz = pz[np.abs(fzk[pz]) > 2]
    pz = pz[np.argsort(Ezk[pz])[::-1][:10]]
    res["zero_delay_wide_lines"] = [dict(doppler_hz=round(float(fzk[p]), 1), level_db=round(float(DB(Ezk[p])), 1))
                                    for p in sorted(pz, key=lambda p: fzk[p])]

    # ---------------- 6. power envelope (time structure) ----------------
    Bt = 60  # 10 us bins
    pt = e[: (N // Bt) * Bt].reshape(-1, Bt).mean(1)

    # ================= plots =================
    fig, ax = plt.subplots(2, 1, figsize=(11, 7))
    ax[0].plot(fc + f / 1e6, SdB, lw=0.6); ax[0].set_xlabel("Frequency (MHz)"); ax[0].set_ylabel("dB rel. peak")
    ax[0].set_title(f"Captured slice, {tag}, 6 MSPS"); ax[0].grid(alpha=.3); ax[0].set_ylim(-60, 3)
    tt = np.arange(len(pt)) * Bt / FS * 1e3
    s = tt < 30
    ax[1].plot(tt[s], 10 * np.log10(pt[s] + 1e-9), lw=0.5)
    ax[1].set_xlabel("Time (ms)"); ax[1].set_ylabel("Power (dB, 10 µs avg)")
    ax[1].set_title("Power envelope, first 30 ms (frame / symbol structure, load gaps)"); ax[1].grid(alpha=.3)
    for v in np.arange(0, 30, 1): ax[1].axvline(v, color="0.85", lw=0.5, zorder=0)
    fig.tight_layout(); fig.savefig(os.path.join(out, "01_spectrum_time.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))
    km = taus * C / FS / 1e3
    im = ax.imshow(DB(A).T, origin="lower", aspect="auto", extent=[km[0], km[-1], fd[0], fd[-1]],
                   vmin=-50, vmax=0, cmap="viridis")
    fig.colorbar(im, label="|χ| (dB)")
    ax.set_xlabel("Bistatic range difference (km)"); ax.set_ylabel("Doppler (Hz)")
    ax.set_title(f"Self-ambiguity near origin ({Tint} s, Hann Doppler taper), PSLR {res['fine_map']['pslr_db']:.1f} dB")
    fig.tight_layout(); fig.savefig(os.path.join(out, "02_af_fine.png"), dpi=130); plt.close(fig)

    # wide map: max-pool delay axis for display
    pool, dpool = 16, 6   # max-pool so single-cell peaks stay visible
    Kp = (K // dpool) * dpool
    Wv = Wm[:Kp, : (M // pool) * pool].reshape(Kp // dpool, dpool, -1, pool).max(axis=(1, 3))
    fig, ax = plt.subplots(figsize=(11, 6))
    im = ax.imshow(DB(Wv), origin="lower", aspect="auto",
                   extent=[0, M * C / FS / 1e3, fdw[0], fdw[-1]], vmin=-45, vmax=-10, cmap="magma")
    fig.colorbar(im, label="|χ| (dB)")
    for i, j, v in peaks_w[:6]:
        ax.plot(j * C / FS / 1e3, fdw[i], "r+", ms=10)
    ax.set_xlabel("Bistatic range difference (km)  [delay 0 … 1.37 ms]"); ax.set_ylabel("Doppler (Hz)")
    ax.set_title(f"Self-ambiguity, wide view ({K * M / FS:.1f} s), red + = strongest spurious peaks")
    fig.tight_layout(); fig.savefig(os.path.join(out, "03_af_wide.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(3, 1, figsize=(11, 10))
    ax[0].plot(km, DB(rc), label="raw")
    sl = slice(0, D + 1)
    rwf = np.concatenate([rw[1:D + 1][::-1], rw[: D + 1]])
    ax[0].plot(km, DB(rwf), alpha=.8, label="whitened + Hann (reference conditioning)")
    ax[0].set_xlim(km[0], km[-1]); ax[0].set_ylim(-60, 2); ax[0].grid(alpha=.3); ax[0].legend()
    ax[0].set_xlabel("Bistatic range difference (km)"); ax[0].set_ylabel("dB")
    ax[0].set_title(f"Zero-Doppler range cut (near), PSLR {res['zero_doppler_cut_pslr_db']:.1f} dB, "
                    f"-3 dB width {res['range_res_3db_interp_m']:.0f} m")
    lim = 60_000
    ax[1].plot(lag[:lim] * C / FS / 1e3, DB(r[:lim]), lw=0.5, label="raw")
    ax[1].plot(lag[:lim] * C / FS / 1e3, DB(rw[:lim]), lw=0.5, alpha=.7, label="whitened")
    for p in res["zero_doppler_peaks"][:8]:
        ax[1].annotate(f"{p['lag_us']:.0f} µs", (p["bistatic_km"], p["level_db"]), fontsize=7,
                       xytext=(2, 4), textcoords="offset points")
    ax[1].set_ylim(-60, 2); ax[1].grid(alpha=.3); ax[1].legend(loc="upper right")
    ax[1].set_xlabel("Bistatic range difference (km)"); ax[1].set_ylabel("dB")
    ax[1].set_title("Zero-Doppler range cut, wide (0–10 ms delay)")
    ax[2].plot(fz[keepz], DB(Ez[keepz]), lw=0.6)
    ax[2].set_ylim(-60, 2); ax[2].grid(alpha=.3)
    ax[2].set_xlabel("Doppler (Hz)"); ax[2].set_ylabel("dB")
    ax[2].set_title(f"Zero-delay Doppler cut ({N / FS:.1f} s), near-in PSLR (±500 Hz, 0.5 s) "
                    f"{res['zero_delay_cut_pslr_db']:.1f} dB")
    fig.tight_layout(); fig.savefig(os.path.join(out, "04_cuts.png"), dpi=130); plt.close(fig)

    json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
