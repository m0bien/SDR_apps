"""Single-channel LTE passive radar via CRS-based channel estimation.

The one antenna receives direct signal + clutter + target echoes from eNB cell 388.
On each CRS resource element of that cell:  H(k, t) = Y(k, t) / r(k, t)
is the sum of all propagation paths (direct, clutter, targets).  OFDM orthogonality
keeps the cell's own data out of those REs, so no data decoding is needed.
Zero-Doppler removal (direct + static clutter) then a 2-D DFT over subcarrier
frequency -> delay and slot time -> Doppler gives the range-Doppler map.

    python rd.py cap_765400_20s.bin            # all CPIs, maps + detections
"""
from __future__ import annotations

import json, os, sys
import numpy as np
from scipy.signal import fftconvolve
from scipy.ndimage import uniform_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lte, sync

C = 299_792_458.0
FC = 765.5e6                       # LTE carrier centre (DC null measured at +100 kHz)
CELL, NID1, NID2 = 388, 129, 1
CPI = 0.5
KMAX = 170                         # use subcarriers within +-2.55 MHz (Airspy passband)
BACKOFF = 8                        # FFT window starts 8 samples into the CP
TAU = np.arange(-3e-6, 22.2e-6, 0.05e-6)     # delay grid (s): 22.2 us = CRS alias period
NDOP = 2048


def timing(x):
    """PSS timing in chunk (sample index of PSS useful part, sub-frame 0) and its SSS score."""
    t = lte.pss_time(NID2)
    seg = x[: 40 * 3840 + 600]
    c = np.abs(fftconvolve(seg, np.conj(t[::-1]), "valid"))
    L = 38400
    fold = c[600: 600 + 2 * L]
    fold = fold[:L] + fold[L:2 * L]
    p = int(np.argmax(fold)) + 600
    # SSS: decide whether p is sub-frame 0 or 5
    s0 = lte.sss_seq(NID1, NID2, False); s5 = lte.sss_seq(NID1, NID2, True)
    sc = [0, 0]
    for q in (p, p + L):
        Yp = sync.centre62(sync.fft_sym(x, q)); Ys = sync.centre62(sync.fft_sym(x, q - 548))
        z = Ys * np.conj(Yp / lte.pss_seq(NID2))
        sc[0] += np.abs(np.dot(s0, z)) if q == p else np.abs(np.dot(s5, z))
        sc[1] += np.abs(np.dot(s5, z)) if q == p else np.abs(np.dot(s0, z))
    return (p if sc[0] >= sc[1] else p + L)


def channel_grid(x, cfo):
    """Return per (port, l) arrays H[t, k], phys freq (Hz), slot times (s)."""
    p_sf0 = timing(x)
    drift = -cfo / FC                       # sample-clock error (same oscillator as LO)
    f0 = p_sf0 - 3328                       # start of slot 0 in this chunk
    while f0 - lte.SLOT >= 0:               # walk back to earliest slot in chunk, track ns
        f0 -= lte.SLOT * 20
    out = {}
    for port in (0, 1):
        for l in (0, 4):
            k = lte.crs_positions(CELL, l, port)
            sel = np.abs(k) <= KMAX
            ks = k[sel]
            bins = lte.signed_to_bin(ks)
            phys = np.where(ks >= 0, ks + 1, ks)           # physical subcarrier index
            out[(port, l)] = dict(phys=phys * 15e3, sel=sel, bins=bins, H=[], t=[])
    nslots = int(CPI / 0.5e-3)
    j = 0
    while True:
        s_nom = f0 + j * lte.SLOT
        j += 1
        if s_nom < 0:
            continue
        ns = (j - 1) % 20
        done = False
        for l in (0, 4):
            pos = (s_nom + lte.SYM_START[l] + lte.SYM_LEN[l] - lte.NFFT - BACKOFF) * (1 + drift)
            ip = int(np.floor(pos)); fr = pos - ip
            if ip + lte.NFFT > len(x):
                done = True; break
            Y = np.fft.fft(x[ip: ip + lte.NFFT])
            r = lte.crs_symbols(CELL, ns, l) if (ns, l) not in _crs_cache else _crs_cache[(ns, l)]
            _crs_cache[(ns, l)] = r
            for port in (0, 1):
                d = out[(port, l)]
                bsig = np.where(d["bins"] > lte.NFFT // 2, d["bins"] - lte.NFFT, d["bins"])
                Hk = Y[d["bins"]] / r[d["sel"]] * np.exp(2j * np.pi * bsig * (BACKOFF + fr) / lte.NFFT)
                d["H"].append(Hk); d["t"].append(pos / lte.FS)
        if done or len(out[(0, 0)]["H"]) >= nslots:
            break
    for d in out.values():
        d["H"] = np.array(d["H"][:nslots]); d["t"] = np.array(d["t"][:nslots])
    return out


_crs_cache: dict = {}


def rd_map(grid, remove_clutter=True):
    """Coherent (over l) / non-coherent (over port) range-Doppler power map."""
    fd = np.fft.fftshift(np.fft.fftfreq(NDOP, 0.5e-3))
    P = np.zeros((len(fd), len(TAU)))
    for port in (0, 1):
        acc = np.zeros((len(fd), len(TAU)), complex)
        for l in (0, 4):
            d = grid[(port, l)]
            H = d["H"].copy(); t = d["t"]
            Hm = H.mean(0)
            # common-phase tracking on the direct path (residual CFO / phase noise)
            ph = np.angle(np.sum(H * np.conj(Hm), axis=1))
            H *= np.exp(-1j * ph)[:, None]
            Hm = H.mean(0)
            wk = np.hanning(len(d["phys"]) + 2)[1:-1]
            E = (wk[:, None] * np.exp(2j * np.pi * np.outer(d["phys"], TAU)))
            if remove_clutter:
                H = H - Hm
            R = H @ E                                              # (time, delay)
            wt = np.hanning(len(t))[:, None]
            D = np.fft.fftshift(np.fft.fft(R * wt, NDOP, axis=0), axes=0)
            D *= np.exp(-2j * np.pi * fd * (t[0]))[:, None]
            acc += D
        P += np.abs(acc) ** 2
    return fd, P


def cfar(P, fd, guard=(3, 4), train=(10, 12), thr_db=14.0, min_fd=4.0):
    """2-D cell-averaging CFAR on the power map (Doppler x delay)."""
    g = np.array(guard) * 2 + 1; t = np.array(train) * 2 + 1
    tot = uniform_filter(P, size=t, mode="wrap") * t[0] * t[1]
    gs = uniform_filter(P, size=g, mode="wrap") * g[0] * g[1]
    noise = (tot - gs) / (t[0] * t[1] - g[0] * g[1])
    snr = P / noise
    from scipy.ndimage import maximum_filter
    pk = (snr > 10 ** (thr_db / 10)) & (P == maximum_filter(P, size=(7, 9))) & (np.abs(fd)[:, None] > min_fd)
    ii, jj = np.nonzero(pk)
    return [(int(i), int(j), float(10 * np.log10(snr[i, j])), float(10 * np.log10(P[i, j]))) for i, j in zip(ii, jj)]


def main(cap):
    out = os.path.dirname(os.path.abspath(cap))
    nsec = os.path.getsize(cap) / 4 / lte.FS_IN
    starts = np.arange(0.2, nsec - CPI - 0.05, CPI)
    dets, floors = [], []
    dop_prof, dop_prof_all, rng_prof = [], [], []
    first = None
    for ci, t0 in enumerate(starts):
        x6 = lte.load_raw(cap, t0, CPI + 0.03); x6 -= x6.mean()
        x = lte.to_lte_rate(x6, 100e3)
        cfo = sync.cfo_cp(x)
        x = x * np.exp(-2j * np.pi * cfo / lte.FS * np.arange(len(x))).astype(np.complex64)
        grid = channel_grid(x, cfo)
        fd0, P0 = rd_map(grid, remove_clutter=False)
        fd, P = rd_map(grid)
        ref = P0.max(); P = P / ref; P0 = P0 / ref
        Pdb = 10 * np.log10(P + 1e-30)
        far = np.abs(fd) > 20
        floors.append(float(np.median(Pdb[far])))
        mov = np.abs(fd) > 4
        dop_prof.append(10 * np.log10(P[:, TAU < 3e-6].max(1) + 1e-30))        # near range (<0.9 km)
        dop_prof_all.append(10 * np.log10(P.max(1) + 1e-30))
        rng_prof.append(10 * np.log10(P[mov].max(0) + 1e-30))
        dd = cfar(P, fd)
        for i, j, snr, lev in dd:
            dets.append(dict(t=float(t0 + CPI / 2), cpi=ci, doppler_hz=float(fd[i]), delay_us=float(TAU[j] * 1e6),
                             bistatic_km=float(TAU[j] * C / 1e3), snr_db=snr, level_db=lev))
        print(f"CPI {ci:2d} t={t0:5.2f}s cfo={cfo:7.1f}  floor={floors[-1]:6.1f} dB  dets={len(dd)}", flush=True)
        if ci in (0, len(starts) // 2):
            plot_map(fd0, P0, os.path.join(out, f"rd_raw_cpi{ci:02d}.png"),
                     f"Range-Doppler BEFORE clutter removal (CPI {ci}, t={t0:.1f} s)")
            plot_map(fd, P, os.path.join(out, f"rd_cpi{ci:02d}.png"),
                     f"Range-Doppler after zero-Doppler removal (CPI {ci}, t={t0:.1f} s)", dd)
        if first is None:
            first = (fd, P)
    json.dump(dict(cpi_s=CPI, floors_db=floors, detections=dets), open(os.path.join(out, "detections.json"), "w"), indent=1)
    plot_dets(dets, starts, os.path.join(out, "detections.png"))
    np.savez(os.path.join(out, "profiles.npz"), fd=fd, tau=TAU, t=starts + CPI / 2,
             dop_near=np.array(dop_prof), dop_all=np.array(dop_prof_all), rng=np.array(rng_prof))
    plot_waterfalls(os.path.join(out, "profiles.npz"), os.path.join(out, "waterfalls.png"))
    print("median floor rel. direct (dB):", np.median(floors), " detections:", len(dets))


def plot_map(fd, P, path, title, dets=None):
    km = TAU * C / 1e3
    Pdb = 10 * np.log10(P + 1e-30)
    s = np.abs(fd) <= 400
    fig, ax = plt.subplots(figsize=(10, 6))
    vmax = np.max(Pdb[s]); fl = np.median(Pdb[s])
    im = ax.imshow(Pdb[s], origin="lower", aspect="auto", extent=[km[0], km[-1], fd[s][0], fd[s][-1]],
                   vmin=fl - 3, vmax=max(fl + 35, vmax), cmap="viridis")
    fig.colorbar(im, label="Power rel. direct signal (dB)")
    if dets:
        for i, j, snr, lev in dets:
            if abs(fd[i]) <= 400:
                ax.plot(km[j], fd[i], "o", mfc="none", mec="r", ms=10)
    ax.set_xlabel("Bistatic range difference (km)  [aliases every 6.66 km]"); ax.set_ylabel("Doppler (Hz)")
    ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_waterfalls(npz, path):
    z = np.load(npz)
    fd, t, km = z["fd"], z["t"], z["tau"] * C / 1e3
    s = np.abs(fd) <= 300
    fig, ax = plt.subplots(1, 3, figsize=(15, 6), sharey=True)
    for a, key, ttl in ((ax[0], "dop_near", "Doppler vs time, range < 0.9 km"),
                        (ax[1], "dop_all", "Doppler vs time, all ranges")):
        Z = z[key][:, s]
        fl = np.median(Z)
        im = a.imshow(Z, origin="lower", aspect="auto", extent=[fd[s][0], fd[s][-1], t[0], t[-1]],
                      vmin=fl - 2, vmax=fl + 20, cmap="inferno")
        a.set_xlabel("Doppler (Hz)"); a.set_title(ttl)
    ax[0].set_ylabel("Time (s)")
    Z = z["rng"]; fl = np.median(Z)
    im = ax[2].imshow(Z, origin="lower", aspect="auto", extent=[km[0], km[-1], t[0], t[-1]],
                      vmin=fl - 2, vmax=fl + 20, cmap="inferno")
    ax[2].set_xlabel("Bistatic range (km, mod 6.66)"); ax[2].set_title("Range vs time (|Doppler| > 4 Hz)")
    fig.colorbar(im, ax=ax, label="Max power rel. direct (dB)")
    fig.savefig(path, dpi=120); plt.close(fig)


def plot_dets(dets, starts, path):
    fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    if dets:
        t = [d["t"] for d in dets]; f = [d["doppler_hz"] for d in dets]; r = [d["bistatic_km"] for d in dets]
        s = [d["snr_db"] for d in dets]
        sc = ax[0].scatter(t, f, c=s, cmap="plasma", s=18, vmin=14, vmax=30)
        ax[1].scatter(t, r, c=s, cmap="plasma", s=18, vmin=14, vmax=30)
        fig.colorbar(sc, ax=ax, label="CFAR SNR (dB)")
    ax[0].set_ylabel("Doppler (Hz)"); ax[0].grid(alpha=.3); ax[0].set_ylim(-1000, 1000)
    ax[1].set_ylabel("Bistatic range (km, mod 6.66)"); ax[1].set_xlabel("Time (s)"); ax[1].grid(alpha=.3)
    ax[0].set_title("CFAR detections per 0.5 s CPI (a real mover shows up as a continuous track)")
    fig.savefig(path, dpi=130); plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "cap_765400_20s.bin")
