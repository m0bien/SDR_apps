"""Breathing / heart-rate from the LTE cell-388 channel estimate (CRS pilots), single Airspy antenna.

    python analyze_vitals.py cap_breath_XXXX.bin [cap_control_XXXX.bin]

Pipeline
  1. Every 0.5 ms slot: H(k) = Y(k) / CRS(k) on cell 388's pilots (both eNB ports), reusing
     lte_passive_radar.rd.channel_grid.  One global CFO correction with absolute time, so the
     phase stays continuous across chunks.
  2. Per port: z(t) = sum_k H(k,t) conj(Href(k)) / sum |Href|^2   (~1 + small perturbation).
     A chest 30-50 cm from the antenna adds a reflected/near-field term that moves with breathing.
  3. Features at 20 Hz: |z0|, |z1|, phase(z0), phase(z1), |z0/z1|, phase(z0/z1) (ratio cancels the
     common LO phase noise).  Each is high-passed (0.05 Hz) to remove warm-up drift.
  4. Breathing: 0.1-0.7 Hz band.  Check: its power must DROP during the breath-hold.
     Heart: 0.8-2.2 Hz band, breath-hold window only, compared with the same band in the control.
"""
from __future__ import annotations

import json, os, sys
import numpy as np
from scipy.signal import butter, sosfiltfilt, welch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "lte_passive_radar"))
import lte, sync, rd  # noqa: E402

CHUNK = 0.5
FR = 20.0                      # feature rate (Hz)
SHIFT = 100e3                  # LTE DC at +100 kHz from the 765.4 MHz tune


def _ports_bins():
    d = {}
    for port in (0, 1):
        for l in (0, 4):
            k = lte.crs_positions(rd.CELL, l, port)
            sel = np.abs(k) <= rd.KMAX
            bins = lte.signed_to_bin(k[sel])
            bsig = np.where(bins > lte.NFFT // 2, bins - lte.NFFT, bins)
            d[(port, l)] = (sel, bins, bsig)
    return d


def _chunk(cap, t0, dur, cfo):
    """CFO-corrected 7.68 MSPS samples for [t0-marg, t0+dur+marg) and the absolute index of sample 0."""
    marg = 0.01 if t0 >= 0.01 else 0.0
    tl = t0 - marg
    x6 = lte.load_raw(cap, tl, dur + 2 * 0.01); x6 -= x6.mean()
    x = lte.to_lte_rate(x6, SHIFT)
    x = x * np.exp(-2j * np.pi * cfo * (np.arange(len(x)) / lte.FS + tl)).astype(np.complex64)
    return x, int(round(tl * lte.FS))


def _slot_H(x, a, pos0, ns, PB, crs):
    """Channel on CRS REs for one slot whose start is at absolute (fractional) index pos0."""
    out = {}
    for l in (0, 4):
        pos = pos0 + lte.SYM_START[l] + lte.SYM_LEN[l] - lte.NFFT - rd.BACKOFF - a
        ip = int(np.floor(pos)); fr = pos - ip
        if ip < 0 or ip + lte.NFFT > len(x):
            return None
        Y = np.fft.fft(x[ip: ip + lte.NFFT])
        if (ns, l) not in crs:
            crs[(ns, l)] = lte.crs_symbols(rd.CELL, ns, l)
        r = crs[(ns, l)]
        for port in (0, 1):
            sel, bins, bsig = PB[(port, l)]
            out[(port, l)] = Y[bins] / r[sel] * np.exp(2j * np.pi * bsig * (rd.BACKOFF + fr) / lte.NFFT)
    return out


def extract(cap):
    """Per 0.5 ms slot: coherent sum z_p (vs a reference channel shape) and power P_p, eNB ports 0/1.

    Frame timing is found once; the sample clock is then followed slot by slot using the CFO measured
    in every 0.5 s chunk (Airspy LO and sample clock share one crystal), plus a per-chunk fine delay
    fit, so the timing stays locked for the whole capture and nothing jumps at chunk edges."""
    cache = cap[:-4] + "_feat.npz"
    if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(cap):
        z = np.load(cache)
        return z["t"], z["Z"], z["P"], float(z["cfo"])
    nsec = os.path.getsize(cap) / 4 / lte.FS_IN
    starts = np.arange(0.0, nsec - CHUNK - 0.03, CHUNK)
    # CFO per chunk (CP correlation), smoothed
    cf = []
    for t0 in starts:
        x6 = lte.load_raw(cap, t0 + 0.1, 0.15); x6 -= x6.mean()
        cf.append(sync.cfo_cp(lte.to_lte_rate(x6, SHIFT)))
    cf = np.array(cf)
    cfo = float(np.median(cf[:4]))
    print(f"{os.path.basename(cap)}: {nsec:.1f} s, CFO {cf.min():.0f}..{cf.max():.0f} Hz", flush=True)
    PB = _ports_bins(); crs = {}
    # frame timing at t=0.5 s, with the global CFO
    x, a = _chunk(cap, 0.5, 0.5, cfo)
    pf = rd.timing(x) - 3328 + a                      # absolute index of a slot-0 start
    # walk back to the first frame start >= 600 samples
    pf -= np.floor((pf - 600) / (20 * lte.SLOT)) * 20 * lte.SLOT
    # residual-CFO phase per chunk is removed by mixing with the global cfo; the *clock* drift uses cf
    T, Z, P, D = [], [], [], []
    ref = None
    pos = float(pf); ns = 0
    for ci, t0 in enumerate(starts):
        x, a = _chunk(cap, t0, CHUNK, cfo)
        drift = -cf[ci] / rd.FC
        Hs, ts = [], []
        while pos < (t0 + CHUNK) * lte.FS:
            if pos >= t0 * lte.FS:
                H = _slot_H(x, a, pos, ns, PB, crs)
                if H is not None:
                    Hs.append(H); ts.append(pos / lte.FS)
            pos += lte.SLOT * (1 + drift); ns = (ns + 1) % 20
        if ref is None:                               # reference shape: phase-aligned mean of chunk 1..
            if t0 < 1.0:
                continue
            ref = {}
            for k in Hs[0]:
                h0 = Hs[0][k]
                ref[k] = np.mean([h[k] * np.exp(-1j * np.angle(np.vdot(h0, h[k]))) for h in Hs], 0)
        # fine delay per chunk: linear phase slope of H*conj(ref) vs subcarrier (port 0, both l)
        acc = 0
        for l in (0, 4):
            sel, bins, bsig = PB[(0, l)]
            q = np.mean([h[(0, l)] * np.conj(ref[(0, l)]) for h in Hs], 0)
            order = np.argsort(bsig)
            acc += np.sum(q[order][1:] * np.conj(q[order][:-1]))      # adjacent pilots, 6 subcarriers apart
        delay = -np.angle(acc) / (2 * np.pi * 6) * lte.NFFT     # samples
        D.append(delay)
        delay = float(np.median(D[-7:]))           # interference bursts give wild single estimates
        for h, tt in zip(Hs, ts):
            z = np.zeros(2, complex); pw = np.zeros(2)
            for (port, l), H in h.items():
                bsig = PB[(port, l)][2]
                H = H * np.exp(2j * np.pi * bsig * delay / lte.NFFT)
                e = np.sum(np.abs(ref[(port, l)]) ** 2)
                z[port] += 0.5 * np.vdot(ref[(port, l)], H) / e
                pw[port] += 0.5 * np.sum(np.abs(H) ** 2) / e
            T.append(tt); Z.append(z); P.append(pw)
        if ci % 20 == 0:
            print(f"  t={t0:5.1f}s  cfo={cf[ci]:7.1f}  fine delay={delay:+.2f} smp  |z0|={np.abs(Z[-1][0]):.2f}", flush=True)
    t = np.array(T); Z = np.array(Z); P = np.array(P)
    np.savez(cache, t=t, Z=Z, P=P, cfo=cfo, cf=cf, delay=np.array(D))
    return t, Z, P, cfo


def features(t, Z, P):
    """Slot-rate values -> 20 Hz real features (median per 50 ms bin, robust to interference bursts)."""
    ph = np.unwrap(np.angle(Z), axis=0)
    ratio = Z[:, 0] / Z[:, 1]
    raw = {
        "power port 0": P[:, 0],
        "power port 1": P[:, 1],
        "|z0| (port 0 coherent amplitude)": np.abs(Z[:, 0]),
        "|z1| (port 1 coherent amplitude)": np.abs(Z[:, 1]),
        "phase z0 (rad)": ph[:, 0],
        "phase z1 (rad)": ph[:, 1],
        "|z0/z1|": np.abs(ratio),
        "phase z0/z1 (rad)": np.unwrap(np.angle(ratio)),
    }
    tg = np.arange(t[0], t[-1], 1 / FR)
    b = np.searchsorted(t, np.append(tg, tg[-1] + 1 / FR))
    out = {}
    for k, v in raw.items():
        m = np.array([np.median(v[b[i]:b[i + 1]]) if b[i + 1] > b[i] else np.nan for i in range(len(tg))])
        m = np.interp(np.arange(len(m)), np.flatnonzero(~np.isnan(m)), m[~np.isnan(m)])
        if "phase" not in k:
            m = m / np.median(m) - 1           # fractional amplitude change
        out[k] = m
    return tg + 0.5 / FR, out


def bp(x, lo, hi, fs=FR, order=3):
    if lo <= 0:
        sos = butter(order, hi, "lowpass", fs=fs, output="sos")
    else:
        sos = butter(order, [lo, hi], "bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def band_power(x):
    return float(np.mean(x ** 2))


def spectrum(x, nper=None):
    nper = nper or len(x)
    f, p = welch(x - x.mean(), fs=FR, nperseg=nper, noverlap=nper // 2, nfft=max(4096, nper))
    return f, p


def analyse(cap, meta, label):
    t, Z, P, cfo = extract(cap)
    tg, F = features(t, Z, P)
    hold = meta.get("hold")
    hi = (tg >= hold[0] + 2) & (tg < hold[1] - 1) if hold else np.zeros(len(tg), bool)
    # breathing segment: before the hold (and after it if long enough), skip first/last 2 s
    br = (tg > 2) & (tg < (hold[0] if hold else tg[-1] - 2))
    res = {}
    for k, v in F.items():
        hp = bp(v, 0.05, 3.0)
        b = bp(v, 0.1, 0.7)
        h = bp(v, 0.8, 2.2)
        f, p = spectrum(hp[br])
        sel = (f >= 0.1) & (f <= 0.7)
        noise_sel = (f > 2.5) & (f < 5)
        pk = f[sel][np.argmax(p[sel])]
        r = dict(breath_peak_hz=float(pk), breath_bpm=float(pk * 60),
                 breath_peak_over_hf_db=float(10 * np.log10(p[sel].max() / np.median(p[noise_sel]))),
                 breath_rms=float(np.sqrt(band_power(b[br]))))
        if hi.any():
            r["breath_band_rms_hold"] = float(np.sqrt(band_power(b[hi])))
            r["hold_drop_db"] = float(10 * np.log10(band_power(b[br]) / band_power(b[hi])))
            fh, ph = spectrum(hp[hi])
            s2 = (fh >= 0.8) & (fh <= 2.2)
            r["heart_peak_hz"] = float(fh[s2][np.argmax(ph[s2])])
            r["heart_bpm"] = r["heart_peak_hz"] * 60
            r["heart_peak_over_band_median_db"] = float(10 * np.log10(ph[s2].max() / np.median(ph[s2])))
            r["heart_band_rms_hold"] = float(np.sqrt(band_power(h[hi])))
        res[k] = r
    return dict(t=tg, F=F, hold=hold, br=br, hi=hi, res=res, cfo=cfo, label=label)


def plot(A, C, path):
    keys = list(A["F"].keys())
    fig, ax = plt.subplots(len(keys), 3, figsize=(17, 2.6 * len(keys)),
                           gridspec_kw=dict(width_ratios=[2.6, 1, 1]))
    for i, k in enumerate(keys):
        tg, v = A["t"], A["F"][k]
        a = ax[i, 0]
        a.plot(tg, bp(v, 0.05, 3.0), lw=0.5, color="0.65", label="0.05-3 Hz")
        a.plot(tg, bp(v, 0.1, 0.7), lw=1.4, color="C0", label="breathing band 0.1-0.7 Hz")
        if A["hold"]:
            a.axvspan(*A["hold"], color="C3", alpha=0.12, label="breath hold")
        r = A["res"][k]
        txt = f"breath {r['breath_bpm']:.1f}/min, peak {r['breath_peak_over_hf_db']:.0f} dB"
        if "hold_drop_db" in r:
            txt += f", band power drop in hold {r['hold_drop_db']:+.1f} dB"
        a.set_title(f"{k}:  {txt}", fontsize=9, loc="left")
        if i == 0:
            a.legend(fontsize=7, loc="upper right")
        a.grid(alpha=.3)
        # breathing spectrum
        b = ax[i, 1]
        f, p = spectrum(bp(v, 0.05, 3.0)[A["br"]])
        b.semilogy(f, p, color="C0", label=A["label"])
        if C is not None:
            fc, pc = spectrum(bp(C["F"][k], 0.05, 3.0)[C["br"]])
            b.semilogy(fc, pc, color="0.5", lw=0.8, label="control (empty)")
        b.set_xlim(0, 2.5); b.axvspan(0.1, 0.7, color="C0", alpha=.07); b.grid(alpha=.3)
        b.set_title("spectrum, breathing segment", fontsize=9)
        if i == 0:
            b.legend(fontsize=7)
        # heart-band spectrum during hold
        c = ax[i, 2]
        if A["hi"].any():
            fh, ph = spectrum(bp(v, 0.05, 3.0)[A["hi"]])
            c.semilogy(fh, ph, color="C3", label="breath-hold")
            if C is not None:
                n = A["hi"].sum()
                seg = bp(C["F"][k], 0.05, 3.0)[2 * int(FR): 2 * int(FR) + n]
                fc, pc = spectrum(seg)
                c.semilogy(fc, pc, color="0.5", lw=0.8, label="control, same length")
            c.axvspan(0.8, 2.2, color="C3", alpha=.07)
            c.set_xlim(0, 3); c.grid(alpha=.3)
            c.set_title(f"breath-hold spectrum, max 0.8-2.2 Hz at {r['heart_bpm']:.0f}/min", fontsize=9)
            if i == 0:
                c.legend(fontsize=7)
    for a in ax[-1]:
        a.set_xlabel("Hz")
    ax[-1, 0].set_xlabel("time (s)")
    fig.suptitle(f"{A['label']}: LTE cell 388 channel (CRS) vs time, 765 MHz, single Airspy antenna", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    cap = sys.argv[1]
    ctrl = sys.argv[2] if len(sys.argv) > 2 else None
    meta = json.load(open(cap[:-4] + ".json")) if os.path.exists(cap[:-4] + ".json") else {}
    A = analyse(cap, meta, os.path.basename(cap)[:-4])
    C = None
    if ctrl:
        cm = json.load(open(ctrl[:-4] + ".json")) if os.path.exists(ctrl[:-4] + ".json") else {}
        C = analyse(ctrl, cm, "control")
    png = cap[:-4] + "_vitals.png"
    plot(A, C, png)
    out = dict(capture=os.path.basename(cap), cfo_hz=A["cfo"], hold=A["hold"], features=A["res"],
               control=None if C is None else dict(capture=os.path.basename(ctrl), features=C["res"]))
    json.dump(out, open(cap[:-4] + "_vitals.json", "w"), indent=1)
    for k, r in A["res"].items():
        line = f"{k:26s} breath {r['breath_bpm']:5.1f}/min ({r['breath_peak_over_hf_db']:4.1f} dB)"
        if "hold_drop_db" in r:
            line += f"  hold drop {r['hold_drop_db']:+5.1f} dB  heart-band peak {r['heart_bpm']:5.1f}/min ({r['heart_peak_over_band_median_db']:4.1f} dB)"
        if C is not None:
            line += f"  | control breath-band peak {C['res'][k]['breath_peak_over_hf_db']:4.1f} dB"
        print(line)
    print("plot:", png)


if __name__ == "__main__":
    main()
