"""Is body motion visible at all?  Compare 'moving' vs 'still' halves of a capture (and an empty control).

    python analyze_motion.py cap_march1.bin [cap_control1.bin]

For every channel feature (see analyze_vitals.features) we compare the RMS in 0.3-5 Hz during the
first half (marching) with the second half (standing still).  A micro-Doppler spectrogram of the
port-ratio z0/z1 (which cancels the receiver LO phase noise) shows moving limbs as spread around 0 Hz.
"""
from __future__ import annotations

import json, os, sys
import numpy as np
from scipy.signal import stft
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import analyze_vitals as av


def halves(cap):
    t, Z, P, _ = av.extract(cap)
    tg, F = av.features(t, Z, P)
    dur = tg[-1]
    m = (tg > 2) & (tg < dur / 2 - 1)
    s = (tg > dur / 2 + 2) & (tg < dur - 1)
    return t, Z, tg, F, m, s


def main():
    cap = sys.argv[1]; ctrl = sys.argv[2] if len(sys.argv) > 2 else None
    t, Z, tg, F, m, s = halves(cap)
    C = halves(ctrl) if ctrl else None
    res = {}
    print(f"{'feature':34s} {'march':>9s} {'still':>9s} {'ratio dB':>9s} {'control':>9s}")
    for k, v in F.items():
        hp = av.bp(v, 0.3, 5.0)
        rm, rs = np.sqrt(np.mean(hp[m] ** 2)), np.sqrt(np.mean(hp[s] ** 2))
        rc = None
        if C:
            hc = av.bp(C[3][k], 0.3, 5.0); rc = float(np.sqrt(np.mean(hc[(C[2] > 2) & (C[2] < C[2][-1] - 1)] ** 2)))
        res[k] = dict(rms_moving=float(rm), rms_still=float(rs), ratio_db=float(20 * np.log10(rm / rs)), rms_control=rc)
        print(f"{k:34s} {rm:9.4f} {rs:9.4f} {20 * np.log10(rm / rs):+9.1f} {rc if rc is not None else float('nan'):9.4f}")
    json.dump(res, open(cap[:-4] + "_motion.json", "w"), indent=1)

    # micro-Doppler of z0/z1 at 100 Hz
    r = Z[:, 0] / Z[:, 1]
    r = r / np.abs(np.median(r))
    n = len(r) // 20
    r100 = r[: n * 20].reshape(n, 20).mean(1)
    r100 = r100 - np.convolve(r100, np.ones(201) / 201, "same")   # remove static part (2 s running mean)
    f, tt, S = stft(r100, fs=100, nperseg=128, noverlap=112, return_onesided=False)
    S = np.fft.fftshift(np.abs(S) ** 2, axes=0); f = np.fft.fftshift(f)

    keys = ["power port 0", "power port 1", "|z0/z1|", "phase z0/z1 (rad)"]
    fig, ax = plt.subplots(len(keys) + 1, 1, figsize=(13, 2.3 * (len(keys) + 1)), sharex=True)
    for a, k in zip(ax, keys):
        a.plot(tg, av.bp(F[k], 0.3, 5.0), lw=0.7)
        a.axvspan(0, tg[-1] / 2, color="C2", alpha=.1, label="marching")
        a.set_title(f"{k} (0.3-5 Hz): moving/still RMS {res[k]['ratio_db']:+.1f} dB", fontsize=9, loc="left")
        a.grid(alpha=.3)
    ax[0].legend(fontsize=8, loc="upper right")
    Sd = 10 * np.log10(S + 1e-20)
    sel = np.abs(f) <= 25
    ax[-1].pcolormesh(tt + t[0], f[sel], Sd[sel], shading="auto", vmin=np.median(Sd) - 5, vmax=np.median(Sd) + 30, cmap="inferno")
    ax[-1].set_ylabel("Doppler (Hz)"); ax[-1].set_xlabel("time (s)")
    ax[-1].set_title("micro-Doppler of z0/z1 (static part removed)", fontsize=9, loc="left")
    fig.suptitle(os.path.basename(cap)[:-4] + ": march first half, stand still second half", fontsize=11)
    fig.tight_layout(); fig.savefig(cap[:-4] + "_motion.png", dpi=110); plt.close(fig)
    print("plot:", cap[:-4] + "_motion.png")


if __name__ == "__main__":
    main()
