"""Capture IQ from the Airspy Mini with airspy_rx.

    python capture.py scan                    # stitched PSD 752-790 MHz -> scan.png, scan.json
    python capture.py iq --freq 770 --sec 2   # 6 MSPS INT16 IQ -> iq_770.000MHz.npy
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(os.environ["LOCALAPPDATA"], "Programs", "airspy-tools",
                     "airspy_host_tools_win32_x86_x64_v1_0_10", "x64")
RX = os.path.join(TOOLS, "airspy_rx.exe")
FS = 6_000_000
SKIP = 0.15  # seconds discarded at start (tuner/AGC settle)


def grab(freq_mhz: float, seconds: float, gain: int) -> np.ndarray:
    n = int((seconds + SKIP) * FS)
    path = os.path.join(HERE, "_raw.bin")
    cmd = [RX, "-r", path, "-f", f"{freq_mhz:.6f}", "-a", str(FS), "-t", "2",
           "-g", str(gain), "-n", str(n)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60 + seconds * 4)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        sys.exit(f"airspy_rx failed:\n{r.stdout}\n{r.stderr}")
    raw = np.fromfile(path, dtype=np.int16)
    os.remove(path)
    iq = (raw[0::2].astype(np.float32) + 1j * raw[1::2].astype(np.float32)).astype(np.complex64)
    return iq[int(SKIP * FS):], raw


def psd(x: np.ndarray, nfft: int = 4096):
    nseg = len(x) // nfft
    w = np.hanning(nfft).astype(np.float32)
    X = np.fft.fftshift(np.fft.fft(x[: nseg * nfft].reshape(nseg, nfft) * w, axis=1), axes=1)
    p = (np.abs(X) ** 2).mean(0) / (w ** 2).sum()
    f = np.fft.fftshift(np.fft.fftfreq(nfft, 1 / FS))
    return f, 10 * np.log10(p + 1e-12)


def cmd_scan(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    centers = np.arange(754.0, 790.0, 4.0)
    F, P = [], []
    for c in centers:
        x, raw = grab(c, 0.2, a.gain)
        f, p = psd(x - x.mean())
        keep = np.abs(f) <= 2.0e6  # use the flat middle 4 MHz of each 6 MHz capture
        F.append(c + f[keep] / 1e6)
        P.append(p[keep])
        print(f"{c:7.1f} MHz  max|int16|={np.abs(raw).max():5d}  median PSD={np.median(p[keep]):6.1f} dB")
    F = np.concatenate(F); P = np.concatenate(P)
    o = np.argsort(F); F, P = F[o], P[o]
    # smooth 200 kHz, find strongest plateau and its -6 dB edges
    k = max(1, int(0.2e6 / (FS / 4096)))
    Ps = np.convolve(P, np.ones(k) / k, mode="same")
    floor = np.percentile(Ps, 10)
    i = int(np.argmax(Ps))
    thr = Ps[i] - 6
    lo = i
    while lo > 0 and Ps[lo] > thr: lo -= 1
    hi = i
    while hi < len(Ps) - 1 and Ps[hi] > thr: hi += 1
    res = dict(peak_mhz=float(F[i]), edge_lo=float(F[lo]), edge_hi=float(F[hi]),
               center_mhz=float((F[lo] + F[hi]) / 2), bw_mhz=float(F[hi] - F[lo]),
               peak_db=float(Ps[i]), floor_db=float(floor), gain=a.gain)
    print(json.dumps(res, indent=1))
    json.dump(res, open(os.path.join(HERE, "scan.json"), "w"), indent=1)
    plt.figure(figsize=(11, 4))
    plt.plot(F, P, lw=0.4, color="0.6")
    plt.plot(F, Ps, lw=1.2)
    plt.axvspan(res["edge_lo"], res["edge_hi"], alpha=0.12, color="C1",
                label=f"strongest block {res['edge_lo']:.2f}-{res['edge_hi']:.2f} MHz")
    plt.xlabel("Frequency (MHz)"); plt.ylabel("PSD (dB, arb.)"); plt.grid(alpha=0.3)
    plt.title("Airspy Mini scan, stitched 4 MHz slices"); plt.legend()
    plt.tight_layout(); plt.savefig(os.path.join(HERE, "scan.png"), dpi=130)


def cmd_iq(a):
    x, raw = grab(a.freq, a.sec, a.gain)
    full = np.abs(raw).max()
    clip = np.mean(np.abs(raw) >= 2040)
    print(f"samples={len(x)} max|int16|={full} frac>=2040: {clip:.2e} rms={np.sqrt(np.mean(np.abs(x)**2)):.1f}")
    out = os.path.join(HERE, f"iq_{a.freq:.3f}MHz.npy")
    np.save(out, x)
    json.dump(dict(freq_mhz=a.freq, fs=FS, gain=a.gain, seconds=a.sec, max_int16=int(full)),
              open(out.replace(".npy", ".json"), "w"))
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("scan"); s.add_argument("--gain", type=int, default=12)
    s.set_defaults(fn=cmd_scan)
    q = sp.add_parser("iq"); q.add_argument("--freq", type=float, required=True)
    q.add_argument("--sec", type=float, default=2.0); q.add_argument("--gain", type=int, default=12)
    q.set_defaults(fn=cmd_iq)
    a = ap.parse_args(); a.fn(a)
