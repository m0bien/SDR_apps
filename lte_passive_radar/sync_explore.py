import sys, numpy as np
from scipy.signal import fftconvolve
import lte

CAP = "cap_765400_20s.bin"
x6 = lte.load_raw(CAP, 0.3, 0.05)
x6 -= x6.mean()
# DC null: fine PSD 1 kHz resolution around +100 kHz
N = 6000
seg = x6[: (len(x6) // N) * N].reshape(-1, N)
P = (np.abs(np.fft.fft(seg * np.hanning(N), axis=1)) ** 2).mean(0)
f = np.fft.fftfreq(N, 1 / lte.FS_IN)
sel = (f > 60e3) & (f < 140e3)
Ps = np.convolve(P, np.ones(5) / 5, "same")
print("DC-null estimate (Hz offset from 765.4 MHz):", f[sel][np.argmin(Ps[sel])])

x = lte.to_lte_rate(x6, 100e3)
# CP-based fractional CFO
d = x[:-lte.NFFT] * np.conj(x[lte.NFFT:])
acc = np.convolve(d, np.ones(36), "valid")
cfo = -np.angle(acc[np.argmax(np.abs(acc))]) / (2 * np.pi) * 15e3
# robust: average angle of strongest 2000 CP windows
idx = np.argsort(np.abs(acc))[-2000:]
cfo2 = -np.angle(np.sum(acc[idx])) / (2 * np.pi) * 15e3
print("CFO from CP (Hz):", cfo, cfo2)
n = np.arange(len(x))
x = x * np.exp(-2j * np.pi * cfo2 / lte.FS * n).astype(np.complex64)
best = None
for nid2 in range(3):
    t = lte.pss_time(nid2)
    c = np.abs(fftconvolve(x, np.conj(t[::-1]), "valid"))
    c /= np.sqrt(np.convolve(np.abs(x) ** 2, np.ones(lte.NFFT), "valid") * np.sum(np.abs(t) ** 2))
    i = int(np.argmax(c))
    print(nid2, "peak", c[i], "at", i, "next peaks", np.sort(np.argsort(c)[-6:]))
    if best is None or c[i] > best[1]:
        best = (nid2, c[i], i)
print("best", best)
