import numpy as np
from scipy.signal import fftconvolve
import lte, sync

t = lte.pss_time(1)
for t0 in (0.3, 5.0, 10.0, 19.5):
    x6 = lte.load_raw("cap_765400_20s.bin", t0, 0.1); x6 -= x6.mean()
    x = lte.to_lte_rate(x6, 100e3)
    cfo = sync.cfo_cp(x)
    x = x * np.exp(-2j * np.pi * cfo / lte.FS * np.arange(len(x))).astype(np.complex64)
    c = np.abs(fftconvolve(x, np.conj(t[::-1]), "valid"))
    L = 38400; n = len(c) // L
    fold = c[:n * L].reshape(n, L).mean(0)
    p = int(np.argmax(fold))
    # sub-sample peak via parabola
    a, b, d = fold[p - 1], fold[p], fold[p + 1]
    frac = 0.5 * (a - d) / (a - 2 * b + d)
    g = t0 * lte.FS + p + frac          # global 7.68 MSPS index of a PSS
    print(f"t0={t0:5.1f}  cfo={cfo:8.1f} Hz  pss mod 5ms = {(g % L):10.3f}")
