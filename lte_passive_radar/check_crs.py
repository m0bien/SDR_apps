import numpy as np, json
import lte, sync

x6 = lte.load_raw("cap_765400_20s.bin", 0.3, 0.1); x6 -= x6.mean()
x = lte.to_lte_rate(x6, 100e3)
cfo = sync.cfo_cp(x)
x = x * np.exp(-2j * np.pi * cfo / lte.FS * np.arange(len(x))).astype(np.complex64)
cells = sync.find_cells(x, thr=0.03)
for c in cells:
    print(c)


def coherence(cell, frame0, port, nslots=40):
    num = 0; den = 0
    for s in range(nslots):
        base = frame0 + s * lte.SLOT; ns = s % 20
        for l in (0, 4):
            st = base + lte.SYM_START[l] + lte.SYM_LEN[l] - lte.NFFT
            if st < 0 or st + lte.NFFT > len(x):
                continue
            Y = sync.fft_sym(x, st)
            k = lte.crs_positions(cell, l, port)
            r = lte.crs_symbols(cell, ns, l)
            sel = (k >= -170) & (k < 170)
            H = Y[lte.signed_to_bin(k[sel])] / r[sel]
            num += np.abs(np.sum(H[1:] * np.conj(H[:-1]))); den += np.sum(np.abs(H) ** 2)
    return num / den


for c in cells:
    f0 = c["frame_start"]
    print(c["cell"], "coh p0", round(coherence(c["cell"], f0, 0), 3), "p1", round(coherence(c["cell"], f0, 1), 3),
          "| wrong-ID p0", round(coherence((c["cell"] + 3) % 504, f0, 0), 3),
          "| frame+5ms p0", round(coherence(c["cell"], f0 + 38400, 0), 3))
