"""Find LTE cells in the capture: PSS timing, SSS -> cell ID & frame timing, CRS power."""
import json, sys
import numpy as np
from scipy.signal import fftconvolve
import lte

CAP = sys.argv[1] if len(sys.argv) > 1 else "cap_765400_20s.bin"


def cfo_cp(x):
    d = x[:-lte.NFFT] * np.conj(x[lte.NFFT:])
    acc = np.convolve(d, np.ones(36), "valid")
    idx = np.argsort(np.abs(acc))[-4000:]
    return -np.angle(np.sum(acc[idx])) / (2 * np.pi) * 15e3


def fft_sym(x, start):
    return np.fft.fft(x[start:start + lte.NFFT]) / np.sqrt(lte.NFFT)


def centre62(Y):
    k = np.arange(62) - 31
    return Y[lte.signed_to_bin(k)]


def find_cells(x, thr=0.08):
    cells = []
    norm = np.sqrt(np.convolve(np.abs(x) ** 2, np.ones(lte.NFFT), "valid") * lte.NFFT)
    for nid2 in range(3):
        t = lte.pss_time(nid2)
        c = np.abs(fftconvolve(x, np.conj(t[::-1]), "valid")) / norm
        # fold modulo 5 ms (38400) and average to get a robust timing
        L = 38400
        nper = len(c) // L
        fold = c[: nper * L].reshape(nper, L).mean(0)
        order = np.argsort(fold)[::-1]
        used = []
        for i in order[:50]:
            if fold[i] < thr:
                break
            if any(abs(((i - u + L // 2) % L) - L // 2) < 20 for u in used):
                continue
            used.append(int(i))
            if len(used) >= 2:
                break
        for p0 in used:
            # coherent SSS test over all PSS occurrences
            scores = np.zeros((168, 2))
            occ = [p0 + k * L for k in range(nper) if p0 + k * L - 600 > 0]
            pss_ref = lte.pss_seq(nid2)
            seq_tab = np.array([[lte.sss_seq(n1, nid2, sf5) for sf5 in (False, True)] for n1 in range(168)])
            acc = np.zeros((len(occ), 62), complex)
            for j, p in enumerate(occ):
                Yp = centre62(fft_sym(x, p)); Ys = centre62(fft_sym(x, p - 548))
                H = Yp / pss_ref
                acc[j] = Ys * np.conj(H)
            # occurrence parity: even/odd 5 ms halves alternate sf0/sf5
            ev = acc[0::2].sum(0); od = acc[1::2].sum(0)
            s_ev = np.abs(np.einsum("abk,k->ab", seq_tab, ev))
            s_od = np.abs(np.einsum("abk,k->ab", seq_tab, od))
            tot = s_ev + s_od[:, ::-1]      # even=sf0 & odd=sf5, or swapped
            n1, sw = np.unravel_index(np.argmax(tot), tot.shape)
            srt = np.sort(tot.ravel())
            cell = 3 * int(n1) + nid2
            # sw==0: even occurrences are subframe 0
            first_sf0 = occ[0] if sw == 0 else occ[1]
            frame0 = first_sf0 - 3328          # start of subframe 0 / slot 0
            frame0 %= 76800
            cells.append(dict(cell=cell, nid1=int(n1), nid2=nid2, pss_corr=float(fold[p0]),
                              sss_margin_db=float(20 * np.log10(srt[-1] / srt[-2])),
                              frame_start=int(frame0)))
    return cells


def crs_power(x, cell, frame0, nslots=40, port=0):
    """Mean |Y|^2 on this cell's port CRS REs within the observed band vs all REs."""
    pw, pall = [], []
    ks = np.arange(-170, 170)
    for s in range(nslots):
        base = frame0 + s * lte.SLOT
        ns = s % 20
        for l in (0, 4):
            st = base + lte.SYM_START[l] + lte.SYM_LEN[l] - lte.NFFT
            if st + lte.NFFT > len(x):
                continue
            Y = fft_sym(x, st)
            k = lte.crs_positions(cell, l, port)
            k = k[(k >= -170) & (k < 170)]
            pw.append(np.mean(np.abs(Y[lte.signed_to_bin(k)]) ** 2))
            pall.append(np.mean(np.abs(Y[lte.signed_to_bin(ks)]) ** 2))
    return float(np.mean(pw)), float(np.mean(pall))


if __name__ == "__main__":
    x6 = lte.load_raw(CAP, 0.3, 0.2); x6 -= x6.mean()
    x = lte.to_lte_rate(x6, 100e3)
    cfo = cfo_cp(x)
    x = x * np.exp(-2j * np.pi * cfo / lte.FS * np.arange(len(x))).astype(np.complex64)
    print("CFO", cfo)
    cells = find_cells(x)
    for c in cells:
        p0, pa = crs_power(x, c["cell"], c["frame_start"], port=0)
        p1, _ = crs_power(x, c["cell"], c["frame_start"], port=1)
        c.update(crs_p0_db=10 * np.log10(p0), crs_p1_db=10 * np.log10(p1), all_re_db=10 * np.log10(pa))
        print(c)
    json.dump(dict(cfo_hz=cfo, shift_hz=100e3, cells=cells), open("cells.json", "w"), indent=1)
