"""LTE downlink helpers (36.211): PSS/SSS/CRS generation, sync, OFDM grid extraction.

Works on the Airspy 6 MSPS capture resampled to 7.68 MSPS (FFT 512, CP 40/36, 15 kHz).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import resample_poly

FS_IN = 6_000_000
FS = 7_680_000
NFFT = 512
CP0, CP = 40, 36
SLOT = 3840                       # samples per 0.5 ms slot at 7.68 MSPS
SYM_START = np.array([0] + [CP0 + NFFT + i * (CP + NFFT) for i in range(6)])   # within slot, CP start
SYM_LEN = np.array([CP0 + NFFT] + [CP + NFFT] * 6)


def load_raw(path, start_s, dur_s):
    n0 = int(start_s * FS_IN) * 2
    n = int(dur_s * FS_IN) * 2
    raw = np.fromfile(path, dtype=np.int16, count=n, offset=n0 * 2)
    return (raw[0::2].astype(np.float32) + 1j * raw[1::2].astype(np.float32)).astype(np.complex64)


def to_lte_rate(x, f_shift):
    """Mix by -f_shift (Hz) at 6 MSPS then resample 6 -> 7.68 MSPS (x32/25)."""
    n = np.arange(len(x))
    x = x * np.exp(-2j * np.pi * f_shift / FS_IN * n).astype(np.complex64)
    return resample_poly(x, 32, 25).astype(np.complex64)


# ---------------- PSS / SSS ----------------
def pss_seq(nid2):
    u = (25, 29, 34)[nid2]
    n = np.arange(62)
    d = np.where(n < 31, np.exp(-1j * np.pi * u * n * (n + 1) / 63),
                 np.exp(-1j * np.pi * u * (n + 1) * (n + 2) / 63))
    return d


def map62(d):
    """62-element centre sequence -> 512-bin FFT grid (DC unused)."""
    g = np.zeros(NFFT, complex)
    k = np.arange(62) - 31            # -31..30
    k = np.where(k >= 0, k + 1, k)    # skip DC
    g[k % NFFT] = d
    return g


def pss_time(nid2):
    return np.fft.ifft(map62(pss_seq(nid2))) * np.sqrt(NFFT)


def _mseq(taps, n=31):
    x = [0, 0, 0, 0, 1]
    for i in range(n - 5):
        x.append(sum(x[i + t] for t in taps) % 2)
    return 1 - 2 * np.array(x[:31])


_S = _mseq([0, 2])        # x(i+5) = x(i+2)+x(i)
_C = _mseq([0, 3])        # x(i+5) = x(i+3)+x(i)
_Z = _mseq([0, 1, 2, 4])  # x(i+5) = x(i+4)+x(i+2)+x(i+1)+x(i)


def sss_seq(nid1, nid2, sf5: bool):
    qp = nid1 // 30
    q = (nid1 + qp * (qp + 1) // 2) // 30
    mp = nid1 + q * (q + 1) // 2
    m0 = mp % 31
    m1 = (m0 + mp // 31 + 1) % 31
    n = np.arange(31)
    s0 = _S[(n + m0) % 31]; s1 = _S[(n + m1) % 31]
    c0 = _C[(n + nid2) % 31]; c1 = _C[(n + nid2 + 3) % 31]
    z0 = _Z[(n + (m0 % 8)) % 31]; z1 = _Z[(n + (m1 % 8)) % 31]
    d = np.empty(62)
    if not sf5:
        d[0::2] = s0 * c0; d[1::2] = s1 * c1 * z0
    else:
        d[0::2] = s1 * c0; d[1::2] = s0 * c1 * z1
    return d


# ---------------- CRS ----------------
def gold(c_init, n):
    Nc = 1600
    x1 = np.zeros(Nc + n + 31, np.uint8); x1[0] = 1
    x2 = np.zeros(Nc + n + 31, np.uint8)
    for i in range(31):
        x2[i] = (c_init >> i) & 1
    for i in range(Nc + n):
        x1[i + 31] = x1[i + 3] ^ x1[i]
        x2[i + 31] = x2[i + 3] ^ x2[i + 2] ^ x2[i + 1] ^ x2[i]
    return x1[Nc:Nc + n] ^ x2[Nc:Nc + n]


def crs_symbols(cell, ns, l, n_rb=75):
    """Return (subcarrier index k relative to centre, excluding-DC convention as signed int,
    values) for antenna port p in {0,1} at OFDM symbol l (0 or 4) of slot ns."""
    c_init = (1 << 10) * (7 * (ns + 1) + l + 1) * (2 * cell + 1) + 2 * cell + 1
    c = gold(c_init, 4 * 110).astype(float)
    r = ((1 - 2 * c[0::2]) + 1j * (1 - 2 * c[1::2])) / np.sqrt(2)     # m = 0..219
    m = np.arange(2 * n_rb)
    vals = r[m + 110 - n_rb]
    return vals


def crs_positions(cell, l, port, n_rb=75):
    vs = cell % 6
    if port == 0:
        v = 0 if l == 0 else 3
    else:
        v = 3 if l == 0 else 0
    m = np.arange(2 * n_rb)
    k = 6 * m + (v + vs) % 6               # 0 .. 12*n_rb-1 (lowest subcarrier = 0)
    return k - 6 * n_rb                     # signed, relative to centre: -450..449 (>=0 means above DC)


def signed_to_bin(ks):
    """Signed subcarrier (-N/2.., 0 = first above DC) -> FFT bin (DC skipped)."""
    ks = np.asarray(ks)
    return np.where(ks >= 0, ks + 1, ks) % NFFT
