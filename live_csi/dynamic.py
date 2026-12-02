"""Phase-based view of the channel: separate the moving paths from the static ones.

Every snapshot gives the complex channel H(f) on ~110 LTE pilots (45 kHz apart, ~5 MHz span).
H(f) = sum over paths  a_i * exp(-j 2 pi f tau_i)   (tau_i = path delay)

1. Align each snapshot to the static background: remove the snapshot's timing jitter (a linear
   phase slope across f) and its common phase (LO phase noise).  What remains changes only
   when a path changes.  Residual alignment error would leak the static channel into the moving
   part, so the static channel (and its timing derivative) are projected out of it.
2. Static background = slow running mean (~2 s).  Dynamic part D(f, t) = H - background:
   the paths that moved (you), with the direct path and furniture removed.
3. Delay-Doppler map: FFT of D over time (Doppler, from how fast the path length changes) and a
   matched delay transform over frequency.  Delay resolution is 1 / 4.95 MHz = 0.2 us, i.e.
   ~60 m of bistatic path (tower -> you -> antenna minus tower -> antenna).
4. MUSIC: the covariance of D across frequency (sub-band smoothing, forward-backward), split into
   signal and noise subspaces; 1 / |noise-subspace projection| peaks at each path's delay and
   can separate paths closer than 0.2 us when the SNR is high and the paths are few.
5. Time coherence: correlation of the aligned CSI with itself vs time lag.
"""
from __future__ import annotations

import numpy as np

C = 299_792_458.0


class DynamicPaths:
    def __init__(self, pilot_f: np.ndarray, pilot_k: np.ndarray, fr: float = 20.0):
        self.f = pilot_f.astype(np.float64)
        self.k = pilot_k
        self.fr = fr
        self.P = len(pilot_f)
        df = np.diff(self.f)
        self.adj = np.flatnonzero(np.isclose(df, 45e3))            # pairs 45 kHz apart (skip the DC step)
        self.static = None
        self.T = int(10 * fr)
        self.Hbuf = np.zeros((self.T, self.P), np.complex64)
        self.Dbuf = np.zeros((self.T, self.P), np.complex64)
        self.n = 0
        self.alpha = 1.0 / (2.0 * fr)                                # ~2 s background
        # delay grids
        self.tau = np.arange(-1.0e-6, 5.0e-6 + 1e-12, 0.025e-6)
        w = np.hanning(self.P + 2)[1:-1]
        self.E = (w[:, None] * np.exp(2j * np.pi * np.outer(self.f, self.tau))).astype(np.complex64)
        self.segments = [np.flatnonzero(self.k < 0), np.flatnonzero(self.k >= 0)]
        self.M = 24                                                  # MUSIC sub-band length (pilots)
        self.A = np.exp(-2j * np.pi * np.outer(np.arange(self.M) * 45e3, self.tau))   # steering (M x ntau)

    def push(self, H: np.ndarray):
        H = H.astype(np.complex128)
        if self.static is None:
            self.static = H.copy()
        q = H * np.conj(self.static)
        s = np.sum(q[self.adj + 1] * np.conj(q[self.adj]))
        dtau = -np.angle(s) / (2 * np.pi * 45e3)
        H = H * np.exp(2j * np.pi * self.f * dtau)                   # timing jitter
        H = H * np.exp(-1j * np.angle(np.vdot(self.static, H)))      # common phase
        D = H - self.static
        # Small errors in the alignment leak the static channel into D as  e*static  (phase error)
        # and  e*f*static  (timing error).  Project those two directions out of D.
        B = np.stack([self.static, self.f / 1e6 * self.static], axis=1)
        D = D - B @ np.linalg.lstsq(B, D, rcond=None)[0]
        self.static = (1 - self.alpha) * self.static + self.alpha * H
        i = self.n % self.T
        self.Hbuf[i] = H
        self.Dbuf[i] = D
        self.n += 1
        dyn_db = 10 * np.log10(np.sum(np.abs(D) ** 2) / np.sum(np.abs(self.static) ** 2) + 1e-12)
        return float(dyn_db), float(dtau * 1e9)

    def _last(self, buf, n):
        n = min(n, self.n, self.T)
        idx = (self.n - n + np.arange(n)) % self.T
        return buf[idx]

    def delay_doppler(self, n: int = 64):
        D = self._last(self.Dbuf, n)
        if len(D) < n:
            return None
        R = D @ self.E                                               # (time, delay)
        R = R - R.mean(0)                                            # leftover static -> zero Doppler
        wt = np.hanning(n)[:, None]
        S = np.fft.fftshift(np.fft.fft(R * wt, axis=0), axes=0)
        P = 10 * np.log10(np.abs(S) ** 2 + 1e-12)
        fd = np.fft.fftshift(np.fft.fftfreq(n, 1 / self.fr))
        return fd, P

    def music(self, n: int = 40, max_paths: int = 4):
        D = self._last(self.Dbuf, n)
        if len(D) < n:
            return None
        M = self.M
        R = np.zeros((M, M), np.complex128)
        cnt = 0
        for seg in self.segments:
            if len(seg) < M:
                continue
            X = D[:, seg]
            for i in range(len(seg) - M + 1):
                Y = X[:, i:i + M]
                R += Y.T @ np.conj(Y)
                cnt += len(Y)
        R /= max(cnt, 1)
        J = np.eye(M)[::-1]
        R = 0.5 * (R + J @ np.conj(R) @ J)                           # forward-backward
        w, V = np.linalg.eigh(R)
        w, V = w[::-1], V[:, ::-1]
        noise = np.median(w[M // 2:])
        k = int(np.clip(np.sum(w > 6 * noise), 1, max_paths))
        En = V[:, k:]
        den = np.sum(np.abs(En.conj().T @ self.A) ** 2, axis=0)
        p = 10 * np.log10(1 / (den + 1e-12))
        p -= p.max()
        # peaks
        pk = [i for i in range(1, len(p) - 1) if p[i] > p[i - 1] and p[i] >= p[i + 1] and p[i] > -15]
        pk = sorted(pk, key=lambda i: -p[i])[:k]
        eig_db = 10 * np.log10(w[:8] / noise + 1e-12)
        return dict(p=p, paths=k, peaks=[(float(self.tau[i] * 1e6), float(p[i])) for i in sorted(pk)],
                    eig_db=eig_db)

    def coherence(self, max_lag_s: float = 5.0):
        H = self._last(self.Hbuf, self.T)
        if len(H) < 3 * self.fr:
            return None
        U = H / np.linalg.norm(H, axis=1, keepdims=True)
        G = np.abs(U @ U.conj().T)
        L = min(int(max_lag_s * self.fr), len(H) - 1)
        rho = np.array([np.mean(np.diagonal(G, lag)) for lag in range(L + 1)])
        lag = np.arange(L + 1) / self.fr
        below = np.flatnonzero(rho < 0.9)
        tc = float(lag[below[0]]) if len(below) else None
        return lag, rho, tc
