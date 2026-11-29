"""3-D view of the self-ambiguity surface near the origin -> 05_af_surface3d.png"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C, FS = 299_792_458.0, 6_000_000
path = sys.argv[1] if len(sys.argv) > 1 else "iq_765.400MHz.npy"
x = np.load(path).astype(np.complex64); x -= x.mean()
D, L, B = 160, int(0.5 * FS), 2000          # +-8 km, 0.5 s
n0 = int(0.2 * FS); ref = x[n0:n0 + L]; nb = L // B; nf = 2 * nb
fd = np.fft.fftshift(np.fft.fftfreq(nf, B / FS)); kf = np.abs(fd) <= 300; fd = fd[kf]
hw = np.hanning(nb).astype(np.float32)
taus = np.arange(-D, D + 1)
A = np.empty((len(taus), kf.sum()), np.float32)
for i, t in enumerate(taus):
    q = (ref * np.conj(x[n0 - t:n0 - t + L]))[:nb * B].reshape(nb, B).sum(1)
    A[i] = np.abs(np.fft.fftshift(np.fft.fft(q * hw, nf)))[kf]
Z = np.maximum(20 * np.log10(A / A.max() + 1e-12), -50)
R, F = np.meshgrid(taus * C / FS / 1e3, fd, indexing="ij")
fig = plt.figure(figsize=(11, 7.5)); ax = fig.add_subplot(projection="3d")
ax.plot_surface(R, F, Z, cmap="viridis", rstride=1, cstride=2, linewidth=0, antialiased=False, vmin=-50, vmax=0)
ax.set_xlabel("Bistatic range (km)"); ax.set_ylabel("Doppler (Hz)"); ax.set_zlabel("|χ| (dB)")
ax.set_zlim(-50, 0); ax.view_init(elev=28, azim=-60)
ax.set_title("LTE 765.4 MHz self-ambiguity surface (6 MHz slice, 0.5 s, Hann Doppler taper)")
fig.tight_layout(); fig.savefig(os.path.join(os.path.dirname(os.path.abspath(path)), "05_af_surface3d.png"), dpi=130)
