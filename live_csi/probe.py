"""Quick hardware check: grab chunks from the Airspy at the LTE cell and print lock quality.

    python probe.py [--freq 765.4] [--n 40]
"""
import argparse, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "airspy_waterfall"))
import airspy  # noqa: E402
from csi_core import LteCsi  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--freq", type=float, default=765.4)
ap.add_argument("--gain", type=int, default=12)
ap.add_argument("--n", type=int, default=40)
a = ap.parse_args()

dev = airspy.AirspyDevice()
dev.open()
dev.set_samplerate(6_000_000)
dev.set_freq(int(a.freq * 1e6))
dev.set_gain("linearity", a.gain)
dev.start()
csi = LteCsi()
try:
    dev.collect(100000, skip_blocks=4)
    amps = []
    for i in range(a.n):
        x = dev.collect(csi.need, timeout=2)
        t0 = time.perf_counter()
        amp, q = csi.process(x)
        dt = (time.perf_counter() - t0) * 1e3
        amps.append(amp)
        if i % 5 == 0:
            print(f"{i:3d} {dt:5.1f} ms  peak={np.abs(x).max():.3f}  {q}  amp dB min/med/max "
                  f"{20*np.log10(amp.min()):.1f}/{20*np.log10(np.median(amp)):.1f}/{20*np.log10(amp.max()):.1f}")
    A = np.array(amps)
    print("per-channel frame-to-frame scatter (%):", np.round(np.median(A.std(0) / A.mean(0)) * 100, 2))
    print("dropped samples:", dev.dropped)
finally:
    dev.close()
