# 760–780 MHz illuminator check (self-ambiguity function)

Captured 2026-11-30 with the Airspy Mini (6 MSPS, linearity gain 12, no clipping).

```
python capture.py scan                         # stitched PSD 752-790 MHz -> scan.png / scan.json
python capture.py iq --freq 765.4 --sec 2      # 6 MSPS IQ -> iq_765.400MHz.npy (+ .json)
python analyze.py iq_765.400MHz.npy            # 01..04 PNGs + results.json
```

## What the signal is

Not DVB-T2. The occupied block is 758.6–772.2 MHz (13.6 MHz wide), which matches a
15 MHz LTE downlink carrier (13.5 MHz occupied) centred near 765.4 MHz, i.e. LTE Band 28
(APT 700). The data confirms it:

* correlation peak at 66.67 µs = 1/15 kHz → LTE useful-symbol time (cyclic prefix echo)
* correlation peak at 22.2 µs = Tu/3 → cell-reference pilots on every 3rd subcarrier
* 1 ms power steps (subframes, traffic-dependent), 10 ms frame repetition, 200 Hz (5 ms sync) lines

## Ambiguity numbers (6 MHz slice: 762.4–768.4 MHz, ~5.2 MHz occupied)

| Quantity | Value |
|---|---|
| Range resolution (−3 dB, bistatic) | ≈ 58 m (one 50 m sample bin) |
| Doppler resolution (0.5 s, Hann) | ≈ 2.5 Hz (≈ 1 m/s at 765 MHz) |
| PSLR, textbook AF (rectangular, 0.5 s) | 11.7 dB (just the sinc Doppler sidelobe) |
| PSLR near origin, Hann Doppler taper (±10 km, ±500 Hz) | 18.5 dB |
| PSLR zero-Doppler range cut (raw) | 18.5 dB |
| PSLR zero-delay Doppler cut (±500 Hz) | 19.4 dB |
| PSLR wide map (0–410 km, ±366 Hz, 2 s) | 21.5 dB |
| Typical sidelobe floor (0.5 s) | ≈ −60 dB |

## Spurious peaks and their cause

| Delay / range | Doppler | Level | Cause |
|---|---|---|---|
| ±22.2 µs / 6.65 km | 0 | −19 dB | Cell-reference pilots, every 3rd subcarrier (Tu/3) |
| 66.7 µs / 20.0 km | 0 | −25 dB | Cyclic prefix (useful symbol time Tu) |
| ~0.5 ms / ~150 km multiples | 0 | ≈ −40 dB | Slot (0.5 ms) structure |
| 10 ms / 3000 km multiples | 0 | −12 dB | 10 ms radio frame repeat (far beyond any useful range) |
| 0 | ±200 Hz | −20 dB | PSS/SSS sync every 5 ms |
| 0 | ±2000 Hz | −28 dB | 0.5 ms slot / pilot-symbol periodicity |
| 0 | ±140 Hz, ±4…10 Hz | −21…−25 dB | Traffic/scheduler power fluctuation (load dependent; 140 Hz origin not identified) |
| ±1–2 bins (±50–100 m) | 0 | −18.5 dB | Non-flat captured spectrum (Airspy filter roll-off at the slice edge) |

The zero-delay Doppler ridge only affects the direct-signal cell, which a clutter canceller removes anyway.
With a whitening (reciprocal) filter on the reference, the near-range sidelobes in this capture fall below
about −55 dB, including the 6.65 km and 20 km peaks. That's an idealised upper bound because the same
recording is used as the reference.

## Verdict

Good illuminator. It's strong, wideband, and always on (LTE sends reference signals even when idle).
All the spurious peaks are deterministic and land at known positions. The ones that matter for short-range
work (6.65 km, 20 km, ±200 Hz) can be removed with standard reference conditioning (reciprocal filtering or
pilot/CP blanking). Caveats: the time structure depends on traffic load (at low load the signal is mostly
pilots and sync, which strengthens the spurious peaks), and the Airspy Mini's 6 MSPS limits range resolution
to ~50 m. The full 13.5 MHz carrier would give ~22 m, but that needs a faster receiver.
