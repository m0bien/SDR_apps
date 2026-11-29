# Single-channel LTE passive radar (Airspy Mini, 765 MHz)

```
python sync.py cap_765400_20s.bin      # find cells: PSS/SSS -> cell ID, frame timing, CFO
python rd.py   cap_765400_20s.bin      # range-Doppler per 0.5 s CPI, CFAR, waterfalls
```
Capture used: 20 s, 6 MSPS INT16 IQ at 765.4 MHz, gain 12 (`airspy_rx -f 765.4 -a 6000000 -t 2 -g 12 -n 121000000`).

## How it works (no second antenna, no data decoding)
1. Mix by −100 kHz (LTE DC subcarrier is at 765.5 MHz), resample 6 → 7.68 MSPS (FFT 512, 15 kHz).
2. CP correlation gives the frequency offset (≈ +1.26…1.37 kHz = 1.7 ppm Airspy clock; it drifts as the
   Airspy warms). The same ppm error is applied to the sample clock (≈ 13 samples/s drift).
3. PSS (N_ID2 = 1) + SSS (N_ID1 = 129) → **cell 388**, 10 ms frame timing. CRS coherence confirms it
   (port 0: 0.91, port 1: 0.56 → 2 antenna ports). Weaker co-channel cells are present.
4. On every CRS resource element of cell 388, H(k,t) = Y/r is the sum of all propagation paths.
   OFDM orthogonality keeps the cell's own data out of those REs, so the pilots act as a clean
   reference without any second channel.
5. Common-phase tracking on the direct path, then subtract the per-subcarrier mean (direct + static clutter).
6. 2-D DFT: subcarrier frequency → delay, slot time (0.5 ms) → Doppler. Ports summed non-coherently.
7. 2-D CA-CFAR (14 dB) on each 0.5 s map; Doppler-time and range-time waterfalls over the capture.

## Performance seen in this capture
* Range resolution ≈ 59 m (5.1 MHz of the 15 MHz carrier fits the Airspy Mini's 6 MSPS).
* Doppler resolution ≈ 4 Hz (0.5 s, Hann) ≈ 1.5 m/s bistatic. Doppler span ±1000 Hz.
* Unambiguous bistatic range 6.66 km (CRS every 3rd subcarrier). Echoes beyond ~1.4 km (the 4.7 µs CP)
  lose gain progressively.
* Direct path + static clutter cancelled by ~35 dB at zero Doppler.
* Noise/interference floor: **−54 to −62 dB relative to the direct signal** per 0.5 s CPI. It rises by ~8 dB
  in bursts (0–2.5 s, 6–7 s, 10–11 s, 14–17 s), probably traffic on neighbouring cells landing on cell 388's
  pilot REs. Faint peaks at 3.33 km in those bursts are an alias of the direct-path residual.
* Detections: none that form a track. The only CFAR hit (t = 6.4 s, range ≈ 0, −12 Hz, −30 dB) is direct-path
  fluctuation during an interference burst, or something moving right next to the antenna.

## Limits and next steps
* An echo has to be within about 45 dB of the direct signal to be seen with 0.5 s CPIs. Aircraft and cars a
  few km away are usually 70–100 dB below the direct signal on an omni antenna, so they're out of reach as set up.
* Biggest gain: a directional antenna (Yagi/panel) pointed away from the tower, toward a road or airport.
  Its front-to-back ratio lowers the direct signal by 10–25 dB relative to echoes.
* Longer CPI (1–2 s): +3…6 dB for slow targets.
* Using the data REs too (decision-directed reconstruction) would give roughly +9 dB more pilots-equivalent,
  but this cell is 2-port MIMO and overlaps other cells. That's significantly harder, and not done here.
* Easy validation test: capture while someone walks or drives near the antenna. This should show a track at
  short range with ±5…30 Hz Doppler.
