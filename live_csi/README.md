# Live channel state ("CSI") from the Airspy Mini

A live web page that shows how the radio channel between the 765 MHz LTE tower and your
antenna changes over time, per frequency, so you can see whether your movements affect it.

```
python server.py            # real Airspy, opens http://localhost:8770
python server.py --sim      # simulated LTE cell + a fake person (15 s moving / 15 s still)
run.bat                     # same as the first line
```

Close SDR++ and the waterfall app first: only one program can own the Airspy.

## What "CSI" means here

WiFi CSI is the channel estimate on each OFDM subcarrier. LTE is OFDM too, and every cell
transmits known **reference signals (CRS pilots)** on fixed subcarriers. Dividing what the
Airspy receives on those pilots by what the tower sent gives the true channel H(k): the sum
of the direct path and every reflection (walls, furniture, you). Traffic on the cell does not
leak in, because the pilots are known.

Every 50 ms the server takes the newest 12 ms of samples, finds the cell's timing (PSS),
picks the right slot numbering (the hypothesis whose pilots give a smooth channel), and averages
the ~23 pilot symbols of each pattern coherently. Pilots are grouped into **55 channels of
90 kHz** (6 subcarriers) covering 763.0-768.0 MHz, which is the part of the 15 MHz LTE carrier
(cell 388, centre 765.5 MHz) that fits in the Airspy's 6 MHz.

"Spectrum sub-bands" mode works on any frequency (64 FFT sub-bands), but it also follows the
transmitter's own modulation, so it is much noisier than the LTE pilot mode.

## What the page shows

* **Motion score**: for every channel, the RMS of its 0.3-5 Hz fluctuation over the last 2 s
  (the measure that detected marching in the offline test), divided by that channel's still
  baseline; the median over channels, in dB. ~0 dB means "as quiet as the baseline".
  The baseline is automatic (quietest 20 % of the last minute) until you press
  **Calibrate still**, which records 10 s of you standing still (or an empty room) instead.
* **Channels over time**: heatmap, one row per channel, last 30 s. "Change vs 10 s median"
  shows each channel relative to itself; "whole-band level removed" divides out changes that
  hit every channel equally, leaving the frequency-selective part (multipath changes).
* **Per-channel activity**: the current fluctuation of each channel, with its baseline tick.
* **Channel response now**: |H| across frequency, now vs the 10 s median.
* **Fluctuation spectrum**: where the energy of the changes is; breathing ~0.1-0.5 Hz,
  marching/waving ~0.5-3 Hz.
* **Moving paths (uses phase)**: the complex channel on all ~110 pilots, lined up to the static
  channel each snapshot (timing slope and common phase removed). A ~2 s running mean is the static
  background; the static channel and its timing derivative are projected out of the remainder, so
  what is left is what moved.
  * Delay-Doppler map (last 3.2 s): x = excess bistatic path (m), y = Doppler (1 Hz = 0.39 m/s of
    path change).
  * MUSIC delay spectrum (last 2 s, 24-pilot sub-bands, forward-backward): super-resolution
    delay of the moving paths, with the strongest eigenvalue above noise shown as a sanity check.
  * Time coherence: correlation of the aligned CSI vs lag, coherence time where it drops below 0.9.
  * Limits: plain delay resolution 0.2 us = 60 m of path, so a room is one delay cell; MUSIC can do
    a few times better only at high SNR with one or two moving paths. On the simulator it locates
    the moving path to within ~20 m.
* **Record** saves `recordings/csi_<time>.npz` (t, amp per channel, complex pilot channel H + pilot_f, motion, markers);
  **Mark** (or key M) adds a labelled time marker while recording.

## Files

* `csi_core.py`: LTE CRS channel estimator, spectrum fallback, motion statistics
* `dynamic.py`: alignment, static removal, delay-Doppler, MUSIC, coherence
* `csi_engine.py`: 20 Hz loop, settings, calibration, recording
* `stream.py`: ring-buffered Airspy streaming (ctypes, reuses `../airspy_waterfall/airspy.py`)
  and the simulated LTE cell
* `server.py`: HTTP + WebSocket server; `static/`: the page
* `probe.py`: quick command-line lock check
