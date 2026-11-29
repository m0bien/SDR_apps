# Airspy Waterfall

Browser-based spectrum analyzer, waterfall, and frequency sweeper for the Airspy Mini
(works with other Airspy R2/Mini devices too). A small Python server talks to `airspy.dll`
through ctypes, does the FFTs with numpy, and streams spectra to a web page over WebSocket.

## Run

Close SDR++ (or any other SDR app) first: only one program can open the Airspy at a time.

```powershell
cd "C:\Users\m_mub\Claude Codes\SDR_apps\airspy_waterfall"
python server.py
```

or double-click `run.bat`. The GUI opens at http://localhost:8765. Press Ctrl+C in the console to quit.

Useful options:

| option | meaning |
|---|---|
| `--sim` | simulated device, no hardware needed |
| `--mode sweep --start 400 --stop 470` | start straight into a sweep (MHz) |
| `--center 433.92` | live center frequency (MHz) |
| `--samplerate 3` | 3 MSPS instead of 6 |
| `--host 0.0.0.0` | let other machines on your LAN open the GUI |
| `--port 9000` | HTTP port (the WebSocket uses port + 1) |
| `--dll PATH` | explicit path to `airspy.dll` (auto-detected under `%LOCALAPPDATA%\Programs\airspy-tools`) |

Requirements: Python 3.10+, `numpy`, `websockets` (13+). Both are already installed on this PC.
If you move it to another machine: `python -m pip install numpy websockets`.

## Using it

**Live** shows one 6 MHz (or 3 MHz) chunk around the center frequency at ~20 frames/s.
Click anywhere on the spectrum or waterfall to tune there; the mouse wheel over the spectrum
nudges by 100 kHz (Shift: 1 MHz).

**Sweep** steps the tuner across any range from 24 to 1800 MHz and stitches the pieces into one
spectrum. Each step keeps the middle 75% of the capture (the edges roll off), so a 6 MSPS step
covers about 4.4 MHz. The full 24–1800 MHz range is 395 steps and takes about 14 s with the
defaults. The waterfall adds one row per completed sweep; the current row fills in left to right.
Drag across the spectrum to sweep just that region; click to jump to Live there.

Controls worth knowing:

- **FFT size** sets the resolution bandwidth (RBW = sample rate / FFT size). Bigger FFT = finer
  detail; in sweep mode it does not slow the sweep much.
- **Averaging** smooths the noise; higher values make each frame/step slower.
- **Settle blocks** are sample blocks (~11 ms each at 6 MSPS) thrown away after every retune so
  data from the previous frequency doesn't leak in. Raise it if you see step-shaped artifacts.
- **Gain**: *Linearity* is best near strong transmitters (FM, TV, cell towers); *Sensitivity* for
  weak signals; *Manual* exposes LNA/Mixer/VGA and the AGCs.
- **Strongest signals** lists peaks above the noise floor; click a row to tune to it.
- **Auto range** fits the color/dB scale to the current data. Display settings are saved in the browser.

Levels are dBFS (relative to ADC full scale), not calibrated dBm.

## Files

- `server.py` — entry point; HTTP server for `static/`, WebSocket server, command-line options
- `engine.py` — live and sweep loops, windowed/averaged FFT, stitching, decimation for display
- `airspy.py` — ctypes wrapper for `airspy.dll`, plus `SimDevice` for testing without hardware
- `static/` — the web GUI (plain HTML/CSS/JS, no build step)

The WebSocket sends binary frames: `uint32 header length | JSON header | float32 dB values`.
Control messages are JSON: `{"type": "set", "values": {"mode": "sweep", "sweep_start": 88000000, ...}}`.
