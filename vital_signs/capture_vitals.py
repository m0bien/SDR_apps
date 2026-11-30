"""Record IQ from the Airspy Mini on the LTE cell (765.4 MHz) while giving spoken/beeped cues.

    python capture_vitals.py                 # 60 s: breathe 0-25 s, HOLD 25-45 s, breathe 45-60 s
    python capture_vitals.py --control 30    # 30 s with nobody in front of the antenna

Writes cap_<tag>.bin (6 MSPS INT16 IQ, ~24 MB/s) and cap_<tag>.json (cue timeline).
"""
from __future__ import annotations

import argparse, json, os, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(os.environ["LOCALAPPDATA"], "Programs", "airspy-tools",
                     "airspy_host_tools_win32_x86_x64_v1_0_10", "x64")
RX = os.path.join(TOOLS, "airspy_rx.exe")
FS = 6_000_000


def say(text: str):
    """Speak with Windows SAPI in the background (doesn't block the capture)."""
    ps = ("Add-Type -AssemblyName System.Speech; $s=New-Object System.Speech.Synthesis.SpeechSynthesizer; "
          f"$s.Rate=1; $s.Speak('{text}')")
    subprocess.Popen(["powershell", "-NoProfile", "-Command", ps],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def beep(f=880, ms=250):
    try:
        import winsound
        threading.Thread(target=winsound.Beep, args=(f, ms), daemon=True).start()
    except Exception:
        pass


def cue(t0, at, text, log, big=True):
    while time.time() - t0 < at:
        time.sleep(0.01)
    log.append(dict(t=round(time.time() - t0, 3), cue=text))
    bar = "=" * 60
    print(f"\n{bar}\n  t={at:5.1f}s   {text.upper()}\n{bar}" if big else f"  t={at:5.1f}s  {text}", flush=True)
    beep(1200 if "hold" in text.lower() else 700)
    say(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freq", type=float, default=765.4)
    ap.add_argument("--gain", type=int, default=12)
    ap.add_argument("--sec", type=float, default=60)
    ap.add_argument("--hold", type=float, nargs=2, default=(25, 45), help="breath-hold window (s)")
    ap.add_argument("--control", type=float, default=0, help="empty-chair control of this length (s)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--mode", choices=["normal", "paced", "wave", "march"], default="normal",
                    help="paced: spoken in/out every 5 s (0.1 Hz) before the hold; wave: hand waving 0-15 s, still 15-30 s")
    ap.add_argument("--lead", type=float, default=8, help="countdown before recording (s)")
    a = ap.parse_args()

    ctrl = a.control > 0
    sec = a.control if ctrl else a.sec
    tag = a.tag or ("control" if ctrl else "breath") + time.strftime("_%H%M%S")
    path = os.path.join(HERE, f"cap_{tag}.bin")

    if a.mode == "march":
        print("Stand about 1 m in front of the antenna. March + swing arms first half, then stand still.")
        say("Stand about one metre in front of the antenna. You will march first, then stand still.")
    elif ctrl:
        print("CONTROL: move away from the antenna (at least 2 m), keep the room still.")
        say("Control run. Please step away from the antenna and stay still.")
    else:
        print("Sit still, chest 30 to 50 cm from the antenna. Breathe normally until told to hold.")
        say("Sit still facing the antenna. Breathe normally. Recording starts in a few seconds.")
    for k in range(int(a.lead), 0, -1):
        print(f"  starting in {k} ...", flush=True); time.sleep(1)

    n = int((sec + 0.3) * FS)
    cmd = [RX, "-r", path, "-f", f"{a.freq:.6f}", "-a", str(FS), "-t", "2", "-g", str(a.gain), "-n", str(n)]
    log = []
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    # wait until the file starts growing so the cue clock matches the IQ clock
    while proc.poll() is None and (not os.path.exists(path) or os.path.getsize(path) == 0):
        time.sleep(0.005)
    t0 = time.time()
    log.append(dict(t=0.0, cue="recording started", wall=t0))
    if ctrl:
        cue(t0, 0, "recording, stay away", log)
        cue(t0, sec - 0.5, "done", log)
    elif a.mode == "march":
        h = sec / 2
        cue(t0, 0, "march on the spot and swing your arms", log)
        cue(t0, h, "stop, stand completely still", log)
        cue(t0, sec - 0.5, "done", log)
    elif a.mode == "wave":
        cue(t0, 0, "wave your hand slowly toward the antenna and back", log)
        cue(t0, 15, "stop, keep completely still", log)
        cue(t0, sec - 0.5, "done", log)
    else:
        if a.mode == "paced":
            for k in range(0, int(a.hold[0]) - 5, 5):
                cue(t0, k, "breathe in deeply" if (k // 5) % 2 == 0 else "breathe out", log, big=False)
        else:
            cue(t0, 0, "breathe normally", log)
        cue(t0, a.hold[0] - 3, "get ready to hold your breath", log, big=False)
        cue(t0, a.hold[0], "hold your breath now", log)
        for k in range(int(a.hold[0]) + 5, int(a.hold[1]), 5):
            cue(t0, k, f"{int(a.hold[1]) - k}", log, big=False)
        cue(t0, a.hold[1], "breathe", log)
        cue(t0, sec - 0.5, "done, you can move", log)
    err = proc.communicate(timeout=120)[1]
    size = os.path.getsize(path) if os.path.exists(path) else 0
    meta = dict(mode=a.mode, freq_mhz=a.freq, gain=a.gain, fs=FS, seconds=sec, control=ctrl,
                hold=None if (ctrl or a.mode in ("wave", "march")) else list(a.hold), cues=log, bytes=size,
                started=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(log[0]["wall"])))
    json.dump(meta, open(path[:-4] + ".json", "w"), indent=1)
    print(f"\nSaved {path}  ({size / 1e6:.0f} MB, {size / 4 / FS:.1f} s)")
    if size == 0:
        print(err); sys.exit(1)


if __name__ == "__main__":
    main()
