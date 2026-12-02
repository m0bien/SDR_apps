"""Live CSI engine: newest samples -> per-channel amplitudes -> motion statistics, ~20 times a second."""
from __future__ import annotations

import os
import threading
import time
import traceback

import numpy as np

from csi_core import LteCsi, MotionTracker, SpectrumCsi
from dynamic import DynamicPaths

REC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recordings")

DEFAULTS = {
    "mode": "lte",           # lte | spectrum
    "freq": 765_400_000,     # tuned frequency (Hz); LTE carrier assumed at freq + shift
    "shift": 100_000,        # LTE carrier offset from the tune (Hz)
    "cell": 388,
    "gain": 12,              # Airspy linearity gain 0..21
    "fps": 20,
    "groups": 64,            # spectrum mode sub-bands
    "threshold": 3.0,        # motion score (dB) above which we call it "moving"
}
INT_KEYS = {"freq", "shift", "cell", "gain", "fps", "groups"}


class CsiEngine:
    def __init__(self, dev, send):
        self.dev, self.send = dev, send
        self.cfg = dict(DEFAULTS)
        self._pending: dict = {}
        self._cmds: list = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="csi")
        self.proc = None
        self.tracker = None
        self.mark = 0
        self.fps_meas = 0.0
        self.last_q: dict = {}
        self.rec = None
        self.labels: list = []
        self.dyn = None

    # ---------------------------------------------------------------- control
    def start(self):
        self._thread.start()

    def shutdown(self):
        self._stop.set()
        self._thread.join(timeout=3)
        self._finish_recording()

    def update(self, values: dict):
        clean = {}
        for k, v in values.items():
            if k not in DEFAULTS:
                continue
            try:
                clean[k] = int(round(float(v))) if k in INT_KEYS else (float(v) if k == "threshold" else str(v))
            except (TypeError, ValueError):
                continue
        with self._lock:
            self._pending.update(clean)

    def command(self, cmd: dict):
        with self._lock:
            self._cmds.append(cmd)

    def status(self) -> dict:
        return {"type": "status", "cfg": self.cfg, "device": getattr(self.dev, "info", {}),
                "dropped": int(getattr(self.dev, "dropped", 0)), "fps": round(self.fps_meas, 1),
                "recording": self.rec is not None,
                "calibrated": bool(self.tracker is not None and self.tracker.baseline is not None),
                "calibrating": bool(self.tracker is not None and self.tracker.cal_until is not None),
                "labels": self.labels}

    # ---------------------------------------------------------------- internals
    def _configure(self, changed: set):
        c = self.cfg
        if changed & {"gain"}:
            self.dev.set_gain("linearity", int(np.clip(c["gain"], 0, 21)))
        if changed & {"freq"}:
            c["freq"] = self.dev.set_freq(c["freq"])
            self.mark = self.dev.total + int(0.02 * 6e6)          # drop 20 ms after a retune
        if changed & {"mode", "cell", "shift", "groups", "freq"}:
            if c["mode"] == "lte":
                self.proc = LteCsi(cell=c["cell"], shift_hz=c["shift"], kmax=164)
                carrier = c["freq"] + c["shift"]
            else:
                self.proc = SpectrumCsi(ngroups=int(np.clip(c["groups"], 8, 256)))
                carrier = c["freq"]
            self.labels = [round((carrier + f) / 1e6, 4) for f in self.proc.freq_offsets]
            self.tracker = MotionTracker(self.proc.ngroups, fr=c["fps"])
            self.dyn = DynamicPaths(self.proc.pilot_f, self.proc.pilot_k, fr=c["fps"]) if c["mode"] == "lte" else None
        elif changed & {"fps"}:
            self.tracker = MotionTracker(self.proc.ngroups, fr=c["fps"])
            if self.dyn is not None:
                self.dyn = DynamicPaths(self.proc.pilot_f, self.proc.pilot_k, fr=c["fps"])
        self.send(self.status())

    def _handle_cmds(self):
        with self._lock:
            cmds, self._cmds = self._cmds, []
            pend, self._pending = self._pending, {}
        if pend:
            old = dict(self.cfg)
            self.cfg.update(pend)
            changed = {k for k in pend if old[k] != self.cfg[k]}
            if changed:
                self._configure(changed)
        for cmd in cmds:
            a = cmd.get("action")
            if a == "calibrate":
                self.tracker.calibrate(float(cmd.get("seconds", 10)))
            elif a == "auto_baseline":
                self.tracker.clear_calibration()
            elif a == "record":
                if self.rec is None:
                    self.rec = dict(t=[], amp=[], motion=[], lock=[], marks=[], cfg=dict(self.cfg),
                                    labels=list(self.labels), started=time.strftime("%Y%m%d_%H%M%S"))
                else:
                    self._finish_recording()
            elif a == "mark" and self.rec is not None:
                self.rec["marks"].append((time.time(), str(cmd.get("label", "mark"))))
            if a in ("calibrate", "auto_baseline", "record", "mark"):
                self.send(self.status())

    def _paths_payload(self):
        d = self.dyn
        out = {"tau_us": np.round(d.tau * 1e6, 3).tolist()}
        rd = d.delay_doppler()
        if rd is not None:
            fd, P = rd
            P = P[:, ::2]
            out["rd"] = {"fd": np.round(fd, 3).tolist(), "tau_us": np.round(d.tau[::2] * 1e6, 3).tolist(),
                         "p": np.round(P - P.max(), 1).ravel().tolist(), "rows": int(P.shape[0]),
                         "cols": int(P.shape[1])}
        m = d.music()
        if m is not None:
            out["music"] = {"p": np.round(m["p"], 2).tolist(), "paths": m["paths"], "peaks": m["peaks"],
                            "eig_db": np.round(m["eig_db"], 1).tolist()}
        co = d.coherence()
        if co is not None:
            out["coh"] = {"lag": np.round(co[0], 3).tolist(), "rho": np.round(co[1], 4).tolist(), "tc": co[2]}
        return out

    def _finish_recording(self):
        r, self.rec = self.rec, None
        if not r or not r["t"]:
            return
        os.makedirs(REC_DIR, exist_ok=True)
        path = os.path.join(REC_DIR, f"csi_{r['started']}.npz")
        np.savez(path, t=np.array(r["t"]), amp=np.array(r["amp"], np.float32), motion=np.array(r["motion"]),
                 lock=np.array(r["lock"]), freqs_mhz=np.array(r["labels"]),
                 mark_t=np.array([m[0] for m in r["marks"]]), mark_label=np.array([m[1] for m in r["marks"]]),
                 cfg=str(r["cfg"]), H=np.array(r.get("H", []), np.complex64),
                 pilot_f=getattr(self.proc, "pilot_f", np.array([])))
        self.send({"type": "info", "message": f"Saved {len(r['t'])} frames to {path}"})

    def _run(self):
        try:
            self.dev.set_samplerate(6_000_000)
            self._configure(set(DEFAULTS))
            self.dev.start()
            next_t = time.perf_counter()
            n_frames, t_rate = 0, time.perf_counter()
            while not self._stop.is_set():
                self._handle_cmds()
                x, _ = self.dev.latest(self.proc.need, after=self.mark, timeout=1.0)
                if x is None:
                    self.send({"type": "error", "message": "no samples from the device"})
                    continue
                amp, q = self.proc.process(x)
                ok = q.get("lock", True)
                now = time.time()
                frame = {"type": "frame", "t": round(now, 3), "lock": ok, "q": q}
                if ok:
                    rel, act, ratio, motion = self.tracker.push(amp)
                    frame.update(
                        amp_db=np.round(20 * np.log10(amp + 1e-12), 2).tolist(),
                        rel=np.round(np.nan_to_num(rel), 2).tolist(),
                        act=np.round(act, 2).tolist(),
                        ratio=np.round(ratio, 2).tolist(),
                        motion=round(motion, 2),
                        moving=bool(motion > self.cfg["threshold"]),
                        calibrating=self.tracker.cal_until is not None,
                    )
                    if self.tracker.count % 10 == 0:
                        fs = self.tracker.fluctuation_spectrum()
                        if fs is not None:
                            frame["fspec"] = {"f": np.round(fs[0], 3).tolist(), "p": np.round(fs[1], 2).tolist()}
                    if self.dyn is not None and self.proc.last_H is not None:
                        dyn_db, dtau = self.dyn.push(self.proc.last_H)
                        frame["dyn_db"] = round(dyn_db, 2)
                        if self.dyn.n % 10 == 5:
                            frame["paths"] = self._paths_payload()
                    if self.rec is not None:
                        self.rec["t"].append(now); self.rec["amp"].append(amp)
                        self.rec["motion"].append(motion); self.rec["lock"].append(ok)
                        if getattr(self.proc, "last_H", None) is not None:
                            self.rec.setdefault("H", []).append(self.proc.last_H.copy())
                self.send(frame)
                n_frames += 1
                el = time.perf_counter() - t_rate
                if el > 2:
                    self.fps_meas = n_frames / el
                    n_frames, t_rate = 0, time.perf_counter()
                    self.send(self.status())
                next_t += 1.0 / self.cfg["fps"]
                dt = next_t - time.perf_counter()
                if dt > 0:
                    time.sleep(dt)
                else:
                    next_t = time.perf_counter()
        except Exception as e:
            traceback.print_exc()
            self.send({"type": "error", "message": f"engine stopped: {e}"})
