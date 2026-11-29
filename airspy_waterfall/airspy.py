"""Minimal ctypes wrapper around libairspy (airspy.dll) plus a simulated device.

Both device classes expose the same interface:
    open(), close(), samplerates(), set_samplerate(hz), set_freq(hz),
    set_gain(mode, ...), start(), stop(), collect(n, skip_blocks, timeout)
`collect` returns a complex64 numpy array of exactly n IQ samples that were
captured after `skip_blocks` callback blocks have been thrown away (used to
discard samples still in flight from before a retune).
"""
from __future__ import annotations

import ctypes as C
import glob
import os
import threading
import time

import numpy as np

# ---------------------------------------------------------------- DLL lookup

DEFAULT_DLL_GLOBS = [
    os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "airspy-tools", "*", "x64", "airspy.dll"),
    os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "airspy-tools", "x64", "airspy.dll"),
]


def find_dll(explicit: str | None = None) -> str:
    candidates = []
    if explicit:
        candidates.append(explicit)
    if os.environ.get("AIRSPY_DLL"):
        candidates.append(os.environ["AIRSPY_DLL"])
    for g in DEFAULT_DLL_GLOBS:
        candidates.extend(sorted(glob.glob(g)))
    for c in candidates:
        if c and os.path.isfile(c):
            return c
    raise FileNotFoundError(
        "airspy.dll not found. Pass --dll <path> or set AIRSPY_DLL. Looked in: " + "; ".join(DEFAULT_DLL_GLOBS)
    )


# ---------------------------------------------------------------- libairspy types

AIRSPY_SUCCESS = 0
AIRSPY_TRUE = 1
AIRSPY_SAMPLE_FLOAT32_IQ = 0

ERRORS = {
    0: "SUCCESS", 1: "TRUE", -2: "INVALID_PARAM", -5: "NOT_FOUND (device missing or in use by another app, e.g. SDR++)",
    -6: "BUSY", -11: "NO_MEM", -1000: "LIBUSB", -1001: "THREAD", -1002: "STREAMING_THREAD_ERR",
    -1003: "STREAMING_STOPPED", -9999: "OTHER",
}


class AirspyTransfer(C.Structure):
    _fields_ = [
        ("device", C.c_void_p),
        ("ctx", C.c_void_p),
        ("samples", C.c_void_p),
        ("sample_count", C.c_int),
        ("dropped_samples", C.c_uint64),
        ("sample_type", C.c_int),
    ]


CALLBACK = C.CFUNCTYPE(C.c_int, C.POINTER(AirspyTransfer))


class AirspyError(RuntimeError):
    pass


class _Collector:
    """Gathers callback blocks until `need` samples are collected."""

    def __init__(self, need: int, skip_blocks: int):
        self.need = need
        self.skip = skip_blocks
        self.parts: list[np.ndarray] = []
        self.have = 0
        self.done = threading.Event()

    def feed(self, block: np.ndarray) -> bool:
        if self.skip > 0:
            self.skip -= 1
            return False
        take = min(len(block), self.need - self.have)
        self.parts.append(block[:take].copy())
        self.have += take
        if self.have >= self.need:
            self.done.set()
            return True
        return False

    def result(self) -> np.ndarray:
        return np.concatenate(self.parts) if len(self.parts) > 1 else self.parts[0]


class _BaseDevice:
    def __init__(self):
        self._lock = threading.Lock()
        self._collector: _Collector | None = None
        self.dropped = 0
        self.blocks = 0

    def _deliver(self, block: np.ndarray):
        with self._lock:
            col = self._collector
            if col is not None and col.feed(block):
                self._collector = None

    def collect(self, n: int, skip_blocks: int = 0, timeout: float = 2.0) -> np.ndarray | None:
        col = _Collector(n, skip_blocks)
        with self._lock:
            self._collector = col
        if not col.done.wait(timeout):
            with self._lock:
                if self._collector is col:
                    self._collector = None
            return None
        return col.result()


# ---------------------------------------------------------------- real device

class AirspyDevice(_BaseDevice):
    FREQ_MIN = 24_000_000
    FREQ_MAX = 1_800_000_000

    def __init__(self, dll_path: str | None = None):
        super().__init__()
        self.dll_path = find_dll(dll_path)
        dll_dir = os.path.dirname(self.dll_path)
        if hasattr(os, "add_dll_directory"):
            self._dll_dir_handle = os.add_dll_directory(dll_dir)
        self.lib = C.CDLL(self.dll_path)
        self._setup_prototypes()
        self.dev = C.c_void_p()
        self._cb = CALLBACK(self._on_samples)  # keep a reference so it isn't GC'd
        self.streaming = False
        self.info = {}

    def _setup_prototypes(self):
        L = self.lib
        vp = C.c_void_p
        L.airspy_init.restype = C.c_int
        L.airspy_exit.restype = C.c_int
        L.airspy_open.argtypes = [C.POINTER(vp)]
        L.airspy_close.argtypes = [vp]
        L.airspy_get_samplerates.argtypes = [vp, C.POINTER(C.c_uint32), C.c_uint32]
        L.airspy_set_samplerate.argtypes = [vp, C.c_uint32]
        L.airspy_set_sample_type.argtypes = [vp, C.c_int]
        L.airspy_set_freq.argtypes = [vp, C.c_uint32]
        for name in ("airspy_set_lna_gain", "airspy_set_mixer_gain", "airspy_set_vga_gain",
                     "airspy_set_lna_agc", "airspy_set_mixer_agc", "airspy_set_linearity_gain",
                     "airspy_set_sensitivity_gain", "airspy_set_rf_bias"):
            getattr(L, name).argtypes = [vp, C.c_uint8]
        L.airspy_start_rx.argtypes = [vp, CALLBACK, vp]
        L.airspy_stop_rx.argtypes = [vp]
        L.airspy_is_streaming.argtypes = [vp]
        L.airspy_version_string_read.argtypes = [vp, C.c_char_p, C.c_uint8]
        L.airspy_error_name.restype = C.c_char_p
        L.airspy_error_name.argtypes = [C.c_int]

    def _check(self, rc: int, what: str):
        if rc != AIRSPY_SUCCESS:
            name = ERRORS.get(rc) or (self.lib.airspy_error_name(rc) or b"?").decode()
            raise AirspyError(f"{what} failed: {rc} {name}")

    # -- lifecycle
    def open(self):
        self._check(self.lib.airspy_init(), "airspy_init")
        rc = self.lib.airspy_open(C.byref(self.dev))
        if rc != AIRSPY_SUCCESS:
            self.lib.airspy_exit()
            self._check(rc, "airspy_open")
        self._check(self.lib.airspy_set_sample_type(self.dev, AIRSPY_SAMPLE_FLOAT32_IQ), "set_sample_type")
        buf = C.create_string_buffer(255)
        if self.lib.airspy_version_string_read(self.dev, buf, 255) == AIRSPY_SUCCESS:
            s = buf.value.decode("ascii", errors="replace")
            self.info["firmware"] = "".join(ch for ch in s if 32 <= ord(ch) < 127).strip()
        self.info["dll"] = self.dll_path
        self.info["samplerates"] = self.samplerates()

    def close(self):
        try:
            self.stop()
        finally:
            if self.dev:
                self.lib.airspy_close(self.dev)
                self.dev = C.c_void_p()
            self.lib.airspy_exit()

    def samplerates(self) -> list[int]:
        n = C.c_uint32(0)
        self._check(self.lib.airspy_get_samplerates(self.dev, C.byref(n), 0), "get_samplerates(count)")
        arr = (C.c_uint32 * n.value)()
        self._check(self.lib.airspy_get_samplerates(self.dev, arr, n.value), "get_samplerates")
        return sorted(int(x) for x in arr)

    # -- settings
    def set_samplerate(self, hz: int):
        was = self.streaming
        if was:
            self.stop()
        self._check(self.lib.airspy_set_samplerate(self.dev, int(hz)), "set_samplerate")
        if was:
            self.start()

    def set_freq(self, hz: int):
        hz = int(min(max(hz, self.FREQ_MIN), self.FREQ_MAX))
        self._check(self.lib.airspy_set_freq(self.dev, hz), "set_freq")
        return hz

    def set_gain(self, mode: str, value: int = 10, lna: int = 8, mixer: int = 8, vga: int = 8,
                 lna_agc: bool = False, mixer_agc: bool = False):
        L, d = self.lib, self.dev
        if mode == "linearity":
            self._check(L.airspy_set_linearity_gain(d, int(np.clip(value, 0, 21))), "set_linearity_gain")
        elif mode == "sensitivity":
            self._check(L.airspy_set_sensitivity_gain(d, int(np.clip(value, 0, 21))), "set_sensitivity_gain")
        else:  # manual
            self._check(L.airspy_set_lna_agc(d, 1 if lna_agc else 0), "set_lna_agc")
            self._check(L.airspy_set_mixer_agc(d, 1 if mixer_agc else 0), "set_mixer_agc")
            if not lna_agc:
                self._check(L.airspy_set_lna_gain(d, int(np.clip(lna, 0, 14))), "set_lna_gain")
            if not mixer_agc:
                self._check(L.airspy_set_mixer_gain(d, int(np.clip(mixer, 0, 15))), "set_mixer_gain")
            self._check(L.airspy_set_vga_gain(d, int(np.clip(vga, 0, 15))), "set_vga_gain")

    # -- streaming
    def _on_samples(self, transfer_p):
        try:
            t = transfer_p.contents
            self.blocks += 1
            if t.dropped_samples:
                self.dropped += int(t.dropped_samples)
            if self._collector is not None and t.samples:
                n = int(t.sample_count)
                fp = C.cast(t.samples, C.POINTER(C.c_float))
                block = np.ctypeslib.as_array(fp, shape=(2 * n,)).view(np.complex64)
                self._deliver(block)
        except Exception:  # never let an exception escape into C
            pass
        return 0

    def start(self):
        if not self.streaming:
            self._check(self.lib.airspy_start_rx(self.dev, self._cb, None), "start_rx")
            self.streaming = True

    def stop(self):
        if self.streaming:
            self.lib.airspy_stop_rx(self.dev)
            self.streaming = False


# ---------------------------------------------------------------- simulated device

class SimDevice(_BaseDevice):
    """Fake Airspy for testing the GUI without hardware: a few carriers + noise."""

    FREQ_MIN = AirspyDevice.FREQ_MIN
    FREQ_MAX = AirspyDevice.FREQ_MAX
    BLOCK = 65536

    def __init__(self):
        super().__init__()
        self.fs = 6_000_000
        self.freq = 100_000_000
        self.streaming = False
        self._thread = None
        self._rng = np.random.default_rng(1)
        self.info = {"firmware": "simulated", "dll": "-", "samplerates": [3_000_000, 6_000_000]}
        # (frequency Hz, amplitude) - FM broadcast band, airband, 433 ISM, 446 PMR, GSM-ish
        self.carriers = [(f * 1e6, 0.05) for f in (88.5, 91.3, 94.7, 97.1, 100.0, 102.5, 104.9, 106.8)]
        self.carriers += [(118.1e6, 0.01), (124.35e6, 0.006), (433.92e6, 0.02), (446.006e6, 0.01),
                          (935.2e6, 0.03), (1090e6, 0.01)]

    def open(self):
        pass

    def close(self):
        self.stop()

    def samplerates(self):
        return self.info["samplerates"]

    def set_samplerate(self, hz):
        self.fs = int(hz)

    def set_freq(self, hz):
        self.freq = int(min(max(hz, self.FREQ_MIN), self.FREQ_MAX))
        return self.freq

    def set_gain(self, *a, **k):
        pass

    def _run(self):
        t0 = 0
        while self.streaming:
            n = self.BLOCK
            noise = (self._rng.standard_normal(n) + 1j * self._rng.standard_normal(n)).astype(np.complex64) * 3e-4
            t = (np.arange(n) + t0) / self.fs
            for f, a in self.carriers:
                df = f - self.freq
                if abs(df) < self.fs / 2:
                    # light FM wobble so the waterfall looks alive
                    df += 20e3 * np.sin(2 * np.pi * 0.3 * t[0] + f)
                    noise += (a * np.exp(2j * np.pi * df * t)).astype(np.complex64)
            t0 += n
            self.blocks += 1
            if self._collector is not None:
                self._deliver(noise)
            time.sleep(n / self.fs)

    def start(self):
        if not self.streaming:
            self.streaming = True
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def stop(self):
        self.streaming = False
        if self._thread:
            self._thread.join(timeout=1)
            self._thread = None
