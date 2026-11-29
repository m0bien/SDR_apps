"""Airspy waterfall / sweep server.

    python server.py            # real Airspy, GUI at http://localhost:8765
    python server.py --sim      # simulated device, no hardware needed

Serves the web GUI over HTTP on --port and a WebSocket on --port+1.
Binary frame format sent to the browser:
    uint32 little-endian header length | UTF-8 JSON header | float32 dB values
"""
from __future__ import annotations

import argparse
import asyncio
import functools
import http.server
import json
import os
import signal
import struct
import sys
import threading
import webbrowser

import numpy as np
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

import airspy
from engine import Engine

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


class _HTTPServer(http.server.ThreadingHTTPServer):
    # On Windows SO_REUSEADDR lets two programs share a port silently; don't use it.
    allow_reuse_address = False
    daemon_threads = True


def _port_free(host: str, port: int) -> bool:
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def start_http(host: str, port: int, tries: int = 20):
    """Bind the HTTP server on `port`, or the next free port whose port+1 is also free (for the WebSocket)."""
    handler = functools.partial(QuietHandler, directory=STATIC)
    last_err = None
    for p in range(port, port + 2 * tries, 2):
        if not (_port_free(host, p) and _port_free(host, p + 1)):
            continue
        try:
            httpd = _HTTPServer((host, p), handler)
        except OSError as e:  # in use, or in a Windows reserved range (WinError 10013)
            last_err = e
            continue
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        if p != port:
            print(f"Port {port} is busy or reserved (is another copy of this app already running?); using {p}.")
        return httpd, p
    raise OSError(f"No free port pair found from {port} upward: {last_err}")


class Hub:
    """Keeps the set of connected browsers and fans out messages from the engine thread."""

    def __init__(self, loop: asyncio.AbstractEventLoop):
        self.loop = loop
        self.clients: dict = {}  # ws -> asyncio.Queue

    def _push(self, msg, drop_ok: bool):
        for q in list(self.clients.values()):
            if drop_ok and q.qsize() > 4:
                continue  # slow client: skip spectrum frames rather than fall behind
            q.put_nowait(msg)

    def frame(self, header: dict, data: np.ndarray):
        h = json.dumps(header).encode()
        msg = struct.pack("<I", len(h)) + h + data.astype("<f4").tobytes()
        self._post(msg, True)

    def status(self, obj: dict):
        self._post(json.dumps(obj), False)

    def _post(self, msg, drop_ok: bool):
        # called from the engine thread; the loop may already be closed during shutdown
        try:
            self.loop.call_soon_threadsafe(self._push, msg, drop_ok)
        except RuntimeError:
            pass


async def client_handler(ws, hub: Hub, engine: Engine):
    q: asyncio.Queue = asyncio.Queue()
    hub.clients[ws] = q
    await ws.send(json.dumps(engine.status()))

    async def sender():
        while True:
            await ws.send(await q.get())

    task = asyncio.create_task(sender())
    try:
        async for raw in ws:
            try:
                msg = json.loads(raw)
            except ValueError:
                continue
            if msg.get("type") == "set":
                engine.update(msg.get("values", {}))
            elif msg.get("type") == "get_status":
                await ws.send(json.dumps(engine.status()))
    except ConnectionClosed:
        pass
    finally:
        task.cancel()
        hub.clients.pop(ws, None)


async def main_async(args):
    loop = asyncio.get_running_loop()
    hub = Hub(loop)

    # Bind the ports first, so a port problem never leaves the Airspy half-opened.
    try:
        httpd, port = start_http(args.host, args.port)
    except OSError as e:
        print(f"\nCould not open a web port: {e}\nTry another one, e.g.  python server.py --port 9000")
        sys.exit(1)

    if args.sim:
        dev = airspy.SimDevice()
    else:
        dev = airspy.AirspyDevice(args.dll)
    try:
        dev.open()
    except Exception as e:
        httpd.shutdown()
        print(f"\nCould not open the Airspy: {e}\n"
              "Is it plugged in, and are SDR++ and any other copy of this app closed? "
              "Use --sim to try the GUI without it.")
        sys.exit(1)
    print("Device:", dev.info)

    engine = Engine(dev, hub.frame, hub.status)
    init = {"mode": args.mode, "center": int(args.center * 1e6),
            "sweep_start": int(args.start * 1e6), "sweep_stop": int(args.stop * 1e6)}
    if args.samplerate:
        init["samplerate"] = int(args.samplerate * 1e6)
    else:
        init["samplerate"] = max(dev.info.get("samplerates") or [6_000_000])
    engine.update(init)

    stop = asyncio.Event()
    try:
        loop.add_signal_handler(signal.SIGINT, stop.set)
    except NotImplementedError:
        pass  # Windows: KeyboardInterrupt is raised instead

    try:
        async with serve(lambda ws: client_handler(ws, hub, engine), args.host, port + 1,
                         max_size=2 ** 20, compression=None):
            engine.start()
            url = f"http://{'localhost' if args.host in ('0.0.0.0', '127.0.0.1') else args.host}:{port}/"
            print(f"GUI: {url}   (WebSocket on port {port + 1})  Ctrl+C to quit")
            if not args.no_browser:
                threading.Timer(0.8, webbrowser.open, args=(url,)).start()
            await stop.wait()
    finally:
        print("Shutting down...")
        engine.shutdown()
        dev.close()
        httpd.shutdown()


def main():
    p = argparse.ArgumentParser(description="Airspy spectrum / waterfall / sweep web app")
    p.add_argument("--sim", action="store_true", help="use a simulated device (no hardware)")
    p.add_argument("--dll", help="path to airspy.dll (default: auto-detect under %%LOCALAPPDATA%%\\Programs\\airspy-tools)")
    p.add_argument("--host", default="127.0.0.1", help="bind address (0.0.0.0 to allow other machines on your LAN)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--mode", default="live", choices=["live", "sweep"])
    p.add_argument("--center", type=float, default=100.0, help="live center frequency, MHz")
    p.add_argument("--start", type=float, default=88.0, help="sweep start, MHz")
    p.add_argument("--stop", type=float, default=108.0, help="sweep stop, MHz")
    p.add_argument("--samplerate", type=float, help="MSPS (Airspy Mini: 3 or 6)")
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()
    try:
        asyncio.run(main_async(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
