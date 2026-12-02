"""Live channel-state ("CSI") viewer for the Airspy Mini.

    python server.py            # real Airspy on the 765 MHz LTE cell, GUI at http://localhost:8770
    python server.py --sim      # synthetic LTE cell with a simulated person (15 s moving / 15 s still)

HTTP on --port serves the page; a WebSocket on --port+1 streams JSON frames (~20 per second).
Close SDR++ and the waterfall app first: only one program can own the Airspy.
"""
from __future__ import annotations

import argparse
import asyncio
import functools
import http.server
import json
import os
import socket
import sys
import threading
import webbrowser

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

import stream
from csi_engine import CsiEngine

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


class _HTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = False      # on Windows this would let two copies share a port silently
    daemon_threads = True


def _free(host, port):
    with socket.socket() as s:
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def start_http(host, port):
    handler = functools.partial(QuietHandler, directory=STATIC)
    for p in range(port, port + 40, 2):
        if _free(host, p) and _free(host, p + 1):
            try:
                httpd = _HTTPServer((host, p), handler)
            except OSError:
                continue
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            if p != port:
                print(f"Port {port} busy (another copy running?); using {p}.")
            return httpd, p
    raise OSError(f"no free port pair from {port}")


class Hub:
    def __init__(self, loop):
        self.loop = loop
        self.clients: dict = {}

    def _push(self, msg, droppable):
        for q in list(self.clients.values()):
            if droppable and q.qsize() > 10:
                continue
            q.put_nowait(msg)

    def send(self, obj: dict):
        # browsers' JSON.parse rejects NaN/Infinity
        msg = json.dumps(obj, default=str).replace("-Infinity", "null").replace("Infinity", "null").replace("NaN", "null")
        try:
            self.loop.call_soon_threadsafe(self._push, msg, obj.get("type") == "frame")
        except RuntimeError:
            pass


async def handler(ws, hub, engine):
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
            elif msg.get("type") == "cmd":
                engine.command(msg)
    except ConnectionClosed:
        pass
    finally:
        task.cancel()
        hub.clients.pop(ws, None)


async def main_async(a):
    hub = Hub(asyncio.get_running_loop())
    try:
        httpd, port = start_http(a.host, a.port)
    except OSError as e:
        sys.exit(f"Could not open a web port: {e}")
    dev = stream.LteSimDevice() if a.sim else stream.RingAirspy(a.dll)
    try:
        dev.open()
    except Exception as e:
        httpd.shutdown()
        sys.exit(f"Could not open the Airspy: {e}\nIs it plugged in, and are SDR++ and the waterfall app closed? "
                 "Use --sim to try the page without it.")
    print("Device:", dev.info.get("firmware"))
    engine = CsiEngine(dev, hub.send)
    init = {"freq": int(a.freq * 1e6), "gain": a.gain, "cell": a.cell, "mode": a.mode}
    engine.cfg.update(init)
    try:
        async with serve(lambda ws: handler(ws, hub, engine), a.host, port + 1, compression=None):
            engine.start()
            url = f"http://localhost:{port}/"
            print(f"GUI: {url}   (WebSocket on {port + 1})   Ctrl+C to quit")
            if not a.no_browser:
                threading.Timer(0.8, webbrowser.open, args=(url,)).start()
            await asyncio.Future()
    finally:
        print("Shutting down...")
        engine.shutdown()
        dev.close()
        httpd.shutdown()


def main():
    p = argparse.ArgumentParser(description="Live Airspy channel-state (CSI) viewer")
    p.add_argument("--sim", action="store_true", help="simulated LTE cell, no hardware")
    p.add_argument("--dll", help="path to airspy.dll")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8770)
    p.add_argument("--freq", type=float, default=765.4, help="tune frequency in MHz (LTE carrier = this + 0.1)")
    p.add_argument("--cell", type=int, default=388, help="LTE physical cell ID")
    p.add_argument("--gain", type=int, default=12, help="Airspy linearity gain 0-21")
    p.add_argument("--mode", default="lte", choices=["lte", "spectrum"])
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()
    try:
        asyncio.run(main_async(a))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
