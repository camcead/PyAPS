#!/usr/bin/env python
"""Repeatable benchmark of aps_explorer: starts the real server (the same gunicorn command as the Docker image), drives the
real page in a headless Chromium and writes one JSON file with times, bytes, server CPU and server memory per step.

    python tools/bench_explorer.py --code <checkout>/py --config bench.json --out before.json

``bench.json`` lists the datasets, with fixed target/bin ids so that every run does the same work::

    {"mos": {"query": {"kind": "l2", "outpath": "...", "headname": "..."}, "ids": [1, 2, 3],
             "tabs": ["redrock", "rvs", "ppxf"], "maps": [2, 2], "cube": true, "color_by": ["mos-color-by", "snr"]}}

Needs ``playwright`` and ``psutil`` (neither is a dependency of PyAPS). Nothing outside the local server is contacted: the sky
server is played by the script (an empty survey), so the sky background is never part of a number; ``--sky`` lets the page
reach the real one, for screenshots. The server is started in
multi-session mode without weaveOR authentication, on the loopback interface, and is stopped at the end.
"""

import argparse
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request

import psutil
from playwright.sync_api import sync_playwright

# Marks every plot now on the page; a plot counts as drawn anew once its data object is another one.
_MARK_JS = """(sel) => { document.querySelectorAll(sel + ' .js-plotly-plot').forEach(g => { g._benchData = g.data; }); }"""
_DRAWN_JS = """([sel, n]) => {
    const gs = Array.from(document.querySelectorAll(sel + ' .js-plotly-plot'));
    const ok = gs.filter(g => g.data && g.data.length && g._fullLayout && g.data !== g._benchData && g.querySelector('.main-svg'));
    return ok.length >= n;
}"""


class Server:
    def __init__(self, code, port, threads, python):
        self.port = port
        env = dict(os.environ, PYTHONPATH=code, PYAPS_EXPLORER_MULTI_SESSION="1", PYTHONUNBUFFERED="1",
                   PYAPS_EXPLORER_NO_JUPYTER_PROXY="1")
        env.pop("PYAPS_EXPLORER_REQUIRE_WEAVEOR_AUTH", None)
        self.log = tempfile.NamedTemporaryFile("w+", suffix=".log", delete=False)
        t0 = time.time()
        self.proc = subprocess.Popen(
            [python, "-m", "gunicorn", "--workers", "1", "--worker-class", "gthread", "--threads", str(threads),
             "--timeout", "600", "--bind", f"127.0.0.1:{port}", "PyAPS.wsgi:server"],
            env=env, stdout=self.log, stderr=subprocess.STDOUT, cwd=tempfile.gettempdir())
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2).read()
                break
            except Exception:
                if self.proc.poll() is not None or time.time() - t0 > 300:
                    raise SystemExit(f"server did not start, see {self.log.name}")
                time.sleep(0.05)
        self.start_s = time.time() - t0
        self.worker = psutil.Process(self.proc.pid).children()[0]
        self.peak = 0
        self._stop = False
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self):
        while not self._stop:
            try:
                self.peak = max(self.peak, self.worker.memory_full_info().uss)
            except psutil.Error:
                return
            time.sleep(0.2)

    def usage(self):
        m = self.worker.memory_full_info()
        c = self.worker.cpu_times()
        io = self.worker.io_counters()
        return dict(private_mb=m.uss / 1e6, rss_mb=m.rss / 1e6, cpu_s=c.user + c.system, read_mb=io.read_chars / 1e6)

    def stop(self):
        self._stop = True
        self.proc.terminate()
        self.proc.wait(30)


# An empty HiPS survey: the page finds its sky server at once and gets no tile from it.
_EMPTY_SKY = ("creator_did = ivo://CDS/P/DSS2/color\nobs_title = empty\nhips_version = 1.4\nhips_order = 9\nhips_order_min = 0\n"
              "hips_frame = equatorial\nhips_tile_format = jpeg\nhips_tile_width = 512\ndataproduct_type = image\n"
              "hips_status = public mirror clonableOnce\n")


def _fake_sky(route):
    url = route.request.url
    if "/properties" in url:
        route.fulfill(status=200, body=_EMPTY_SKY, headers={"Access-Control-Allow-Origin": "*", "Content-Type": "text/plain"})
    else:
        route.fulfill(status=404, body="", headers={"Access-Control-Allow-Origin": "*"})


class User:
    """One browser session (its own cookies and its own browser cache)."""

    def __init__(self, browser, base, sky=False):
        self.base = base
        self.ctx = browser.new_context(viewport=dict(width=1700, height=1300))
        if not sky:
            self.ctx.route(lambda url: url.startswith("http") and not url.startswith(base), _fake_sky)
        self.page = self.ctx.new_page()
        self.bytes = 0
        self.poll_bytes = 0
        self.n = 0
        self.last = 0.0
        self.open = {}
        self.errors = []
        cdp = self.ctx.new_cdp_session(self.page)
        cdp.send("Network.enable")
        polls = set()

        def sent(e):
            if not e["request"]["url"].startswith(base):
                polls.add(e["requestId"])
                return
            body = e["request"].get("postData") or ""
            if '"log-poll' in body:
                polls.add(e["requestId"])
            else:
                self.open[e["requestId"]] = e["request"]["url"] + " " + body[:300]

        def done(e):
            if e["requestId"] in polls:
                self.poll_bytes += e.get("encodedDataLength", 0)
                return
            self.bytes += e.get("encodedDataLength", 0)
            self.open.pop(e["requestId"], None)
            self.n += 1
            self.last = time.time()

        cdp.on("Network.requestWillBeSent", sent)
        cdp.on("Network.loadingFinished", done)
        cdp.on("Network.loadingFailed", lambda e: self.open.pop(e["requestId"], None))
        self.page.on("pageerror", lambda e: self.errors.append(str(e)[:200]))

    def settle(self, quiet=0.6, timeout=120):
        t0 = time.time()
        while time.time() - t0 < timeout:
            self.page.wait_for_timeout(50)
            if not self.open and time.time() - max(self.last, t0) > quiet:
                return
        raise RuntimeError(f"the page did not settle, still waiting for {list(self.open.values())[:5]}")

    def step(self, server, action, sel="#tab-content", n=1, timeout=600):
        """Run `action`; time until `n` plots inside `sel` are drawn anew, and until the last answer of the server. With `n=0` only
        the latter: for an action that draws no plot."""
        self.settle(0.3)
        self.page.evaluate(_MARK_JS, sel)
        u0, b0, n0, t0 = server.usage(), self.bytes, self.n, time.time()
        self.last = t0
        action()
        if n:
            self.page.wait_for_function(_DRAWN_JS, arg=[sel, n], timeout=timeout * 1000, polling=20)
        drawn = time.time() - t0
        self.settle()
        u1 = server.usage()
        return dict(drawn_s=round(drawn, 3) if n else None, all_s=round(max(self.last - t0, drawn), 3), kb=round((self.bytes - b0) / 1e3, 1),
                    requests=self.n - n0, cpu_s=round(u1["cpu_s"] - u0["cpu_s"], 3),
                    read_mb=round(u1["read_mb"] - u0["read_mb"], 1), private_mb=round(u1["private_mb"], 1),
                    rss_mb=round(u1["rss_mb"], 1))

    def select(self, item):
        # what the page itself does on a click in the sky map (see "objectClicked" in aps_explorer.py)
        self.page.evaluate("(i) => window.dash_clientside.set_props('selected-item', {data: i})", item)

    def set(self, cid, **props):
        self.page.evaluate("([i, p]) => window.dash_clientside.set_props(i, p)", [cid, props])


def _median(steps):
    return {k: round(statistics.median(s[k] for s in steps), 3) for k in steps[0]}


class _Steps(dict):
    """Shows every step as soon as it is measured."""

    def __setitem__(self, name, value):
        super().__setitem__(name, value)
        print(f"{time.strftime('%H:%M:%S')} {name}: {json.dumps(value)}", flush=True)


def run_dataset(browser, args, name, cfg):
    server = Server(args.code, args.port, args.threads, args.python)
    base = f"http://127.0.0.1:{args.port}/"
    url = base + "?" + urllib.parse.urlencode(cfg["query"], doseq=True)
    out = _Steps(server_start_s=round(server.start_s, 2), idle_private_mb=round(server.usage()["private_mb"], 1))
    try:
        user = User(browser, base, args.sky)
        out["empty_page"] = _open(user, server, base, None)
        out["first_open"] = _open(user, server, url, "#tab-content")
        out["repeat_open"] = _open(user, server, base, "#tab-content")
        if args.shots:
            user.page.wait_for_timeout(1500)
            user.page.screenshot(path=f"{args.shots}_{name}_page.png", full_page=True)
        ids = cfg["ids"]
        out["select"] = _median([user.step(server, lambda i=i: user.select(i)) for i in ids])
        for tab in cfg.get("tabs", []):
            others = [t for t in cfg["tabs"] if t != tab]
            if others:
                user.step(server, lambda: user.set("tabs", value=others[0]))
            steps = [user.step(server, lambda: user.set("tabs", value=tab))]
            steps += [user.step(server, lambda i=i: user.select(i)) for i in ids[:3]]
            out[f"tab_{tab}"] = _median(steps)
            if args.shots:
                _shot(user.page.locator("#tab-content"), f"{args.shots}_{name}_{tab}.png")
        if cfg.get("color_by"):
            cid, value = cfg["color_by"]
            out["map_quantity"] = user.step(server, lambda: user.set(cid, value=value), n=0)  # the map; its spectra stay
        if cfg.get("maps"):
            rows, cols = cfg["maps"]
            user.set("extra-map-rows-dd", value=rows)
            user.settle()
            out["extra_maps"] = user.step(server, lambda: user.set("extra-map-cols-dd", value=cols),
                                          sel="#extra-map-panels-grid", n=rows * cols)
            out["select_with_maps"] = _median([user.step(server, lambda i=i: user.select(i)) for i in ids[:3]])
            if args.shots:
                _shot(user.page.locator("#extra-map-panels-section"), f"{args.shots}_{name}_maps.png")
        if cfg.get("cube"):
            radio = user.page.locator("#map-mode input")
            out["cube_open"] = user.step(server, lambda: radio.nth(1).click(), sel="#flux-cube-container")
            out["cube_select"] = _median([user.step(server, lambda i=i: user.select(i), sel="#flux-cube-container")
                                          for i in ids[:3]])
            if args.shots:
                user.page.wait_for_timeout(1500)
                _shot(user.page.locator("#flux-cube-container"), f"{args.shots}_{name}_cube.png")
            radio.nth(0).click()
            user.settle()
        out["page_errors"] = user.errors
        # further people open the same dataset, each in a browser of their own
        more = []
        for _ in range(args.users - 1):
            u = User(browser, base, args.sky)
            more.append(u)
            out.setdefault("next_users", []).append(_open(u, server, url, "#tab-content"))
        out["users_private_mb"] = round(server.usage()["private_mb"], 1)
        out["together"] = _together(server, [user] + more, ids)
        out["peak_private_mb"] = round(server.peak / 1e6, 1)
        t0, n0 = server.usage()["cpu_s"], sum(u.bytes + u.poll_bytes for u in [user] + more)
        user.page.wait_for_timeout(10000)
        out["waiting_10s"] = dict(cpu_s=round(server.usage()["cpu_s"] - t0, 3),
                                  kb=round((sum(u.bytes + u.poll_bytes for u in [user] + more) - n0) / 1e3, 1))
        for u in [user] + more:
            u.ctx.close()
    finally:
        server.stop()
    return out


def _shot(part, path):
    try:
        part.screenshot(path=path, timeout=120000)
    except Exception as e:  # a page that is too busy to be photographed must not end the measurement
        print(f"no screenshot {path}: {str(e).splitlines()[0]}", flush=True)


def _open(user, server, url, sel):
    u0, b0, n0, t0 = server.usage(), user.bytes, user.n, time.time()
    user.page.goto(url, wait_until="commit")
    user.page.wait_for_selector("#app-toolbar", timeout=120000)
    shell = time.time() - t0
    drawn = None
    if sel:
        user.page.wait_for_function(_DRAWN_JS, arg=[sel, 1], timeout=900000, polling=20)
        drawn = round(time.time() - t0, 3)
    user.settle(1.0)
    u1 = server.usage()
    return dict(shell_s=round(shell, 3), drawn_s=drawn, all_s=round(user.last - t0, 3), kb=round((user.bytes - b0) / 1e3, 1),
                requests=user.n - n0, cpu_s=round(u1["cpu_s"] - u0["cpu_s"], 3), read_mb=round(u1["read_mb"] - u0["read_mb"], 1),
                private_mb=round(u1["private_mb"], 1), rss_mb=round(u1["rss_mb"], 1))


def _together(server, users, ids, rounds=5):
    """All users select a target at the same moment; time until each has its new plot."""
    times = []
    for r in range(rounds):
        for u in users:
            u.settle(0.3)
            u.page.evaluate(_MARK_JS, "#tab-content")
        t0 = time.time()
        for k, u in enumerate(users):
            u.select(ids[(r + k + 1) % len(ids)])
        for u in users:
            u.page.wait_for_function(_DRAWN_JS, arg=["#tab-content", 1], timeout=300000, polling=20)
            times.append(time.time() - t0)
    return dict(users=len(users), median_s=round(statistics.median(times), 3), worst_s=round(max(times), 3))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--code", required=True, help="the py/ folder of the PyAPS checkout to measure (more folders for PYTHONPATH after a colon)")
    p.add_argument("--config", required=True, help="JSON file with the datasets (see above)")
    p.add_argument("--out", required=True, help="JSON file to write")
    p.add_argument("--only", default=None, help="comma-separated dataset names of the config")
    p.add_argument("--port", type=int, default=0, help="default: any free one")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--users", type=int, default=3, help="browser sessions open at the same time at the end")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--chromium", default=None, help="Chromium executable, if not the one of playwright")
    p.add_argument("--shots", default=None, help="prefix for screenshots of every view")
    p.add_argument("--sky", action="store_true", help="let the page reach the real sky servers (for screenshots, not for numbers)")
    args = p.parse_args()
    args.code = os.pathsep.join(os.path.abspath(c) for c in args.code.split(os.pathsep))
    with open(args.config) as fh:
        config = json.load(fh)
    names = args.only.split(",") if args.only else list(config)
    results = {}
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))  # so that the server is stopped as well
    if not args.port:
        with socket.create_server(("127.0.0.1", 0)) as probe:
            args.port = probe.getsockname()[1]
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.chromium,
                                     args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        for name in names:
            print(f"== {name}", flush=True)
            results[name] = run_dataset(browser, args, name, config[name])
            with open(args.out, "w") as fh:
                json.dump(results, fh, indent=1)
        browser.close()


if __name__ == "__main__":
    main()
