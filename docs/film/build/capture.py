# Captures REAL ARTHA screens from the local app (signed in by the user in profile/).
# Motion: Chrome DevTools screencast frames (JPEG, timestamped). Stills: 2x screenshots.
import base64, json, os, sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT = Path(os.environ.get("CAPDIR", "captures")); OUT.mkdir(exist_ok=True)
BASE = "http://localhost:5173"
only = set(sys.argv[1:])
MAXW = int(os.environ.get("MAXW", "2560"))

class Rec:
    def __init__(self, page, name):
        self.page, self.name = page, name
        self.dir = OUT / name; self.dir.mkdir(exist_ok=True)
        for f in self.dir.glob("*.jpg"): f.unlink()
        self.events = []
        self.frames = []; self.cdp = page.context.new_cdp_session(page)
        self.cdp.on("Page.screencastFrame", self._on)
    def _on(self, ev):
        i = len(self.frames)
        p = self.dir / f"{i:05d}.jpg"
        p.write_bytes(base64.b64decode(ev["data"]))
        self.frames.append({"f": p.name, "t": ev["metadata"]["timestamp"], "wall": time.time()})
        try: self.cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]})
        except Exception: pass
    def start(self):
        self.cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 92, "maxWidth": MAXW, "maxHeight": MAXW * 9 // 16, "everyNthFrame": 1})
        self.t0 = time.time()
    def mark(self, name):
        self.events.append({"e": name, "wall": time.time()})
    def wait(self, s):
        end = time.time() + s
        while time.time() < end: self.page.wait_for_timeout(50)
    def stop(self):
        self.cdp.send("Page.stopScreencast")
        json.dump(self.frames, open(self.dir / "frames.json", "w"))
        json.dump(self.events, open(self.dir / "events.json", "w"))
        print(self.name, len(self.frames), "frames", flush=True)

def want(n): return not only or n in only

def settle(page, ms=2500):
    try: page.wait_for_load_state("networkidle", timeout=20000)
    except Exception: pass
    page.wait_for_timeout(ms)

def still(page, name, full=False):
    page.screenshot(path=str(OUT / f"{name}.png"), full_page=full, scale="device")
    print("still", name, flush=True)

with sync_playwright() as p:
    ctx = p.chromium.launch_persistent_context("profile", channel="chrome", headless=True,
        viewport={"width": 2560, "height": 1440}, device_scale_factor=1.5, color_scheme="dark")
    page = ctx.pages[0] if ctx.pages else ctx.new_page()
    page.add_init_script("document.addEventListener('DOMContentLoaded',()=>{const s=document.createElement('style');s.textContent='html{zoom:1.333333} *{cursor:none!important} ::-webkit-scrollbar{display:none}';document.head.appendChild(s)})")

    if want("home"):
        page.goto(BASE + "/home"); settle(page, 5000)
        if "/auth" in page.url: print("NOT SIGNED IN"); sys.exit(2)
        r = Rec(page, "home"); r.start(); r.wait(1.0)
        page.mouse.move(700, 500); page.mouse.move(760, 520, steps=40); r.wait(8.0); r.stop()
        still(page, "home")

    if want("search"):
        if "/home" not in page.url:
            page.goto(BASE + "/home"); settle(page, 5000)
        r = Rec(page, "search"); r.start(); r.wait(1.2)
        r.mark("slash"); page.keyboard.press("/"); r.wait(0.6)
        for ch in "zomato":
            r.mark("tap"); page.keyboard.type(ch); r.wait(0.22)
        r.wait(2.5); still(page, "search_dropdown")
        r.mark("enter"); page.keyboard.press("Enter"); r.wait(4.5)
        r.stop()

    if want("chart"):
        page.goto(BASE + "/dashboard/ETERNAL"); settle(page, 5000)
        r = Rec(page, "chart"); r.start(); r.wait(6.0); r.stop()
        still(page, "chart")

    if want("signals"):
        page.goto(BASE + "/signals"); settle(page, 6000)
        still(page, "signals_top")
        r = Rec(page, "signals"); r.start(); r.wait(1.0)
        for _ in range(30):
            page.mouse.wheel(0, 40); page.wait_for_timeout(60)
        r.wait(2.0)
        r.stop()
        still(page, "signals_scrolled")
        still(page, "signals_full", full=True)

    if want("fund"):
        page.goto(BASE + "/fundamentals/TCS")
        r = Rec(page, "fund"); r.start(); r.wait(70.0); r.stop()
        still(page, "fund_done")
        still(page, "fund_full", full=True)

    if want("paper"):
        page.goto(BASE + "/paper-trading"); settle(page, 5000)
        still(page, "paper_top"); still(page, "paper_full", full=True)
        r = Rec(page, "paper"); r.start(); r.wait(2.0)
        btn = page.get_by_text("Show experiments", exact=False)
        if btn.count():
            btn.first.scroll_into_view_if_needed(); r.wait(1.0); btn.first.click(); r.wait(2.5)
        for _ in range(30):
            page.mouse.wheel(0, 45); page.wait_for_timeout(70)
        r.wait(2.0); r.stop()
        still(page, "paper_experiments_full", full=True)
    ctx.close()
