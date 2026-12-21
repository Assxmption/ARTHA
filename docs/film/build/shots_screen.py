# Walkthrough shots built ONLY from real captures of the running app (captures/), plus thin
# annotation overlays whose numbers come from the same sources the app reads.
import json, bisect
import numpy as np
from functools import lru_cache
from PIL import Image, ImageEnhance, ImageFilter
from fx import *

C = "cap1440/"
DATA = json.load(open("film_data.json"))

@lru_cache(maxsize=48)
def load(path):
    return Image.open(C + path).convert("RGB")

@lru_cache(maxsize=8)
def frames(name):
    fr = json.load(open(f"{C}{name}/frames.json"))
    t0 = fr[0]["t"]
    return [f["t"] - t0 for f in fr], [f["f"] for f in fr], fr

def seq_frame(name, rt):
    ts, fs, _ = frames(name)
    i = max(0, min(len(fs) - 1, bisect.bisect_right(ts, rt) - 1))
    return load(f"{name}/{fs[i]}")

def event_times(name, kind):
    _, _, fr = frames(name)
    ev = json.load(open(f"{C}{name}/events.json"))
    w0 = fr[0]["wall"]
    return [e["wall"] - w0 for e in ev if e["e"] == kind]

def crop(img, cx, cy, z):
    """Crop a 16:9 window (normalised centre, zoom z) and return a 1920x1080 frame."""
    w, h = img.size
    cw, ch = w / z, h / z
    x0 = clamp(cx * w - cw / 2, 0, w - cw); y0 = clamp(cy * h - ch / 2, 0, h - ch)
    return img.resize((RW, RH), Image.LANCZOS, box=(x0, y0, x0 + cw, y0 + ch)), (x0 / w, y0 / h, cw / w, ch / h)

def to_px(box, nx, ny):
    x0, y0, cw, ch = box
    return (nx - x0) / cw * W, (ny - y0) / ch * H

def lerp(a, b, t): return a + (b - a) * t

def chip(img, s, alpha=1.0):
    """Small provenance label, bottom-right."""
    fnt = font("mono", 17); tw = fnt.getlength(s)
    x1, y1 = W - 40, H - 34
    shape(img, lambda d: d.rectangle([x1 - tw - 24, y1 - 22, x1, y1 + 14], fill=255), (8, 7, 5), 0.78 * alpha)
    text(img, (x1 - 12, y1 - 4), s, "mono", 17, MUTE, 0, "r", alpha, maxw=W - 120)

def outline(img, box, nx0, ny0, nx1, ny1, color, a, glow=8, width=3):
    x0, y0 = to_px(box, nx0, ny0); x1, y1 = to_px(box, nx1, ny1)
    shape(img, lambda d: d.rectangle([x0, y0, x1, y1], outline=255, width=width), color, a, glow=glow)

def grade_screen(img, warm=0.06):
    a = np.asarray(img, np.float32)
    a = a * np.array([1.0 + warm, 1.0, 1.0 - warm * 1.4], np.float32)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))

# ── S14 · Home / Market Overview ─────────────────────────────────────
def S14(u, d):
    src = seq_frame("home", 1.0 + u)
    z = lerp(1.0, 1.12, ease(u / d))
    img, box = crop(src, lerp(0.5, 0.42, ease(u / d)), lerp(0.5, 0.33, ease(u / d)), z)
    img = grade_screen(img)
    chip(img, "/home · real screen · NSE via Kite · 27 Nov 2026, after the close")
    return img

# ── S15 · search: zomato → ETERNAL (formerly ZOMATO) ─────────────────
def S15(u, d):
    slash = event_times("search", "slash")[0]
    rt = slash - 1.0 + u                       # start ~1 s before the "/" key
    src = seq_frame("search", min(rt, event_times("search", "enter")[0] - 0.05))
    zk = ease(ramp(u, 0.3, 4.6))
    cx, cy, z = lerp(0.5, 0.80, zk), lerp(0.5, 0.075, zk), lerp(1.0, 2.4, zk)
    img, box = crop(src, cx, cy, z)
    # once the dropdown is settled, dissolve to the 2x still of the same state (sharper macro)
    st = ease(ramp(u, 4.4, 4.9))
    if st > 0:
        still, _ = crop(load("search_dropdown.png"), cx, cy, z)
        img = Image.blend(img, still, st)
    if u > 5.4:
        outline(img, box, 0.762, 0.0545, 0.812, 0.0705, BRASS, ease(ramp(u, 5.4, 6.0)), glow=10, width=2)
    img = grade_screen(img)
    chip(img, "global search · security master tracks renames")
    return img

# ── S16 · ETERNAL chart ──────────────────────────────────────────────
def S16(u, d):
    src = seq_frame("chart", 1.0 + u)
    img, box = crop(src, lerp(0.40, 0.37, u / d), lerp(0.44, 0.42, u / d), lerp(1.25, 1.36, ease(u / d)))
    img = grade_screen(img)
    chip(img, "/dashboard/ETERNAL · daily candles · Kite")
    return img

# ── S17 · Quant Signals: the funnel 2,211 → 183 → 20 → 1 ─────────────
FUNNEL_Y = [0.4375, 0.475, 0.514, 0.551]          # rows on the 27-Nov capture (normalised)
FUNNEL_AT = [3.6, 5.9, 9.2, 12.2]

def S17(u, d):
    src = load("signals_top.png")
    k = ease(ramp(u, 0.0, 3.2))
    cx, cy, z = lerp(0.5, 0.282, k), lerp(0.5, 0.49, k), lerp(1.0, 2.6, k)
    cy += 0.01 * ease(ramp(u, 3.2, d))
    img, box = crop(src, cx, cy, z)
    img = grade_screen(img)
    for i, (y, at) in enumerate(zip(FUNNEL_Y, FUNNEL_AT)):
        a = ease(ramp(u, at, at + 0.35))
        if a:
            col = TEAL if i == 3 else BRASS
            prev = 1 - 0.6 * ease(ramp(u, FUNNEL_AT[i + 1], FUNNEL_AT[i + 1] + 0.4)) if i < 3 else 1
            outline(img, box, 0.149, y - 0.0185, 0.411, y + 0.0185, col, a * prev, glow=10, width=2)
    chip(img, "/signals · pairs funnel · data as of 27 Nov 2026")
    return img

def funnel_cues():
    return [136.0 + t for t in FUNNEL_AT]

# ── S18 · the one that passed: KOTAKBANK / PNB ───────────────────────
def S18(u, d):
    src = load("signals_top.png")
    k = ease(ramp(u, 0.0, 1.6))
    cx, cy, z = lerp(0.282, 0.715, k), lerp(0.50, 0.30, k), lerp(2.6, 1.85, k)
    img, box = crop(src, cx, cy, z)
    img = grade_screen(img)
    a = ease(ramp(u, 0.9, 1.4))
    outline(img, box, 0.433, 0.247, 0.987, 0.28, TEAL, a, glow=12, width=2)
    p = DATA["pair"]
    b = ease(ramp(u, 4.0, 4.8))
    if b:
        x, y = 90, H - 210
        shape(img, lambda dd: dd.rectangle([60, y - 50, 1240, y + 70], fill=255), (8, 7, 5), 0.95 * b)
        shape(img, lambda dd: dd.line([60, y - 50, 60, y + 70], fill=255, width=3), TEAL, b, glow=6)
        text(img, (x + 6, y - 8), f"OOS Sharpe {p['sharpe_ratio']:.2f}  ·  max drawdown {p['max_drawdown'] * 100:.1f}%  ·  504 unseen sessions",
             "mono", 26, TEAL, 0, "l", b, glow=6)
        text(img, (x + 6, y + 38), "source: data_cache/live/dashboard.json · as of 27 Nov 2026", "mono", 17, MUTE, 0, "l", b)
    chip(img, "/signals · 1 validated of 20 backtested")
    return img

# ── S19 · Fundamentals: the AI reading streams in ────────────────────
def S19(u, d):
    # live stream burst in the recording (~58.4–60.4 s), then the settled page at 2x
    rt = 58.4 + min(u, 2.2) * 0.9
    src = seq_frame("fund", rt)
    cx, cy, z = 0.555, lerp(0.50, 0.56, ease(u / d)), 1.72
    img, box = crop(src, cx, cy, z)
    st = ease(ramp(u, 2.0, 2.6))
    if st > 0:
        still, _ = crop(load("fund_done.png"), cx, cy, z)
        img = Image.blend(img, still, st)
    img = grade_screen(img)
    chip(img, "/fundamentals/TCS · narrative from stored facts · real run 27 Nov 2026")
    return img

# ── S22 · archived epoch-1 report: market price vs simulated fill ────
@lru_cache(maxsize=1)
def pdf_page():
    im = load("pdf1_p10.png")
    a = np.asarray(im, np.float32)
    a = a * np.array([0.80, 0.74, 0.62], np.float32)        # warm, lamp-lit paper (grade only)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))

@lru_cache(maxsize=1)
def pdf_blur():
    return pdf_page().filter(ImageFilter.GaussianBlur(7))

def S22(u, d):
    pg, bl = pdf_page(), pdf_blur()
    k = ease(u / d)
    cx, cy, z = lerp(0.30, 0.40, k), lerp(0.22, 0.42, k), 1.85
    sharp, box = crop(pg, cx, cy, z); soft, _ = crop(bl, cx, cy, z)
    # shallow focus band on the Market / Fill columns
    xs = np.arange(RW, dtype=np.float32) / K
    fx0, _ = to_px(box, 0.315, 0); fx1, _ = to_px(box, 0.425, 0)
    m = np.clip(1 - np.maximum(fx0 - xs, xs - fx1).clip(0) / 260, 0, 1)
    mask = Image.fromarray((np.repeat(m[None], RH, 0) * 255).astype(np.uint8))
    img = Image.composite(sharp, soft, mask)
    img = fade(img, ease(ramp(u, 0, 0.5)))
    chip(img, "archived epoch-1 report · market vs simulated fill · kite-ltp · UNVALIDATED shadow book")
    return img

# ── S23 · Paper Trading today: validated books flat ──────────────────
def S23(u, d):
    src = load("paper_top.png")
    k = ease(ramp(u, 0.0, d - 1.0))
    cx, cy, z = lerp(0.55, 0.86, k), lerp(0.20, 0.33, k), lerp(1.6, 2.6, k)
    img, box = crop(src, cx, cy, z)
    img = grade_screen(img)
    a = ease(ramp(u, 4.6, 5.2))
    outline(img, box, 0.852, 0.297, 0.987, 0.358, BRASS, a, glow=10, width=2)
    chip(img, "/paper-trading · epoch 2 · simulated orders only")
    return img

def cues():
    out = []
    slash = event_times("search", "slash")[0]
    for t in event_times("search", "tap"):
        out.append(("tap", 124.5 + (t - (slash - 1.0)), 0.55))
    out.append(("tap", 124.5 + 1.0, 0.4))
    for t in funnel_cues(): out.append(("tick", t, 0.9))
    out.append(("chime", 149.5 + 0.9, 0.5))
    out.append(("tick", 191.5 + 4.6, 0.8))
    return out
