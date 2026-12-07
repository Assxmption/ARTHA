# Motion-graphics shots. Every number drawn here comes from a file in the repo or a real run:
#   dashboard.json (27-Nov-2026), intraday_oos_20261127_114459.json, the epoch-1 manifest,
#   app/quant/backtest.py gate constants, app/llm/router.py tiers, the TCS analysis run log,
#   and the rate-limit excerpt quoted in docs/ARTHA_ARCHITECTURE.md §1.1.
import json, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from functools import lru_cache
from fx import *
import gate3d

DATA = json.load(open("film_data.json"))
CY = H // 2
TOP, BOT = LB, H - LB

def caption(img, s, alpha=1.0, y=None, x=None, anchor="r"):
    text(img, (x if x is not None else W - 70, y if y is not None else BOT - 34), s, "mono", 17, MUTE, 0.02, anchor, alpha * 0.9)

# ── S01 · the confident number ───────────────────────────────────────
def number_layer(val, alpha=1.0, slices=0.0, seed=0):
    img = bg(0.6)
    s = f"+{val:.1f}%"
    text(img, (W / 2, CY), s, "mono", 210, BRASS, 0.02, "c", alpha, glow=18)
    if slices > 0:
        a = np.asarray(img).copy()
        r = np.random.default_rng(seed)
        for _ in range(int(6 + slices * 22)):
            y = int(r.uniform(CY - 120, CY + 120) * K); hgt = int(r.uniform(3, 18) * K)
            dx = int(r.normal(0, 60 * slices) * K)
            a[y:y + hgt] = np.roll(a[y:y + hgt], dx, axis=1)
        img = Image.fromarray(a)
    return img

def S01(u, d):
    if u < 0.8: return canvas((0, 0, 0))
    v = 38.4 * ease_out(ramp(u, 1.0, 5.2))
    if u < 5.2 and int(u * 24) % 3 == 0: v += np.random.default_rng(int(u * 24)).uniform(0, 0.09)
    img = number_layer(min(v, 38.4), alpha=ease(ramp(u, 0.8, 1.8)))
    return zoom(img, 1.0 + 0.06 * u / d)

# ── S02 · it fractures into random walks ─────────────────────────────
@lru_cache(maxsize=1)
def walks_small():
    r = np.random.default_rng(11)
    n, steps = 90, 240
    inc = r.standard_normal((n, steps)) * 6.5
    return np.cumsum(inc, 1)

def S02(u, d):
    sl = ease(ramp(u, 0.6, 3.2))
    img = number_layer(38.4, alpha=1 - ease(ramp(u, 1.2, 3.6)), slices=sl, seed=int(u * 24))
    paths = walks_small()
    head = ease_out(ramp(u, 0.8, 6.0))
    x0, x1 = 560, 1840
    k = int(head * paths.shape[1])
    if k > 2:
        xs = np.linspace(x0, x1, paths.shape[1])[:k]
        def fn(dr):
            for p in paths:
                pts = list(zip(xs, CY + p[:k]))
                dr.line(pts, fill=255, width=1)
        shape(img, fn, BRASS, 0.32 * ease(ramp(u, 0.8, 1.6)), glow=0)
        def heads(dr):
            for p in paths:
                x, y = xs[-1], CY + p[k - 1]
                dr.ellipse([x - 2, y - 2, x + 2, y + 2], fill=255)
        shape(img, heads, BRASS, 0.8, glow=3)
    return zoom(img, 1.06 + 0.03 * u / d)

# ── S03 · 2,211 lines; a few look brilliant by accident ──────────────
@lru_cache(maxsize=1)
def walks_big():
    r = np.random.default_rng(2211)
    n, steps = 2211, 320
    inc = r.standard_normal((n, steps)) * 4.2
    p = np.cumsum(inc, 1)
    lucky = np.argsort(p[:, -1])[:9]           # the ones that happen to end highest on screen — pure chance
    acc = np.zeros((RH, RW), np.float32)
    xs = np.linspace(80, W - 80, steps)
    xi = (xs * K).astype(int)
    for i in range(n):
        y = ((CY + p[i]) * K).astype(int)
        for j in range(steps - 1):
            ya, yb = sorted((y[j], y[j + 1]))
            xa, xb = xi[j], xi[j + 1]
            ya = max(ya, 0); yb = min(yb + 1, RH)
            acc[ya:yb, xa:xb] += 1
    acc = np.log1p(acc) / np.log1p(acc.max())
    return p, lucky, xs, acc

def S03(u, d):
    p, lucky, xs, acc = walks_big()
    img = bg(0.8)
    reveal = ease(ramp(u, 0.0, 3.0))
    xcut = int(80 + reveal * (W - 160))
    a = np.asarray(img, np.float32)
    m = acc.copy(); m[:, xcut:] = 0
    col = np.array((120, 140, 128), np.float32)
    a = a + col * (m ** 0.9)[..., None] * 0.75
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    lk = ease(ramp(u, 3.0, 4.6))
    if lk > 0:
        def fn(dr):
            for i in lucky:
                dr.line(list(zip(xs, CY + p[i])), fill=255, width=2)
        shape(img, fn, BRASS, lk, glow=6)
    text(img, (110, TOP + 70), "2,211", "mono", 54, BRASS, 0.04, "l", ease(ramp(u, 0.6, 1.6)), glow=6)
    caption(img, "simulated random walks · no signal in any of them", ease(ramp(u, 3.6, 4.6)))
    return zoom(img, 1.12 - 0.12 * ease(u / d))

# ── S04 · title ──────────────────────────────────────────────────────
def wordmark(img, alpha, y=CY, size=150, glow=14):
    text(img, (W / 2, y), "ARTHA", "ul", size, BRASS, 0.7, "c", alpha, glow=glow)

def S04(u, d):
    img = canvas((0, 0, 0))
    a = ease(ramp(u, 0.15, 1.6)) * (1 - ease(ramp(u, d - 1.0, d)))
    wordmark(img, a)
    return zoom(img, 1.0 + 0.025 * u / d)

# ── S05 · the rate-limit log (quoted from the spec) ──────────────────
LOG = [
    'litellm.RateLimitError: RateLimitError: GroqException - {"error":{"message":"Rate limit reached for',
    'model `llama-3.3-70b-versatile` in organization ... on tokens per minute (TPM):',
    'Limit 12000, Used 10545, Requested 1838 ..."}}',
]

@lru_cache(maxsize=1)
def log_sheet():
    lh, block = 40, 40 * 5
    sheet = Image.new("RGB", (int((W + 400) * K), int((block * 20 + 600) * K)), BG)
    for j in range(20):
        y = 300 + j * block
        text(sheet, (120, y), f"run {j + 1:02d}/20", "mono", 22, MUTE, 0.04)
        text(sheet, (330, y), "FAILED", "mono", 22, CORAL, 0.1)
        for k, line in enumerate(LOG):
            if k == 0:
                w = text(sheet, (120, y + lh * (k + 1)), "litellm.RateLimitError", "mono", 25, CORAL)
                text(sheet, (120 + w, y + lh * (k + 1)), line[len("litellm.RateLimitError"):], "mono", 25, INK)
            else:
                text(sheet, (120, y + lh * (k + 1)), line, "mono", 25, INK, 0, "l", 0.85)
    blur = sheet.filter(ImageFilter.GaussianBlur(7 * K))
    return sheet, blur

@lru_cache(maxsize=1)
def focus_mask():
    y = np.arange(RH, dtype=np.float32) / K
    m = np.clip(1 - np.abs(y - CY) / 170, 0, 1) ** 0.8
    return Image.fromarray((np.repeat(m[:, None], RW, 1) * 255).astype(np.uint8))

GLITCH = [27.0, 29.4, 31.9, 34.1]

def S05(u, d):
    sheet, blur = log_sheet()
    off = 120 + u * 230
    x0, y0 = int((40 + u * 6) * K), int(off * K)
    box = (x0, y0, x0 + RW, y0 + RH)
    sharp = sheet.crop(box); soft = blur.crop(box)
    img = Image.composite(sharp, soft, focus_mask())
    t = 26.0 + u
    for g in GLITCH:
        if 0 <= t - g < 0.16:
            a = np.asarray(img).copy(); r = np.random.default_rng(int(t * 100))
            for _ in range(14):
                y = int(r.uniform(0, H - 30) * K); h = int(r.uniform(4, 30) * K)
                a[y:y + h] = np.roll(a[y:y + h], int(r.normal(0, 90) * K), 1)
            img = Image.fromarray(a)
    ov = ease(ramp(u, 5.6, 6.6))
    if ov:
        dim = Image.new("RGB", (RW, RH), (0, 0, 0))
        img = Image.blend(img, dim, 0.55 * ov)
        text(img, (W / 2, CY), "20 of 20 runs failed", "ul", 78, INK, 0.12, "c", ov, glow=8)
    caption(img, "excerpt as quoted in docs/ARTHA_ARCHITECTURE.md §1.1 · original logs not in repo", 0.9)
    return zoom(img, 1.08 + 0.04 * u / d, 0.45, 0.5)

# ── S06 · one big model, a growing transcript, the budget runs out ──
AGENTS4 = ["PLANNER", "RESEARCHER", "VERIFIER", "WRITER"]
NX = [380, 793, 1206, 1619]
NY = 430

def S06(u, d):
    img = bg(0.9)
    text(img, (W / 2, TOP + 62), "llama-3.3-70b-versatile · every agent", "mono", 22, MUTE, 0.05, "c", ease(ramp(u, 0.2, 1.0)))
    for i, (x, name) in enumerate(zip(NX, AGENTS4)):
        a = ease(ramp(u, 0.1 + i * 0.15, 0.7 + i * 0.15))
        shape(img, lambda dr, x=x: dr.ellipse([x - 44, NY - 44, x + 44, NY + 44], outline=255, width=2), BRASS, a, glow=4)
        text(img, (x, NY + 82), name, "reg", 22, INK, 0.3, "c", a)
        if i < 3:
            shape(img, lambda dr, x=x: dr.line([x + 56, NY, NX[i + 1] - 56, NY], fill=255, width=1), FAINT, a)
    # transcript packet hops right and grows
    hops = [(0.9, 2.1), (2.5, 3.7), (4.1, 5.3)]
    lines = 3
    px = NX[0]
    for k, (a0, a1) in enumerate(hops):
        if u >= a0:
            f = ease(ramp(u, a0, a1)); px = NX[k] + (NX[k + 1] - NX[k]) * f
            lines = 3 + 4 * k + int(4 * f)
    if u >= 0.6:
        hgt = 10 + lines * 9
        def pk(dr):
            dr.rectangle([px - 34, NY - 74 - hgt, px + 34, NY - 64], outline=255, width=1)
            for j in range(lines):
                y = NY - 70 - hgt + 8 + j * 9
                dr.line([px - 26, y, px + 26 - (j * 7) % 22, y], fill=255, width=1)
        shape(img, pk, INK, 0.85)
    # token bar
    bx0, bx1, by = 360, 1560, 760
    scale = (bx1 - bx0) / 14000
    lim = bx0 + 12000 * scale
    used = 10545 * ease(ramp(u, 0.9, 5.3))
    req = 1838 * ease(ramp(u, 5.6, 6.4))
    shape(img, lambda dr: dr.rectangle([bx0, by - 10, bx1, by + 10], outline=255, width=1), FAINT, 1)
    if used * scale > 2: shape(img, lambda dr: dr.rectangle([bx0 + 1, by - 9, bx0 + used * scale, by + 9], fill=255), BRASS, 0.85)
    if req > 0:
        over = u > 6.2
        shape(img, lambda dr: dr.rectangle([bx0 + used * scale, by - 9, bx0 + (used + req) * scale, by + 9], fill=255), CORAL, 0.95, glow=8 if over else 0)
    shape(img, lambda dr: dr.line([lim, by - 26, lim, by + 26], fill=255, width=2), CORAL, 0.9)
    text(img, (lim, by - 44), "TPM LIMIT 12,000", "mono", 18, CORAL, 0.06, "c", 0.9)
    text(img, (bx0, by + 46), "TOKENS PER MINUTE", "reg", 18, MUTE, 0.3, "l", 1)
    vals = ease(ramp(u, 6.3, 7.0))
    text(img, (bx1, by + 46), "used 10,545 + requested 1,838", "mono", 18, INK, 0.02, "r", vals)
    caption(img, "numbers from the quoted log · docs/ARTHA_ARCHITECTURE.md §1.1", 0.8)
    return zoom(img, 1.0 + 0.04 * u / d)

# ── S07 · an unsourced AI claim (illustrative) ───────────────────────
def S07(u, d):
    if u >= d - 1.05: return canvas((0, 0, 0))     # smash to black
    img = bg(0.7)
    bw, bh = 980, 200
    x0, y0 = W / 2 - bw / 2, CY - bh / 2 - 30
    a = ease(ramp(u, 0.1, 0.8))
    shape(img, lambda dr: dr.rounded_rectangle([x0, y0, x0 + bw, y0 + bh], 26, outline=255, width=2), MUTE, a)
    text(img, (x0 + 40, y0 + 44), "AI ASSISTANT", "reg", 18, MUTE, 0.35, "l", a)
    msg = "Stock X will rise 12% next quarter."
    n = int(len(msg) * ease(ramp(u, 0.6, 2.2)))
    layer = Image.new("RGB", (RW, RH), (0, 0, 0))
    text(layer, (x0 + 40, y0 + 118), msg[:n], "light", 46, INK)
    bl = ease(ramp(u, 3.0, 5.4)) * 9
    if bl > 0.2: layer = layer.filter(ImageFilter.GaussianBlur(bl * K))
    img = Image.fromarray(np.clip(np.asarray(img, np.int16) + np.asarray(layer, np.int16), 0, 255).astype(np.uint8))
    text(img, (W / 2, y0 + bh + 110), "Source?", "ul", 72, BRASS, 0.12, "c", ease(ramp(u, 3.6, 4.4)), glow=10)
    caption(img, "illustrative · not a real product or output", 0.9)
    return zoom(img, 1.0 + 0.1 * ease(u / d))

# ── S08 · the rule: code computes → facts stored → AI explains ──────
def node(img, x, y, title, sub, a, color=BRASS, w=380):
    shape(img, lambda dr: dr.rectangle([x - w / 2, y - 70, x + w / 2, y + 70], outline=255, width=2), color, a, glow=4)
    text(img, (x, y - 14), title, "reg", 30, INK, 0.22, "c", a, maxw=w - 56)
    text(img, (x, y + 32), sub, "mono", 16, MUTE, 0.02, "c", a, maxw=w - 40)

def S08(u, d):
    img = bg(1.0)
    xs = [400, 960, 1520]
    items = [("CODE COMPUTES", "pandas · numpy · statsmodels · hmmlearn", 3.0),
             ("FACTS STORED", "typed facts · each with a source", 5.2),
             ("AI EXPLAINS", "narrates facts · never computes", 7.6)]
    for i, (t, s, at) in enumerate(items):
        a = ease(ramp(u, at, at + 0.8))
        node(img, xs[i], CY - 20, t, s, a, TEAL if i == 2 else BRASS, 380)
        if i:
            shape(img, lambda dr, i=i: dr.line([xs[i - 1] + 195, CY - 20, xs[i] - 195, CY - 20], fill=255, width=1), MUTE, a)
    g = ease(ramp(u, 10.4, 11.4))
    if g: gate(img, (xs[1] + xs[2]) / 2, CY - 14, 132, closed=ease_in(g), alpha=min(1, g * 2), light=0.35 * g)
    text(img, (W / 2, CY + 200), "one rule", "ul", 30, MUTE, 0.5, "c", ease(ramp(u, 0.8, 2.0)) * (1 - ease(ramp(u, 2.6, 3.2))))
    return zoom(img, 1.04 - 0.04 * ease(u / d))

# ── S09 · the out-of-sample split ────────────────────────────────────
def S09(u, d):
    img = bg(0.9)
    x0, x1, y = 200, 1720, CY - 20
    tr = DATA["windows"]
    split = x0 + (x1 - x0) * 3.0 / 5.04
    a = ease(ramp(u, 0.0, 1.0))
    shape(img, lambda dr: dr.rectangle([x0, y - 16, split - 3, y + 16], fill=255), BRASS_DIM, 0.6 * a)
    b = ease(ramp(u, 0.6, 1.6))
    shape(img, lambda dr: dr.rectangle([split + 3, y - 16, x1, y + 16], outline=255, width=2), TEAL, b, glow=4)
    text(img, (x0, y - 60), "TRAIN", "reg", 22, BRASS, 0.4, "l", a)
    text(img, (x0, y + 56), f"{tr['train_start']}  →  {tr['train_end']}", "mono", 18, MUTE, 0.02, "l", a)
    text(img, (x1, y - 60), "TEST · OUT OF SAMPLE", "reg", 22, TEAL, 0.3, "r", b)
    text(img, (x1, y + 56), f"{tr['test_start']}  →  {tr['test_end']}", "mono", 18, MUTE, 0.02, "r", b)
    gy = -200 + (y - (-200)) * ease_out(ramp(u, 2.0, 2.7))
    if u > 1.8: gate(img, split, gy, 170, closed=1.0, alpha=1.0, light=0.5)
    text(img, (W / 2 + 20, CY + 210), "504 sessions it never saw", "ul", 56, INK, 0.12, "c", ease(ramp(u, 3.6, 4.6)), glow=6)
    return zoom(img, 1.0 + 0.05 * ease(u / d), 0.55, 0.5)

# ── S10 · the gate criteria (app/quant/backtest.py) ──────────────────
ROWS10 = [("OUT-OF-SAMPLE SHARPE", "≥ 1.0", "after a 6% risk-free rate", 0.9),
          ("MAX DRAWDOWN", "≤ 25%", "", 4.2),
          ("SESSIONS", "≥ 504", "", 6.0)]

def typed(s, u, start, rate=0.045):
    return s[:max(0, min(len(s), int((u - start) / rate)))]

def S10(u, d):
    img = bg(0.9)
    gate(img, 300, CY - 6, 330, closed=1.0, alpha=0.55, light=0.25)
    for i, (k, v, note, st) in enumerate(ROWS10):
        y = CY - 130 + i * 120
        text(img, (520, y), typed(k, u, st), "mono", 34, INK, 0.06)
        text(img, (1180, y), typed(v, u, st + len(k) * 0.045), "mono", 44, BRASS, 0.02, "l", 1, glow=6)
        if note: text(img, (1180, y + 44), typed(note, u, st + 1.6, 0.03), "mono", 18, MUTE)
    caption(img, "constants: app/quant/backtest.py", ease(ramp(u, 7.0, 8.0)))
    return zoom(img, 1.0 + 0.03 * u / d)

def typing_cues():
    """Times (s) of each typed character in S10 — the SFX pass uses these."""
    cues = []
    for k, v, note, st in ROWS10:
        for j in range(len(k)): cues.append(74.5 + st + j * 0.045)
        for j in range(len(v)): cues.append(74.5 + st + len(k) * 0.045 + j * 0.045)
    return cues

# ── S11 · the fact store: an agent takes only what it needs ──────────
def S11(u, d):
    img = bg(0.9)
    facts = DATA["facts_grid"]
    pick = set(DATA["facts_pick"])
    cols, rows = 4, 4
    cw, ch, gx, gy = 380, 128, 26, 22
    X0 = W / 2 - (cols * cw + (cols - 1) * gx) / 2
    Y0 = CY - (rows * ch + (rows - 1) * gy) / 2 + 20
    sel = ease(ramp(u, 2.4, 3.4))
    text(img, (X0, TOP + 48), f"FACT STORE · TCS · {DATA['facts_total']} facts this run", "reg", 20, MUTE, 0.3, "l", ease(ramp(u, 0.2, 1.0)))
    for idx, f in enumerate(facts[: cols * rows]):
        c, r = idx % cols, idx // cols
        x, y = X0 + c * (cw + gx), Y0 + r * (ch + gy)
        a = ease(ramp(u, 0.1 + idx * 0.04, 0.7 + idx * 0.04))
        chosen = f["id"] in pick
        aa = a * (1 - 0.75 * sel) if not chosen else a
        col = BRASS if chosen and sel > 0 else FAINT
        shape(img, lambda dr: dr.rectangle([x, y, x + cw, y + ch], outline=255, width=2 if chosen and sel > 0.5 else 1), col, aa, glow=6 if chosen and sel > 0.5 else 0)
        text(img, (x + 18, y + 28), f["metric"], "reg", 20, INK, 0.05, "l", aa, maxw=cw - 36)
        text(img, (x + 18, y + 64), f["value"], "mono", 24, BRASS if chosen else INK, 0, "l", aa, maxw=cw - 36)
        text(img, (x + 18, y + 100), f"id {f['id'][:8]} · {f['src']}", "mono", 13, MUTE, 0, "l", aa, maxw=cw - 36)
    text(img, (W / 2, BOT - 60), "3 facts in · nothing else", "ul", 30, INK, 0.3, "c", ease(ramp(u, 3.6, 4.6)))
    return zoom(img, 1.05 - 0.05 * ease(u / d))

# ── S12 · models matched to the job (app/llm/router.py) ──────────────
TIERS = [("CHEAP", ["gemini-3.6-flash", "gpt-oss-20b · Groq"], "row-by-row narration", 2.2),
         ("MID", ["gpt-oss-120b · Groq", "gemini-3.6-flash"], "risk narration", 4.6),
         ("DEEP", ["gpt-oss-120b · Groq", "gemini-3.6-flash"], "final report · once per job", 7.4)]

def pill(img, x, y, s, a, hi=False):
    fnt = font("mono", 22); w = fnt.getlength(s) + 44
    shape(img, lambda dr: dr.rounded_rectangle([x, y - 26, x + w, y + 26], 26, outline=255, width=2 if hi else 1), BRASS if hi else MUTE, a, glow=6 if hi else 0)
    text(img, (x + 22, y), s, "mono", 22, BRASS if hi else INK, 0, "l", a)
    return w

def S12(u, d):
    img = bg(0.9)
    text(img, (W / 2, TOP + 56), "primary  →  failover", "mono", 18, MUTE, 0.05, "c", ease(ramp(u, 0.3, 1.2)))
    for i, (tier, chain, role, at) in enumerate(TIERS):
        y = CY - 190 + i * 190
        a = ease(ramp(u, at, at + 0.9))
        hi = (i == 0 and 4.0 < u < 8.0) or (i == 2 and u > 9.6)
        text(img, (170, y), tier, "reg", 30, BRASS if hi else INK, 0.4, "l", a, glow=6 if hi else 0)
        x = 420
        for j, m in enumerate(chain):
            w = pill(img, x, y, m, a * (1 if j == 0 else 0.7), hi and j == 0)
            x += w
            if j < len(chain) - 1:
                text(img, (x + 34, y), "→", "mono", 26, MUTE, 0, "c", a); x += 68
        text(img, (W - 150, y), role, "reg", 22, MUTE, 0.06, "r", a)
    once = ease(ramp(u, 15.9, 16.6))
    text(img, (W - 150, CY + 190 + 48), "× 1", "mono", 30, BRASS, 0, "r", once, glow=8)
    caption(img, "configured defaults · app/llm/router.py", 0.85)
    return zoom(img, 1.0 + 0.03 * u / d)

# ── S13 · a 429, and the request moves ───────────────────────────────
def S13(u, d):
    img = bg(0.9)
    P = {"req": (330, CY), "groq": (960, CY - 140), "gem": (960, CY + 140), "out": (1590, CY)}
    lab = {"req": "REQUEST", "groq": "GROQ", "gem": "GEMINI", "out": "RESPONSE"}
    hit = u > 1.6
    for k, (x, y) in P.items():
        col = CORAL if (k == "groq" and hit) else (TEAL if (k in ("gem", "out") and u > 2.7) else MUTE)
        shape(img, lambda dr, x=x, y=y: dr.ellipse([x - 38, y - 38, x + 38, y + 38], outline=255, width=2), col, 1, glow=6 if col != MUTE else 0)
        text(img, (x, y + 70), lab[k], "reg", 20, INK, 0.3, "c", 1)
    for a_, b_ in [("req", "groq"), ("req", "gem"), ("groq", "out"), ("gem", "out")]:
        (x0, y0), (x1, y1) = P[a_], P[b_]
        shape(img, lambda dr, x0=x0, y0=y0, x1=x1, y1=y1: dr.line([x0, y0, x1, y1], fill=255, width=1), FAINT, 1)
    def dot(p0, p1, f):
        x = p0[0] + (p1[0] - p0[0]) * f; y = p0[1] + (p1[1] - p0[1]) * f
        shape(img, lambda dr: dr.ellipse([x - 9, y - 9, x + 9, y + 9], fill=255), BRASS, 1, glow=10)
    if 0.4 <= u < 1.6: dot(P["req"], P["groq"], ease(ramp(u, 0.4, 1.6)))
    elif 1.6 <= u < 1.9: dot(P["groq"], P["groq"], 0)
    elif 1.9 <= u < 2.7: dot(P["groq"], P["gem"], ease(ramp(u, 1.9, 2.7)))
    elif 2.7 <= u < 3.8: dot(P["gem"], P["out"], ease(ramp(u, 2.7, 3.8)))
    if hit: text(img, (P["groq"][0] + 70, P["groq"][1] - 40), "429", "mono", 34, CORAL, 0.05, "l", ease(ramp(u, 1.6, 1.8)), glow=8)
    text(img, (W / 2, TOP + 60), "429  →  failover", "mono", 26, INK, 0.05, "c", ease(ramp(u, 2.0, 2.8)))
    caption(img, "LiteLLM chain · jittered backoff · no key rotation", 0.85)
    return img

# ── S20 · a sentence and the fact it cites (real report + fact row) ──
def S20(u, d):
    img = bg(0.8)
    r = DATA["cite"]
    a = ease(ramp(u, 0.1, 0.8))
    text(img, (140, 300), "REPORT · data/Reports/" + r["report_file"], "reg", 18, MUTE, 0.25, "l", a)
    text(img, (140, 370), r["sentence_a"], "light", 40, INK, 0, "l", a)
    w = text(img, (140, 432), r["sentence_b"], "light", 40, INK, 0, "l", a)
    tag = f"[Fact ID: {r['fact_id'][:8]}…]"
    tw = text(img, (140 + w + 14, 432), tag, "mono", 30, BRASS, 0, "l", a, glow=6 if u > 1.2 else 0)
    # fact row card
    b = ease(ramp(u, 1.3, 2.1))
    x0, y0 = 980, 560
    shape(img, lambda dr: dr.rectangle([x0, y0, x0 + 800, y0 + 300], outline=255, width=2), TEAL, b, glow=4)
    text(img, (x0 + 30, y0 + 36), "FACT STORE ROW · factstore.db", "reg", 18, MUTE, 0.25, "l", b)
    rows = [("fact_id", r["fact_id"][:20] + "…"), ("metric", r["metric"]), ("fiscal_year", str(r["fy"])),
            ("value", r["value"]), ("source", r["source"])]
    for i, (k, v) in enumerate(rows):
        text(img, (x0 + 30, y0 + 86 + i * 44), k, "mono", 22, MUTE, 0, "l", b)
        text(img, (x0 + 230, y0 + 86 + i * 44), v, "mono", 22, TEAL if k == "value" else INK, 0, "l", b)
    lk = ease(ramp(u, 1.8, 2.8))
    if lk:
        sx, sy = 140 + w + 14 + tw / 2, 456
        ex, ey = x0, y0 + 86
        mx = sx + (ex - sx) * lk; my = sy + (ey - sy) * lk
        shape(img, lambda dr: dr.line([sx, sy, sx, sy + (ey - sy) * min(lk * 2, 1)], fill=255, width=2), BRASS, 1, glow=4)
        if lk > 0.5:
            f = (lk - 0.5) * 2
            shape(img, lambda dr: dr.line([sx, ey, sx + (ex - sx) * f, ey], fill=255, width=2), BRASS, 1, glow=4)
    ea = ease(ramp(u, 2.6, 3.4))
    w1 = text(img, (140, 820), "Every number", "ul", 46, INK, 0.08, "l", ea)
    text(img, (140 + w1 + 24, 820), "→", "mono", 40, BRASS, 0, "l", ea)
    text(img, (140 + w1 + 84, 820), "a fact", "ul", 46, INK, 0.08, "l", ea)
    return zoom(img, 1.0 + 0.03 * u / d)

# ── S21 · the real analysis run, as a terminal ───────────────────────
def S21(u, d):
    img = canvas((7, 6, 4))
    x0, y0, x1, y1 = 120, 90, 1800, 990
    shape(img, lambda dr: dr.rounded_rectangle([x0, y0, x1, y1], 18, fill=255), (18, 15, 10), 1)
    shape(img, lambda dr: dr.rounded_rectangle([x0, y0, x1, y1], 18, outline=255, width=1), FAINT, 1)
    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        shape(img, lambda dr, i=i: dr.ellipse([x0 + 26 + i * 30, y0 + 22, x0 + 42 + i * 30, y0 + 38], fill=255), c, 0.55)
    text(img, ((x0 + x1) / 2, y0 + 31), DATA["term_title"], "mono", 17, MUTE, 0, "c")
    lines = DATA["term_lines"]
    n = len(lines)
    for i, ln in enumerate(lines):
        at = 0.4 + ln["at"] * (d - 2.6)
        if u < at: break
        y = y0 + 100 + i * 52
        s = ln["text"]
        k = min(len(s), int((u - at) / 0.008) + 1)
        col = CORAL if ln.get("kind") == "err" else (TEAL if ln.get("kind") == "ok" else INK)
        hi = ln.get("kind") == "gate" and u > at + 0.4
        text(img, (x0 + 50, y), s[:k], "mono", 22, TEAL if hi else col, 0, "l", 1, glow=8 if hi else 0)
        if ln.get("note") and u > at + 0.6:
            text(img, (x0 + 50 + 160, y + 27), "↳ " + ln["note"], "mono", 14, CORAL, 0, "l", ease(ramp(u, at + 0.6, at + 1.2)) * 0.9)
    if int(u * 2) % 2 == 0:
        last = sum(1 for ln in lines if u >= 0.4 + ln["at"] * (d - 2.6))
        y = y0 + 100 + last * 52
        shape(img, lambda dr: dr.rectangle([x0 + 50, y - 14, x0 + 64, y + 14], fill=255), INK, 0.7)
    caption(img, "real run · TCS · 27 Nov 2026 · log lines trimmed for width; emoji and duplicate error box removed", 1, y=H - 46)
    return zoom(img, 1.0 + 0.035 * u / d, 0.5, 0.45)

def term_cues(d=11.5):
    return [172.5 + 0.4 + ln["at"] * (d - 2.6) for ln in DATA["term_lines"]]

# ── S24 · edge vs cost, per ₹ traded (intraday report JSON) ──────────
def S24(u, d):
    img = bg(0.9)
    S = DATA["intraday"]
    axis = 640; ppb = 230          # pixels per basis point
    text(img, (140, TOP + 60), "INTRADAY · 4 PREDECLARED HYPOTHESES", "reg", 22, MUTE, 0.3, "l", ease(ramp(u, 0.2, 1.0)))
    text(img, (140, TOP + 96), f"{S['sessions']} sessions · {S['symbols']} symbols · Kite 5-minute bars · {S['first_day']} → {S['last_day']}", "mono", 17, MUTE, 0, "l", ease(ramp(u, 0.4, 1.2)))
    best = max(S["rows"], key=lambda r: r["edge"])
    for i, r in enumerate(S["rows"]):
        y = TOP + 200 + i * 96
        g = ease_out(ramp(u, 1.0 + i * 0.3, 2.6 + i * 0.3))
        a = ease(ramp(u, 0.6 + i * 0.3, 1.2 + i * 0.3))
        text(img, (axis - 170, y), r["label"], "reg", 24, INK, 0.04, "r", a)
        e = r["edge"] * g
        hi = r is best and u > 5.6
        x0, x1 = sorted((axis, axis + e * ppb))
        shape(img, lambda dr: dr.rectangle([x0, y - 16, max(x1, x0 + 1), y + 16], fill=255), (TEAL if r["edge"] > 0 else MUTE), 0.9, glow=8 if hi else 0)
        lx = axis + e * ppb + (16 if e >= 0 else -16)
        text(img, (lx if e >= 0 else axis + 16, y), f"{r['edge']:+.2f} bp", "mono", 22, BRASS if hi else INK, 0, "l", a)
    shape(img, lambda dr: dr.line([axis, TOP + 160, axis, TOP + 560], fill=255, width=1), MUTE, 0.8)
    yc = TOP + 600
    c = ease_out(ramp(u, 9.8, 11.6)) * S["cost"]
    a = ease(ramp(u, 9.6, 10.2))
    text(img, (axis - 170, yc), "Round-trip cost", "reg", 24, CORAL, 0.04, "r", a)
    shape(img, lambda dr: dr.rectangle([axis, yc - 22, axis + c * ppb, yc + 22], fill=255), CORAL, 0.9 * a, glow=10)
    text(img, (axis + c * ppb + 18, yc), f"{c:.2f} bp", "mono", 26, CORAL, 0, "l", a)
    text(img, (W / 2, BOT - 100), "~0.6 bp edge  ·  ~4.8 bp cost", "ul", 40, INK, 0.1, "c", ease(ramp(u, 11.8, 12.6)))
    caption(img, "gross OOS edge per ₹ of turnover · docs/backtest_reports/intraday_oos_20261127_114459.json · as of 27 Nov 2026", 0.85, y=BOT - 24)
    return zoom(img, 1.0 + 0.03 * u / d)

# ── S25 · 0 / 4 ──────────────────────────────────────────────────────
def S25(u, d):
    img = canvas((0, 0, 0))
    a = ease(ramp(u, 0.15, 0.9)) * (1 - ease(ramp(u, d - 0.5, d)))
    text(img, (W / 2, CY - 20), "0 / 4", "ul", 190, INK, 0.12, "c", a, glow=10)
    text(img, (W / 2, CY + 120), "PASSED", "reg", 24, MUTE, 0.6, "c", a)
    return img

# ── S26 · restatement and the archive fingerprint ────────────────────
def S26(u, d):
    img = bg(0.8)
    M = DATA["manifest"]
    a = ease(ramp(u, 0.2, 1.0))
    text(img, (160, TOP + 90), "PAPER LEDGER · EPOCH 1 · ARCHIVED UNTOUCHED", "reg", 24, BRASS, 0.3, "l", a)
    text(img, (160, TOP + 140), f"{M['orders']} paper orders · live Kite prices · {M['archived']}", "mono", 20, MUTE, 0, "l", a)
    text(img, (160, CY - 30), "sha256", "mono", 22, MUTE, 0.1, "l", ease(ramp(u, 1.2, 1.8)))
    h = M["sha256"]
    k = int(len(h) * ease(ramp(u, 1.6, 5.2)))
    text(img, (160, CY + 30), h[:min(k, 32)], "mono", 50, BRASS, 0.02, "l", 1, glow=6)
    text(img, (160, CY + 100), h[32:k] if k > 32 else "", "mono", 50, BRASS, 0.02, "l", 1, glow=6)
    b = ease(ramp(u, 6.4, 7.4))
    text(img, (160, BOT - 120), "Stale-signal bug found · fixed · disclosed", "light", 24, INK, 0.05, "l", b)
    text(img, (160, BOT - 76), "All four books restarted together at ₹5 Cr · losing books included", "light", 24, INK, 0.05, "l", ease(ramp(u, 7.6, 8.6)))
    caption(img, "docs/paper_restatements/2026-11-27.md · data_cache/paper/archive/…manifest.json", 0.85)
    return zoom(img, 1.0 + 0.05 * u / d, 0.3, 0.5)

# ── S27 · THE GATE (hero) ────────────────────────────────────────────
# A lit portcullis slams shut; 20 tested pairs stream toward it; 19 spark off the bars;
# one (KOTAKBANK/PNB, the validated pair) threads a gap and passes into the light.
GX, GY, GH, NB = 960, 556, 560, 9
T_DROP0, T_DROP1 = 2.0, 2.55          # portcullis falls; impact at T_DROP1
WIN_HIT, FLARE = 6.6, 8.1

@lru_cache(maxsize=1)
def s27_plan():
    r = np.random.default_rng(27)
    wi = GH * 0.62; x_in0 = GX - wi / 2
    top = GY - GH * (1 + 0.11 + 0.035) / 2 + GH * 0.11
    bars = [x_in0 + wi * (i + 0.5) / NB for i in range(NB)]
    streams = []
    angles = np.linspace(-150, 150, 20) + r.normal(0, 4, 20)
    hit_times = np.linspace(3.0, 5.6, 19); r.shuffle(hit_times)
    k = 0
    for i, ang in enumerate(angles):
        a = np.deg2rad(ang)
        S = (GX + np.cos(a + np.pi) * 1250, GY + np.sin(a + np.pi) * 700)
        if i == 7:   # the one that passes: aim at the gap between bars 4 and 5
            T = ((bars[4] + bars[5]) / 2, top + GH * 0.52); th = WIN_HIT; win = True
        else:
            b = bars[int(r.integers(0, NB))]
            T = (b + r.normal(0, 1.5), top + GH * r.uniform(0.18, 0.86)); th = hit_times[k]; k += 1; win = False
        C = (S[0] + (T[0] - S[0]) * 0.55 + r.normal(0, 120), S[1] + (T[1] - S[1]) * 0.35 + r.normal(0, 120))
        t0 = th - r.uniform(1.6, 2.2)
        sparks = [(r.uniform(-np.pi, np.pi), r.uniform(60, 260), r.uniform(0.6, 1.2)) for _ in range(18)]
        streams.append(dict(S=S, C=C, T=T, t0=t0, th=th, win=win, sparks=sparks))
    dust = r.uniform([GX - 420, 160], [GX + 420, 940], (170, 2)); dv = r.normal(0, 6, (170, 2))
    burst = [(r.uniform(-1, 1), r.uniform(20, 160), r.uniform(0.8, 1.8)) for _ in range(46)]
    return streams, dust, dv, burst, top

def bez(S, C, T, p):
    p = np.asarray(p)[..., None]
    return (1 - p) ** 2 * np.array(S) + 2 * (1 - p) * p * np.array(C) + p ** 2 * np.array(T)

def S27(u, d):
    streams, dust, dv, burst, top = s27_plan()
    img = bg(0.55)
    closed = 0.10 + 0.90 * ease_in(ramp(u, T_DROP0, T_DROP1))
    flare = ease(ramp(u, FLARE - 0.4, FLARE + 0.5)) * (1 - 0.45 * ease(ramp(u, FLARE + 0.8, d - 1.2)))
    light = 0.55 + 0.25 * ease(ramp(u, 0, 2)) + 0.9 * flare
    # floor glow
    shape(img, lambda dr: dr.ellipse([GX - 520, GY + 300, GX + 520, GY + 380], fill=255), (90, 66, 36), 0.35 + 0.3 * flare, glow=40)
    rs = 0.6 + 0.9 * flare
    acc = gate3d.god_rays(img, GX, GY, int(GH * K), NB, closed, rs, t=u)          # shafts behind/around
    gate3d.draw(img, GX, GY, GH, closed=closed, bars=NB, light=light)               # stone + brass occlude
    gate3d.god_rays(img, GX, GY, int(GH * K), NB, closed, 0.18 * rs, t=u)          # thin haze in front
    # dust motes lit by the shafts
    pts = dust + dv * u
    q = 4
    ix = np.clip((pts[:, 0] * K / q).astype(int), 0, acc.shape[1] - 1); iy = np.clip((pts[:, 1] * K / q).astype(int), 0, acc.shape[0] - 1)
    lum = np.clip(acc[iy, ix] * 1.6, 0, 1)
    def motes(dr):
        for (x, y), l in zip(pts, lum):
            if l > 0.05: dr.ellipse([x - 1.3, y - 1.3, x + 1.3, y + 1.3], fill=int(255 * l))
    shape(img, motes, (255, 230, 190), 0.9)
    # impact dust at the base
    if u > T_DROP1:
        tt = u - T_DROP1; by = GY + GH * 0.5 + 18
        def puff(dr):
            for dx, sp, life in burst:
                if tt < life:
                    x = GX + dx * GH * 0.33 + np.sign(dx) * sp * tt; y = by - 22 * tt * (1 - tt / life) - abs(dx) * 4
                    a = int(200 * (1 - tt / life)); rr = 2 + 10 * tt
                    dr.ellipse([x - rr, y - rr * 0.6, x + rr, y + rr * 0.6], fill=a)
        shape(img, puff, (140, 116, 84), 0.55, glow=6)
    # streams
    for s in streams:
        if u < s["t0"]: continue
        p = ease_out(ramp(u, s["t0"], s["th"]))
        tail = max(0.0, p - 0.45)
        ps = np.linspace(tail, p, 28)
        pts_ = bez(s["S"], s["C"], s["T"], ps)
        hit = u >= s["th"]
        if s["win"]:
            col = BRASS if not hit else TEAL
            fade_t = 1.0
        else:
            col = INK if not hit else CORAL
            fade_t = 1 - ease(ramp(u, s["th"], s["th"] + 0.9))
        if fade_t > 0.01:
            for k in range(4):                         # tapered, fading trail
                seg = pts_[k * 7: k * 7 + 8]
                shape(img, lambda dr, seg=seg: dr.line([tuple(v) for v in seg], fill=255, width=1.6 + k * 0.7), col, (0.25 + 0.22 * k) * fade_t, glow=3 if k == 3 else 0)
            hx, hy = pts_[-1]
            if not hit or s["win"]:
                shape(img, lambda dr: dr.ellipse([hx - 4, hy - 4, hx + 4, hy + 4], fill=255), col, 0.95 * fade_t, glow=9)
        if hit and not s["win"]:
            tt = u - s["th"]
            def sparks(dr, s=s, tt=tt):
                for ang, sp, life in s["sparks"]:
                    if tt < life:
                        x = s["T"][0] + np.cos(ang) * sp * tt; y = s["T"][1] + np.sin(ang) * sp * tt + 260 * tt * tt
                        x2 = x - np.cos(ang) * 8; y2 = y - np.sin(ang) * 8 - 6 * tt
                        dr.line([(x2, y2), (x, y)], fill=int(255 * (1 - tt / life)), width=1.6)
            shape(img, sparks, CORAL, 1.0, glow=4)
        if s["win"] and hit:                            # through the gap, into the light
            q2 = ease_out(ramp(u, s["th"], s["th"] + 1.3))
            V = (GX, top + GH * 0.47)
            P = (s["T"][0] + (V[0] - s["T"][0]) * q2, s["T"][1] + (V[1] - s["T"][1]) * q2)
            # the whole approach path re-lights in teal once it is through
            full = bez(s["S"], s["C"], s["T"], np.linspace(0.35, 1, 40))
            shape(img, lambda dr: dr.line([tuple(v) for v in full], fill=255, width=3), TEAL, 0.85, glow=8)
            shape(img, lambda dr: dr.line([s["T"], P], fill=255, width=5 * (1 - 0.6 * q2)), TEAL, 1.0, glow=14)
            shape(img, lambda dr: dr.ellipse([P[0] - 6, P[1] - 6, P[0] + 6, P[1] + 6], fill=255), (220, 255, 240), 1.0, glow=20)
            ring = ease_out(ramp(u, s["th"], s["th"] + 0.9)); ra = 1 - ring
            if ra > 0.02:
                rr = 10 + 90 * ring
                shape(img, lambda dr: dr.ellipse([s["T"][0] - rr, s["T"][1] - rr, s["T"][0] + rr, s["T"][1] + rr], outline=255, width=2), TEAL, ra, glow=8)
            la = ease(ramp(u, s["th"] + 0.4, s["th"] + 1.1)) * (1 - ease(ramp(u, d - 1.6, d - 0.8)))
            lx = GX - GH * 0.62 / 2 - GH * 0.12 - 40
            shape(img, lambda dr: dr.line([(lx + 12, s["T"][1]), (s["T"][0] - 10, s["T"][1])], fill=255, width=1), TEAL, 0.6 * la)
            text(img, (lx, s["T"][1]), "KOTAKBANK / PNB", "mono", 24, TEAL, 0.06, "r", la, glow=6)
            text(img, (lx, s["T"][1] + 34), "the one that passed", "reg", 16, MUTE, 0.2, "r", la)
    shake = 0.0
    if u > T_DROP1:
        e = np.exp(-(u - T_DROP1) * 8.0)
        dx, dy = 7 * e * np.sin((u - T_DROP1) * 70), 9 * e * np.cos((u - T_DROP1) * 55)
    else:
        dx = dy = 0.0
    out = 1 - ease(ramp(u, d - 1.2, d))
    return fade(zoom(img, 1.0 + 0.10 * ease(u / d), 0.5, 0.52, dx, dy), out)

def s27_cues(t0=230.5):
    streams = s27_plan()[0]
    cues = [("latch", t0 + T_DROP1, 1.0)]
    for s in streams:
        cues.append(("spark", t0 + s["th"], 0.5) if not s["win"] else ("whoosh", t0 + s["th"] - 0.2, 0.5))
    cues.append(("chime", t0 + FLARE, 0.6))
    return cues

# ── S28 · wordmark and disclaimer ────────────────────────────────────
def S28(u, d):
    img = canvas((0, 0, 0))
    a = ease(ramp(u, 0.4, 2.0)) * (1 - ease(ramp(u, d - 2.0, d - 0.3)))
    wordmark(img, a, CY - 30, 128, 12)
    text(img, (W / 2, CY + 90), "Simulated trading only. Not investment advice.", "reg", 22, MUTE, 0.12, "c", a * ease(ramp(u, 1.4, 2.6)))
    return img
