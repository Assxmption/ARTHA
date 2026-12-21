# Visual toolkit. Shots are authored in DESIGN coordinates (1920x1080); everything is rasterised
# natively at the REAL output size (2560x1440) via a uniform scale K, so nothing is upscaled.
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from functools import lru_cache

W, H = 1920, 1080                 # design space
RW, RH = 2560, 1440               # real raster
K = RW / W
LB = 138                          # 2.39:1 letterbox bar (design px)
BG = (10, 8, 5)
BRASS = (232, 192, 134)
BRASS_DIM = (150, 122, 82)
TEAL = (162, 208, 192)
CORAL = (255, 180, 171)
INK = (226, 214, 192)
MUTE = (128, 116, 96)
FAINT = (70, 62, 50)

F = {
    "ul": ("/System/Library/Fonts/Avenir Next.ttc", 10),
    "reg": ("/System/Library/Fonts/Avenir Next.ttc", 7),
    "med": ("/System/Library/Fonts/Avenir Next.ttc", 5),
    "demi": ("/System/Library/Fonts/Avenir Next.ttc", 2),
    "mono": ("/System/Library/Fonts/SFNSMono.ttf", 0),
    "menlo": ("/System/Library/Fonts/Menlo.ttc", 0),
    "thin": ("/System/Library/Fonts/HelveticaNeue.ttc", 12),
    "light": ("/System/Library/Fonts/HelveticaNeue.ttc", 7),
}

@lru_cache(maxsize=512)
def font(kind, size):
    """size in DESIGN px; the face is loaded at real pixel size."""
    p, i = F[kind]
    return ImageFont.truetype(p, max(1, int(round(size * K))), index=i)

def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))

def ease(x):
    x = clamp(x); return x * x * (3 - 2 * x)

def ease_out(x):
    x = clamp(x); return 1 - (1 - x) ** 3

def ease_in(x):
    x = clamp(x); return x * x

def ramp(u, a, b):
    return clamp((u - a) / max(b - a, 1e-6))

def canvas(color=BG):
    return Image.new("RGB", (RW, RH), color)

@lru_cache(maxsize=4)
def _haze(strength):
    y, x = np.mgrid[0:RH, 0:RW].astype(np.float32)
    r = np.sqrt(((x - RW / 2) / (RW * 0.62)) ** 2 + ((y - RH / 2) / (RH * 0.62)) ** 2)
    g = np.clip(1 - r, 0, 1) ** 1.6 * strength
    base = np.array(BG, np.float32); warm = np.array([34, 26, 15], np.float32)
    return Image.fromarray((base + (warm - base) * g[..., None]).astype(np.uint8))

def bg(strength=1.0):
    return _haze(round(strength, 2)).copy()

# ── scaled drawing ───────────────────────────────────────────────────
def _sxy(xy):
    if not xy: return xy
    if isinstance(xy[0], (tuple, list, np.ndarray)):
        return [(float(p[0]) * K, float(p[1]) * K) for p in xy]
    return [float(v) * K for v in xy]

class SDraw:
    """ImageDraw proxy: takes design coordinates, draws at real resolution."""
    def __init__(self, d): self.d = d
    def _w(self, w): return max(1, int(round(w * K)))
    def line(self, xy, fill=255, width=1): self.d.line(_sxy(xy), fill=fill, width=self._w(width))
    def rectangle(self, xy, fill=None, outline=None, width=1):
        self.d.rectangle(_sxy(xy), fill=fill, outline=outline, width=self._w(width))
    def rounded_rectangle(self, xy, radius=0, fill=None, outline=None, width=1):
        self.d.rounded_rectangle(_sxy(xy), radius=radius * K, fill=fill, outline=outline, width=self._w(width))
    def ellipse(self, xy, fill=None, outline=None, width=1):
        self.d.ellipse(_sxy(xy), fill=fill, outline=outline, width=self._w(width))
    def polygon(self, xy, fill=None, outline=None): self.d.polygon(_sxy(xy), fill=fill, outline=outline)

def tracked_size(text, fnt, tracking):
    w = 0
    for ch in text: w += fnt.getlength(ch) + tracking
    return w - tracking if text else 0

def text(img, xy, s, kind="reg", size=32, fill=INK, tracking=0.0, anchor="l", alpha=1.0, glow=0, maxw=None):
    """Tracked text. xy/size/maxw in design px; y is the visual middle. Returns width (design px).
    maxw: shrink the size until the string fits — nothing ever spills out of its box."""
    if not s: return 0
    fnt = font(kind, size)
    tr = tracking * size * K
    tw = tracked_size(s, fnt, tr) / K
    if maxw and tw > maxw:
        size = size * maxw / tw * 0.995
        fnt = font(kind, size); tr = tracking * size * K; tw = tracked_size(s, fnt, tr) / K
    if alpha <= 0.003: return tw
    x, y = xy
    if anchor == "c": x -= tw / 2
    elif anchor == "r": x -= tw
    asc, desc = fnt.getmetrics()
    x *= K; y0 = y * K - (asc - desc) / 2 - desc * 0.2
    layer = Image.new("L", img.size, 0)
    d = ImageDraw.Draw(layer)
    cx = x
    for ch in s:
        d.text((cx, y0), ch, font=fnt, fill=255)
        cx += fnt.getlength(ch) + tr
    _comp(img, layer, fill, alpha, glow * K)
    return tw

def _comp(img, mask, fill, alpha, glow=0):
    bb = mask.getbbox()
    if not bb: return
    pad = int(glow * 3) + 2
    x0, y0 = max(bb[0] - pad, 0), max(bb[1] - pad, 0)
    x1, y1 = min(bb[2] + pad, img.size[0]), min(bb[3] + pad, img.size[1])
    m = mask.crop((x0, y0, x1, y1)); region = img.crop((x0, y0, x1, y1))
    if glow:
        g = m.filter(ImageFilter.GaussianBlur(glow))
        region = _blend(region, np.asarray(g, np.float32) / 255 * 0.85 * alpha, fill, add=True)
    region = _blend(region, np.asarray(m, np.float32) / 255 * alpha, fill)
    img.paste(region, (x0, y0))

def _blend(region, a, fill, add=False):
    arr = np.asarray(region, np.float32); col = np.array(fill, np.float32)
    arr = arr + col * a[..., None] if add else arr * (1 - a[..., None]) + col * a[..., None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

def shape(img, fn, fill, alpha=1.0, glow=0):
    """fn(draw) draws in design coords (white) on a real-res mask; composited with fill/alpha (+glow)."""
    if alpha <= 0.003: return
    m = Image.new("L", img.size, 0)
    fn(SDraw(ImageDraw.Draw(m)))
    _comp(img, m, fill, alpha, glow * K)

def zoom(img, s, cx=0.5, cy=0.5, dx=0.0, dy=0.0):
    """Camera push (s) about a normalised centre, with optional design-px offset (shake)."""
    w, h = img.size
    cw, ch = w / s, h / s
    x0 = clamp(cx * w - cw / 2 + dx * K, 0, w - cw); y0 = clamp(cy * h - ch / 2 + dy * K, 0, h - ch)
    if abs(s - 1) < 1e-4 and dx == 0 and dy == 0: return img
    return img.resize((RW, RH), Image.BICUBIC, box=(x0, y0, x0 + cw, y0 + ch))

def fade(img, a):
    if a >= 0.999: return img
    return Image.fromarray((np.asarray(img, np.float32) * max(a, 0)).astype(np.uint8))

def blend(a, b, t):
    return Image.blend(a, b, clamp(t))

# ── post: fine grain, vignette, letterbox ─────────────────────────────
_rng = np.random.default_rng(3)
_GRAIN = [_rng.standard_normal((RH, RW)).astype(np.float32) for _ in range(6)]

@lru_cache(maxsize=4)
def _vignette(strength):
    y, x = np.mgrid[0:RH, 0:RW].astype(np.float32)
    r = np.sqrt(((x - RW / 2) / (RW / 2)) ** 2 + ((y - RH / 2) / (RH / 2)) ** 2)
    return (1 - strength * np.clip(r - 0.6, 0, None) ** 1.8).astype(np.float32)

def post(img, frame, letterbox=True, grain=1.2, vig=0.45, lift=2.0):
    a = np.asarray(img, np.float32)
    a = a * _vignette(round(vig, 2))[..., None]
    if grain > 0:
        g = _GRAIN[(frame // 2) % len(_GRAIN)]          # grain refreshes at 30 Hz: film-like, not fizzing
        lum = a.mean(2, keepdims=True)
        a = a + g[..., None] * grain * (0.35 + 0.65 * np.clip(lum / 90, 0, 1))   # less in deep shadow
    a = lift + a * (1 - lift / 255)
    if letterbox:
        lb = int(round(LB * K)); a[:lb] = 0; a[RH - lb:] = 0
    return np.clip(a, 0, 255).astype(np.uint8)

def gate(img, cx, cy, h, closed=1.0, alpha=1.0, color=None, bars=7, glow=0, light=0.0):
    """Compatibility wrapper → the rendered 3-D gate (gate3d)."""
    import gate3d
    gate3d.draw(img, cx, cy, h, closed=closed, alpha=alpha, bars=bars, light=light)
