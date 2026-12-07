# The Gate: a lit brass-and-stone portcullis with volumetric light, rendered as real-res sprites.
#   draw(img, cx, cy, h, closed, ...)  — cx, cy, h in design px; closed 0 (raised) … 1 (down).
import numpy as np
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from fx import K, RW, RH, font

SH = np.array([26, 19, 11], np.float32)      # shadow
MID = np.array([118, 88, 52], np.float32)    # brass mid
HI = np.array([246, 214, 160], np.float32)   # specular brass
STONE_D = np.array([30, 25, 19], np.float32)
STONE_L = np.array([92, 78, 60], np.float32)

def _ramp3(t):
    t = np.clip(t, 0, 1)[..., None]
    return np.where(t < 0.5, SH + (MID - SH) * (t / 0.5), MID + (HI - MID) * ((t - 0.5) / 0.5))

@lru_cache(maxsize=8)
def sprite(hp, bars):
    """hp: interior height in REAL px. Returns (frame RGBA, portcullis RGBA, geometry)."""
    hp = int(hp)
    wi = int(hp * 0.62); pw = int(hp * 0.12); lh = int(hp * 0.11); base = int(hp * 0.035)
    Wt, Ht = wi + 2 * pw, hp + lh + base
    rng = np.random.default_rng(hp)
    fr = np.zeros((Ht, Wt, 4), np.float32)
    # stone pillars: cylinder-ish shading, block courses, fine texture
    xs = np.linspace(0, 1, pw, dtype=np.float32)
    prof = 0.18 + 0.82 * np.clip(np.sin(np.pi * np.clip(xs * 1.05 - 0.02, 0, 1)), 0, None) ** 0.7 * (1 - 0.35 * xs)
    tex = rng.normal(0, 0.05, (Ht, pw)).astype(np.float32)
    tex = np.asarray(Image.fromarray(((tex + 0.5) * 255).clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)), np.float32) / 255 - 0.5
    for side, x0 in (("L", 0), ("R", pw + wi)):
        p = prof if side == "L" else prof[::-1] * 0.82
        shade = p[None, :] + tex * 0.6
        courses = (np.arange(Ht) % max(hp // 7, 8)) < max(2, hp // 260)
        shade[courses] *= 0.45
        col = STONE_D + (STONE_L - STONE_D) * np.clip(shade, 0, 1)[..., None]
        # brass inlay strip on the inner face
        inner = slice(pw - max(3, pw // 9), pw) if side == "L" else slice(0, max(3, pw // 9))
        col[:, inner] = _ramp3(np.linspace(0.85, 0.35, Ht)[:, None] * np.ones((1, col[:, inner].shape[1])))
        fr[:, x0:x0 + pw, :3] = col; fr[:, x0:x0 + pw, 3] = 1
    # lintel: top-lit stone with a brass band and an engraved inscription
    ly = np.linspace(0, 1, lh, dtype=np.float32)[:, None]
    lint = STONE_D + (STONE_L - STONE_D) * np.clip(0.95 - ly * 0.7 + rng.normal(0, 0.03, (lh, Wt)), 0, 1)[..., None]
    band = slice(int(lh * 0.78), int(lh * 0.9))
    lint[band] = _ramp3(np.full((band.stop - band.start, Wt), 0.75))
    fr[:lh, :, :3] = lint; fr[:lh, :, 3] = 1
    # base step
    by = np.linspace(0, 1, base, dtype=np.float32)[:, None]
    fr[Ht - base:, :, :3] = STONE_D + (STONE_L - STONE_D) * np.clip(0.8 - by * 0.6, 0, 1)[..., None] * np.ones((1, Wt, 1))
    fr[Ht - base:, :, 3] = 1
    frame = Image.fromarray(np.clip(np.dstack([fr[..., :3], fr[..., 3:] * 255]), 0, 255).astype(np.uint8), "RGBA")
    d = ImageDraw.Draw(frame)
    f = ImageFont.truetype("/System/Library/Fonts/Avenir Next.ttc", max(8, int(lh * 0.32)), index=5)
    label = "  ".join("OUT OF SAMPLE")
    tw = d.textlength(label, font=f)
    ty = int(lh * 0.28)
    d.text(((Wt - tw) / 2, ty + 1), label, font=f, fill=(150, 128, 96, 255))     # engraved highlight
    d.text(((Wt - tw) / 2, ty), label, font=f, fill=(14, 11, 7, 255))
    # portcullis (full height wi x hp + spikes), drawn once
    sp = int(hp * 0.06)
    port = np.zeros((hp + sp, wi, 4), np.float32)
    bw = max(3, int(hp * 0.028)); n = bars
    xb = [int(wi * (i + 0.5) / n) for i in range(n)]
    cyl = np.linspace(0, 1, bw, dtype=np.float32)
    cprof = 0.15 + 0.85 * np.exp(-((cyl - 0.36) / 0.28) ** 2)
    vert = 0.9 - 0.25 * np.linspace(0, 1, hp, dtype=np.float32)[:, None]
    for x in xb:
        port[:hp, x - bw // 2: x - bw // 2 + bw, :3] = _ramp3(cprof[None, :] * vert)
        port[:hp, x - bw // 2: x - bw // 2 + bw, 3] = 1
    rows = 5; th = max(2, int(hp * 0.02))
    ry = [int(hp * (k + 0.6) / (rows + 0.4)) for k in range(rows)]
    tprof = 0.95 - 0.8 * np.linspace(0, 1, th, dtype=np.float32)
    for y in ry:
        port[y:y + th, :, :3] = _ramp3(tprof[:, None] * np.ones((1, wi)) * 0.9)
        port[y:y + th, :, 3] = 1
    pimg = Image.fromarray(np.clip(np.dstack([port[..., :3], port[..., 3:] * 255]), 0, 255).astype(np.uint8), "RGBA")
    pd = ImageDraw.Draw(pimg)
    r = max(2, int(bw * 0.42))
    for x in xb:
        for y in ry:
            cy = y + th // 2
            pd.ellipse([x - r, cy - r, x + r, cy + r], fill=(60, 44, 24, 255))
            pd.ellipse([x - r * 0.6 - 1, cy - r * 0.6 - 1, x + r * 0.2, cy + r * 0.2], fill=(250, 222, 170, 255))
        pd.polygon([(x - bw * 0.9, hp - 1), (x + bw * 0.9, hp - 1), (x, hp + sp - 1)], fill=(150, 112, 66, 255))
        pd.polygon([(x - bw * 0.9, hp - 1), (x, hp - 1), (x, hp + sp - 1)], fill=(230, 196, 140, 255))
    geo = dict(Wt=Wt, Ht=Ht, wi=wi, pw=pw, lh=lh, hp=hp, sp=sp, xb=xb, bw=bw)
    return frame, pimg, geo

def opening_mask(hp, bars, closed):
    """Where light passes: interior minus bars (real px, interior-sized L image)."""
    frame, port, g = sprite(hp, bars)
    m = Image.new("L", (g["wi"], g["hp"]), 255)
    off = int(-g["hp"] * (1 - closed))
    a = port.split()[3]
    m.paste(0, (0, off), a)
    return m

def god_rays(img, cx, cy, hp, bars, closed, strength, t=0.0):
    """Volumetric light pouring through the gate towards the camera (radial blur at 1/4 res)."""
    frame, port, g = sprite(hp, bars)
    q = 4
    L = Image.new("L", (RW // q, RH // q), 0)
    om = opening_mask(hp, bars, closed).resize((max(1, g["wi"] // q), max(1, g["hp"] // q)), Image.BILINEAR)
    ox = int((cx * K - g["wi"] / 2) / q); oy = int((cy * K - g["Ht"] / 2 + g["lh"]) / q)
    L.paste(om, (ox, oy))
    src = np.asarray(L, np.float32) / 255
    acc = np.zeros_like(src)
    c = (cx * K / q, (cy * K - g["Ht"] / 2 + g["lh"] + g["hp"] * 0.45) / q)
    base = Image.fromarray((src * 255).astype(np.uint8))
    for k in range(28):
        s = 1 + k * 0.045
        w, h = base.size
        cw, ch = w / s, h / s
        box = (c[0] - c[0] / s, c[1] - c[1] / s, c[0] - c[0] / s + cw, c[1] - c[1] / s + ch)
        z = base.resize((w, h), Image.BILINEAR, box=box)
        acc += np.asarray(z, np.float32) / 255 * (0.93 ** k)
    acc = acc / 6.0
    flick = 1 + 0.05 * np.sin(t * 2.3) + 0.03 * np.sin(t * 5.1)
    rays = Image.fromarray(np.clip(acc * 255 * strength * flick, 0, 255).astype(np.uint8)).resize((RW, RH), Image.BICUBIC)
    rays = rays.filter(ImageFilter.GaussianBlur(2 * K))
    a = np.asarray(rays, np.float32)[..., None] / 255
    col = np.array([255, 210, 150], np.float32)
    arr = np.asarray(img, np.float32) + col * a * 0.9
    img.paste(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)))
    return acc

def backlight(img, cx, cy, hp, strength):
    """Warm glow behind the opening (drawn before the portcullis)."""
    frame, port, g = sprite(hp, 7)
    x0 = int(cx * K - g["wi"] / 2); y0 = int(cy * K - g["Ht"] / 2 + g["lh"])
    yy, xx = np.mgrid[0:g["hp"], 0:g["wi"]].astype(np.float32)
    r = np.sqrt(((xx - g["wi"] / 2) / (g["wi"] * 0.55)) ** 2 + ((yy - g["hp"] * 0.45) / (g["hp"] * 0.6)) ** 2)
    glow = np.clip(1.1 - r, 0, 1) ** 1.6 * min(strength, 1.2) * 0.46
    reg = img.crop((x0, y0, x0 + g["wi"], y0 + g["hp"]))
    arr = np.asarray(reg, np.float32) + np.array([255, 204, 138], np.float32) * glow[..., None]
    img.paste(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), (x0, y0))

def draw(img, cx, cy, h, closed=1.0, alpha=1.0, bars=7, light=0.0, t=0.0):
    hp = int(h * K)
    frame, port, g = sprite(hp, bars)
    X0 = int(cx * K - g["Wt"] / 2); Y0 = int(cy * K - g["Ht"] / 2)
    if light > 0: backlight(img, cx, cy, hp, light)
    # portcullis, clipped to the interior (raised part hides behind the lintel)
    off = int(-g["hp"] * (1 - closed))
    layer = Image.new("RGBA", (g["wi"], g["hp"] + g["sp"]), (0, 0, 0, 0))
    layer.paste(port, (0, off), port)
    clip = layer.crop((0, 0, g["wi"], g["hp"]))
    if closed > 0.995:                                   # spikes sit on the base when fully down
        clip = layer.crop((0, 0, g["wi"], g["hp"]))
    stack = Image.new("RGBA", (g["Wt"], g["Ht"]), (0, 0, 0, 0))
    stack.paste(clip, (g["pw"], g["lh"]), clip)
    stack.alpha_composite(frame)
    if alpha < 0.999:
        a = stack.split()[3].point(lambda v: int(v * alpha)); stack.putalpha(a)
    img.paste(stack, (X0, Y0), stack)
    return g, (X0, Y0)
