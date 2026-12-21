# Small additive/subtractive synth toolkit (numpy). Everything here is original sound design.
import numpy as np
from scipy import signal
SR = 48000
rng = np.random.default_rng(7)

def buf(dur):
    return np.zeros((int(dur * SR) + 1, 2), dtype=np.float64)

def add(out, x, t0, gain=1.0, pan=0.0):
    """Mix mono/stereo x into out at time t0 with constant-power pan (-1..1)."""
    i = int(t0 * SR)
    if i >= len(out): return
    if x.ndim == 1:
        a = (pan + 1) * np.pi / 4
        x = np.stack([x * np.cos(a), x * np.sin(a)], 1) * np.sqrt(2)
    n = min(len(x), len(out) - i)
    if i < 0:
        x = x[-i:]; n = min(len(x), len(out)); i = 0
    out[i:i + n] += x[:n] * gain

def env_adsr(n, a, d, s, r, sr=SR):
    a, d, r = int(a * sr), int(d * sr), int(r * sr)
    sus = max(n - a - d - r, 0)
    e = np.concatenate([np.linspace(0, 1, max(a, 1)), np.linspace(1, s, max(d, 1)),
                        np.full(sus, s), np.linspace(s, 0, max(r, 1))])
    return e[:n] if len(e) >= n else np.pad(e, (0, n - len(e)))

def lp(x, fc, order=2):
    sos = signal.butter(order, min(fc, SR * 0.45), "low", fs=SR, output="sos")
    return signal.sosfilt(sos, x, axis=0)

def hp(x, fc, order=2):
    sos = signal.butter(order, fc, "high", fs=SR, output="sos")
    return signal.sosfilt(sos, x, axis=0)

def bp(x, lo, hi, order=2):
    sos = signal.butter(order, [lo, hi], "band", fs=SR, output="sos")
    return signal.sosfilt(sos, x, axis=0)

def saw(f, n, phase=0.0):
    t = np.arange(n) / SR
    # band-limited-ish saw via additive up to Nyquist/2 (keeps it smooth)
    k = int(min(40, (SR / 4) // max(f, 1)))
    y = np.zeros(n)
    for h in range(1, k + 1):
        y += np.sin(2 * np.pi * f * h * t + phase * h) / h
    return y * 0.6

def note_hz(name):
    names = {"C":0,"C#":1,"Db":1,"D":2,"D#":3,"Eb":3,"E":4,"F":5,"F#":6,"Gb":6,"G":7,"G#":8,"Ab":8,"A":9,"A#":10,"Bb":10,"B":11}
    p, o = name[:-1], int(name[-1])
    return 440.0 * 2 ** ((names[p] + 12 * (o + 1) - 69) / 12)

# ── instruments ────────────────────────────────────────────────────────────
def tick(kind=0, dur=0.12):
    n = int(dur * SR); t = np.arange(n) / SR
    click = bp(rng.standard_normal(n), 2500, 6500) * np.exp(-t * 900)
    f = 2100 if kind == 0 else 1650
    wood = np.sin(2 * np.pi * f * t) * np.exp(-t * 160) * 0.5
    body = np.sin(2 * np.pi * 420 * t) * np.exp(-t * 90) * 0.25
    return (click * 0.9 + wood + body) * 0.6

def piano(f, dur=4.0, vel=1.0):
    n = int(dur * SR); t = np.arange(n) / SR
    y = np.zeros(n); B = 0.00035
    for k in range(1, 13):
        fk = f * k * np.sqrt(1 + B * k * k)
        if fk > SR / 2.2: break
        amp = (1.0 / k ** 1.25) * (1 + 0.3 * (k == 2))
        dec = 0.55 + 0.38 * k + f / 900
        y += amp * np.sin(2 * np.pi * fk * t + rng.uniform(0, 6.28)) * np.exp(-t * dec)
    hammer = lp(rng.standard_normal(n), 1800) * np.exp(-t * 220) * 0.15
    att = np.minimum(t / 0.004, 1)
    return (y + hammer) * att * 0.32 * vel

def organ(freqs, dur, a=1.4, r=2.2, bright=1.0):
    """Pipe-organ-ish additive chord (stereo via slight detune per side)."""
    n = int(dur * SR); t = np.arange(n) / SR
    L = np.zeros(n); R = np.zeros(n)
    draw = [(0.5, 0.55), (1, 1.0), (2, 0.55 * bright), (3, 0.22 * bright), (4, 0.18 * bright), (6, 0.06 * bright)]
    for f in freqs:
        for mult, amp in draw:
            fk = f * mult
            if fk > 9000: continue
            ph = rng.uniform(0, 6.28)
            L += amp * np.sin(2 * np.pi * fk * 0.9995 * t + ph)
            R += amp * np.sin(2 * np.pi * fk * 1.0005 * t + ph + 0.4)
    e = env_adsr(n, a, 0.4, 0.9, r)
    trem = 1 + 0.025 * np.sin(2 * np.pi * 5.1 * t)
    y = np.stack([L, R], 1) * (e * trem)[:, None] / (len(freqs) * 2.4)
    return lp(y, 5200)

def drone(f, dur, a=4.0, r=4.0, motion=0.15):
    n = int(dur * SR); t = np.arange(n) / SR
    y = np.zeros((n, 2))
    for mult, amp, det in [(1, 1.0, 0.0), (1, 0.7, 0.35), (1.5, 0.35, 0.2), (2, 0.4, 0.5), (3, 0.12, 0.3), (0.5, 0.6, 0.0)]:
        for ch, s in ((0, -1), (1, 1)):
            y[:, ch] += amp * np.sin(2 * np.pi * (f * mult + s * det) * t + rng.uniform(0, 6))
    lfo = 1 + motion * np.sin(2 * np.pi * 0.07 * t + 1.3)
    e = env_adsr(n, a, 0.1, 1.0, r)
    return lp(y * (e * lfo)[:, None] * 0.18, 900)

def shepard(dur, rate=0.045, base=40.0, octaves=8, level=1.0):
    """Shepard–Risset glissando: endlessly rising, never arriving."""
    n = int(dur * SR); t = np.arange(n) / SR
    y = np.zeros(n)
    center, width = np.log2(base) + octaves / 2, octaves / 5.5
    for k in range(octaves):
        pos = (k + rate * t) % octaves
        lf = np.log2(base) + pos
        f = 2 ** lf
        ph = 2 * np.pi * np.cumsum(f) / SR
        amp = np.exp(-0.5 * ((lf - center) / width) ** 2)
        y += amp * np.sin(ph)
    return y / octaves * 1.6 * level

def braam(f=55.0, dur=6.0, level=1.0):
    n = int(dur * SR); t = np.arange(n) / SR
    y = np.zeros(n)
    for mult, det, amp in [(1, 0, 1), (1, 0.6, 0.8), (1, -0.7, 0.8), (2, 0.4, 0.5), (1.5, 0.3, 0.35), (0.5, 0, 0.7)]:
        y += amp * saw(f * mult + det, n, rng.uniform(0, 6))
    y = np.tanh(y * 1.6)
    env = (1 - np.exp(-t / 0.09)) * np.exp(-t / 2.4)
    dark, bright = lp(y, 220, 4), lp(y, 1500, 2)
    mixw = np.exp(-t / 0.7)
    out = (dark * (1 - mixw) + bright * mixw) * env
    sub = np.sin(2 * np.pi * (f / 2) * t) * np.exp(-t / 3.0) * 0.9
    return (out * 0.55 + sub * 0.5) * level

def heartbeat(level=1.0):
    n = int(0.6 * SR); t = np.arange(n) / SR
    def thump(t0, a):
        tt = np.clip(t - t0, 0, None)
        f = 55 * np.exp(-tt * 6) + 38
        return a * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt * 18) * (t >= t0)
    return (thump(0, 1.0) + thump(0.16, 0.65)) * 0.8 * level

def low_hit(dur=5.0):
    n = int(dur * SR); t = np.arange(n) / SR
    f = 70 * np.exp(-t * 3) + 28
    boom = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 1.1)
    noise = lp(rng.standard_normal(n), 400) * np.exp(-t * 6) * 0.6
    return np.tanh((boom + noise) * 1.4) * 0.9

def riser(dur=2.0):
    n = int(dur * SR); t = np.arange(n) / SR
    x = rng.standard_normal(n)
    out = np.zeros(n); seg = 2400
    for i in range(0, n, seg):
        fc = 200 + (t[i] / dur) ** 2 * 7000
        out[i:i + seg] = bp(x[i:i + seg], max(fc * 0.6, 80), fc * 1.4, 1)
    return out * (t / dur) ** 2.2 * 0.7

def whoosh(dur=0.9):
    n = int(dur * SR); t = np.arange(n) / SR
    x = rng.standard_normal(n); out = np.zeros(n); seg = 1200
    for i in range(0, n, seg):
        p = t[i] / dur; fc = 300 + 5000 * np.sin(np.pi * p) ** 2
        out[i:i + seg] = bp(x[i:i + seg], fc * 0.5, fc * 1.5, 1)
    return out * np.sin(np.pi * t / dur) ** 2 * 0.6

def latch():
    n = int(1.2 * SR); t = np.arange(n) / SR
    def clk(t0, f, a):
        tt = np.clip(t - t0, 0, None); m = t >= t0
        return a * m * (bp(rng.standard_normal(n), 1500, 7000) * np.exp(-tt * 400)
                        + 0.6 * np.sin(2 * np.pi * f * tt) * np.exp(-tt * 30)
                        + 0.3 * np.sin(2 * np.pi * f * 2.71 * tt) * np.exp(-tt * 45))
    thud = np.sin(2 * np.pi * 90 * t) * np.exp(-t * 25) * 0.7
    return (clk(0, 880, 0.8) + clk(0.085, 1240, 1.0) + thud) * 0.6

def chime(f=1318.5, dur=3.0):
    n = int(dur * SR); t = np.arange(n) / SR
    y = sum(a * np.sin(2 * np.pi * f * m * t) * np.exp(-t * d) for m, a, d in
            [(1, 1, 1.4), (2.76, 0.45, 2.6), (5.40, 0.25, 4.5), (8.93, 0.12, 7)])
    return y * np.minimum(t / 0.002, 1) * 0.3

def key_tap():
    n = int(0.07 * SR); t = np.arange(n) / SR
    return (bp(rng.standard_normal(n), 1200, 5000) * np.exp(-t * 300) * 0.6
            + np.sin(2 * np.pi * 230 * t) * np.exp(-t * 120) * 0.3) * 0.5

def ui_tick():
    n = int(0.05 * SR); t = np.arange(n) / SR
    return np.sin(2 * np.pi * 3100 * t) * np.exp(-t * 180) * 0.25

def glitch(dur=0.35):
    n = int(dur * SR)
    x = rng.standard_normal(n)
    hold = np.repeat(x[::37], 37)[:n]
    gate = (rng.random(n // 600 + 1) > 0.45).repeat(600)[:n]
    return bp(hold, 300, 6000) * gate * 0.35

def stage_pulse(f=110.0):
    n = int(0.9 * SR); t = np.arange(n) / SR
    return (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * 2 * f * t)) * np.exp(-t * 5) * 0.5

def reverb(x, seconds=3.2, wet=0.3, predelay=0.02):
    n = int(seconds * SR); t = np.arange(n) / SR
    ir = np.zeros((n, 2))
    for ch in range(2):
        noise = rng.standard_normal(n)
        ir[:, ch] = lp(noise, 6000) * np.exp(-t * 6.9 / seconds)
    ir[: int(predelay * SR)] = 0
    ir /= np.sqrt((ir ** 2).sum(0))
    y = np.stack([signal.fftconvolve(x[:, c], ir[:, c])[: len(x)] for c in range(2)], 1)
    return x * (1 - wet) + y * wet * 1.8
