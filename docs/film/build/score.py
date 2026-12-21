# Original score for "The Gate". Key: D minor → D major resolve. Motifs: clock (time),
# Shepard rise (uncertainty), organ (method), single piano note (the yes).
import numpy as np, soundfile as sf
from synth import *
import timeline as T
N = T.DUR + 3
M = buf(N)            # music bus
n = note_hz
BEAT = 60 / 66        # 66 bpm

# ── ACT I: cold open ───────────────────────────────────────────────
add(M, drone(n("D2"), 21.0, a=3.0, r=1.5), 0.0, 0.9)
for i, t in enumerate(np.arange(0.5, 7.0, 1.0)):          # watch tick, then it stops
    add(M, tick(i % 2), t, 0.55, 0.25)
# breath of silence at 7.0, then the pulse begins under the 2,211 lines
for t in np.arange(13.6, 20.0, BEAT):
    add(M, heartbeat(0.9), t, 0.9)
add(M, shepard(7.0, rate=0.12, level=0.5), 13.5, 0.35)
add(M, riser(2.2), 18.3, 0.5)
add(M, braam(n("D1") * 2, 7.0), 20.5, 1.0)                   # ARTHA title
add(M, piano(n("A4"), 6.0, 0.9), 21.3, 0.8, 0.1)

# ── ACT II: the problem — clock returns at 66 bpm, Shepard rises ──
for i, t in enumerate(np.arange(26.0, 51.4, BEAT)):
    add(M, tick(i % 2), t, 0.42, 0.25)
    if i % 2 == 0: add(M, heartbeat(0.7), t, 0.8)
add(M, drone(n("D2"), 26.0, a=2.0, r=0.3, motion=0.3), 26.0, 0.8)
sh = shepard(25.5, rate=0.05, level=1.0)
sh *= np.linspace(0.25, 1.0, len(sh)) ** 1.5
add(M, sh, 26.0, 0.5)
add(M, organ([n("D3"), n("F3"), n("A3")], 6.0, a=3.0, r=0.2, bright=0.4), 45.5, 0.35)
add(M, riser(3.0), 48.4, 0.55)
# hard cut to silence at 51.4 → "who checks it?"
M[int(51.45 * SR):int(52.5 * SR)] = 0

# ── ACT III: the idea — warm organ, the gate ──────────────────────
prog = [(["D3", "F3", "A3", "D4"], 52.5, 6.5), (["Bb2", "D3", "F3", "Bb3"], 59.0, 6.5),
        (["F2", "C3", "F3", "A3"], 65.5, 4.5), (["C3", "E3", "G3", "C4"], 70.0, 4.5),
        (["D3", "F3", "A3", "D4"], 74.5, 5.5), (["Bb2", "D3", "F3", "D4"], 80.0, 5.5),
        (["G2", "D3", "G3", "Bb3"], 85.5, 7.5)]
for notes, t0, d in prog:
    add(M, organ([n(x) for x in notes], d + 1.8, a=1.2, r=1.8, bright=0.7), t0, 0.55)
add(M, drone(n("D2"), 40.5, a=2.0, r=3.0, motion=0.1), 52.5, 0.55)
for t in np.arange(53.0, 92.5, BEAT * 2):
    add(M, tick(0), t, 0.18, 0.3)
add(M, piano(n("D5"), 5.0, 0.7), 52.8, 0.55, -0.2)
add(M, braam(n("D1") * 2, 5.0, 0.6), 65.5, 0.55)            # the gate

# ── ACT IV: the models — pulse picks up ───────────────────────────
prog2 = [(["D3", "F3", "A3", "C4"], 93.0, 7.3), (["Bb2", "F3", "A3", "D4"], 100.3, 7.3),
         (["C3", "G3", "C4", "E4"], 107.6, 4.0), (["A2", "E3", "A3", "C#4"], 111.6, 5.9)]
for notes, t0, d in prog2:
    add(M, organ([n(x) for x in notes], d + 1.6, a=0.9, r=1.6, bright=0.8), t0, 0.5)
arp = ["D4", "A4", "F4", "A4"]
for i, t in enumerate(np.arange(93.0, 117.0, BEAT / 2)):
    add(M, piano(n(arp[i % 4]), 1.6, 0.45), t, 0.38, 0.35 if i % 2 else -0.35)
for t in np.arange(93.0, 117.0, BEAT):
    add(M, heartbeat(0.5), t, 0.6)

# ── ACT V: the walkthrough — full frame, score lifts ──────────────
bar = BEAT * 4
seq = [["D3", "F3", "A3"], ["Bb2", "D3", "F3"], ["F3", "A3", "C4"], ["C3", "E3", "G3"]]
arps = [["D4", "A4", "F5", "A4"], ["D4", "Bb4", "F5", "Bb4"], ["C4", "A4", "F5", "A4"], ["C4", "G4", "E5", "G4"]]
t = 117.5; k = 0
while t < 198.0:
    ch = seq[k % 4]
    add(M, organ([n(x) for x in ch] + [n(ch[0][:-1] + "2")], bar * 2 + 1.5, a=1.0, r=1.5, bright=0.75), t, 0.42)
    for j in range(16):
        tj = t + j * BEAT / 2
        if tj >= 198.0: break
        add(M, piano(n(arps[k % 4][j % 4]), 1.4, 0.5 if j % 4 else 0.7), tj, 0.32, 0.4 if j % 2 else -0.4)
    for j in range(8):
        add(M, heartbeat(0.45), t + j * BEAT, 0.55)
    t += bar * 2; k += 1
for i, t in enumerate(np.arange(117.5, 198.0, BEAT)):
    add(M, tick(i % 2), t, 0.16, 0.3)

# ── ACT VI: the difference — thin, drop, hum, resolve ─────────────
add(M, organ([n("D4"), n("A4")], 15.0, a=2.0, r=1.0, bright=0.3), 199.0, 0.35)
add(M, drone(n("D2"), 14.6, a=1.0, r=0.6, motion=0.4), 199.0, 0.6)
for i, t in enumerate(np.arange(199.0, 213.3, BEAT)):          # clock alone, louder
    add(M, tick(i % 2), t, 0.35 + 0.02 * i, 0.2)
add(M, riser(2.6), 210.9, 0.4)
M[int(213.45 * SR):int(219.0 * SR)] *= 0
add(M, low_hit(6.0), 213.5, 1.0)                            # 0 / 4
add(M, drone(n("D2"), 12.0, a=3.0, r=1.0, motion=0.2), 219.0, 0.55)   # hum returns
add(M, shepard(11.0, rate=-0.02, level=0.6), 219.5, 0.18)   # falling, quieter
res = [(["D3", "F3", "A3", "D4"], 230.5, 3.5), (["Bb2", "F3", "Bb3", "D4"], 234.0, 3.0),
       (["C3", "G3", "C4", "E4"], 237.0, 2.6), (["D3", "F#3", "A3", "D4", "F#4"], 239.6, 13.0)]
for notes, t0, d in res:
    add(M, organ([n(x) for x in notes] + [n(notes[0][:-1] + "2")], d + 1.2, a=1.0, r=3.5, bright=0.9), t0, 0.62)
add(M, braam(n("D1") * 2, 7.0, 0.8), 239.6, 0.7)
add(M, piano(n("F#5"), 7.0, 0.8), 242.2, 0.7, 0.15)         # the rare yes
add(M, piano(n("D5"), 8.0, 0.6), 244.6, 0.45, -0.15)

M = reverb(M, 3.6, 0.32)
end = int(252.8 * SR)
fade = int(3.0 * SR)
M[end - fade:end] *= np.linspace(1, 0, fade)[:, None]
M[end:] = 0
M = hp(M, 28)
M /= np.max(np.abs(M)) + 1e-9
sf.write("audio/music.wav", (M * 0.9).astype(np.float32), SR)
print("music", M.shape[0] / SR)
