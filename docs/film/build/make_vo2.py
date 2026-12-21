import re, numpy as np, soundfile as sf, subprocess, json
from kk import KPipeline
from vo2_lines import LINES
import timeline as T
SR = 24000
p = KPipeline(lang_code='b', repo_id='hexgrad/Kokoro-82M')
VOICE = 0.7 * p.load_voice('bm_fable') + 0.3 * p.load_voice('bm_lewis')
GAP = {"|": 0.28, "||": 0.6}
starts = sorted(T.VO.items(), key=lambda kv: kv[1])
def window(k):
    t0 = T.VO[k]; nxt = [v for kk, v in starts if v > t0]
    end = min(nxt) - 0.35 if nxt else 241.0
    return end - t0
def synth(text, speed):
    parts = re.split(r"\s*(\|\|?)\s*", text)
    segs, gaps = [], []
    for i, part in enumerate(parts):
        if i % 2 == 0:
            if part.strip():
                a = np.concatenate([x.numpy() for _, _, x in p(part.strip(), voice=VOICE, speed=speed)])
                nz = np.where(np.abs(a) > 0.003)[0]          # trim model padding
                segs.append(a[max(nz[0] - 240, 0): nz[-1] + 1200] if len(nz) else a)
        else:
            gaps.append(GAP[part])
    return segs, gaps
report = {}
import sys
only = set(sys.argv[1:])
for k, text in LINES.items():
    if only and k not in only: continue
    win = window(k); speed = 0.94
    for _ in range(4):
        segs, gaps = synth(text, speed)
        dur = sum(len(s) for s in segs) / SR + sum(gaps)
        if dur <= win: break
        speed = min(speed * (dur / win) ** 0.8 + 0.01, 1.15)
    scale = 1.0 if dur <= win else max(0.6, 1 - (dur - win) / max(sum(gaps), 1e-6))
    out = []
    for i, s in enumerate(segs):
        out.append(s)
        if i < len(gaps): out.append(np.zeros(int(gaps[i] * scale * SR)))
    a = np.concatenate(out)
    sf.write(f"vo2/{k}_raw.wav", a, SR)
    report[k] = {"speed": round(speed, 3), "dur": round(len(a) / SR, 2), "window": round(win, 2)}
    print(k, report[k], flush=True)

