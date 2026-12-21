# Renders the picture: every frame from its shot function, post-processed, piped to ffmpeg in
# parallel chunks, then concatenated losslessly.  Usage: python render.py [start_s end_s]
import os, sys, subprocess, json
from multiprocessing import Pool
import numpy as np
import timeline as T
import fx

def shot_fn(sid):
    import shots_mg, shots_screen
    return getattr(shots_screen, sid, None) or getattr(shots_mg, sid)

# soft transitions (from, to, overlap seconds) — everything else is a hard cut
DISSOLVE = {("S10", "S11"): 0.6, ("S27", "S28"): 0.0}

def frame(fi):
    t = fi / T.FPS
    sid, a, b, lbx = T.shot_at(t)
    img = shot_fn(sid)(t - a, b - a)
    # dissolve into the next shot
    nxt = [s for s in T.SHOTS if s[1] == b]
    if nxt and (sid, nxt[0][0]) in DISSOLVE:
        ov = DISSOLVE[(sid, nxt[0][0])]
        if ov and t > b - ov:
            k = (t - (b - ov)) / ov
            img2 = shot_fn(nxt[0][0])(0.0, nxt[0][2] - nxt[0][1])
            img = fx.blend(img, img2, k)
    screen = not lbx
    return fx.post(img, fi, letterbox=lbx, grain=0.0 if screen else 1.2, vig=0.25 if screen else 0.45,
                   lift=1.5 if screen else 2.0)

def chunk(args):
    k, f0, f1 = args
    out = f"render/chunk_{k:03d}.mp4"
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", f"{T.W}x{T.H}", "-r", str(T.FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium",
                          "-crf", "12", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    for fi in range(f0, f1):
        try:
            p.stdin.write(frame(fi).tobytes())
        except Exception as e:
            raise RuntimeError(f"frame {fi} (t={fi / T.FPS:.2f}s): {e!r}")
    p.stdin.close(); p.wait()
    return out

if __name__ == "__main__":
    os.makedirs("render", exist_ok=True)
    s0 = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    s1 = float(sys.argv[2]) if len(sys.argv) > 2 else T.DUR
    F0, F1 = int(s0 * T.FPS), int(s1 * T.FPS)
    n = 10
    step = (F1 - F0 + n - 1) // n
    jobs = [(k, F0 + k * step, min(F0 + (k + 1) * step, F1)) for k in range(n) if F0 + k * step < F1]
    with Pool(len(jobs)) as pool:
        outs = pool.map(chunk, jobs)
    with open("render/list.txt", "w") as f:
        for o in outs: f.write(f"file '{os.path.basename(o)}'\n")
    name = "render/picture.mp4" if (s0, s1) == (0.0, T.DUR) else f"render/preview_{int(s0)}_{int(s1)}.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", "render/list.txt", "-c", "copy", name], check=True)
    print(name)
