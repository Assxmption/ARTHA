# Sound design + final mix: VO bus, SFX bus, music ducked under the voice (≈ −10 dB), mastered.
import numpy as np, soundfile as sf, subprocess, json
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from synth import *
import timeline as T
import shots_mg as MG
import shots_screen as SC

N = T.DUR + 3
vo = buf(N)
for k, t0 in T.VO.items():
    x, sr = sf.read(f"vo/{k}.wav"); assert sr == SR
    add(vo, x.astype(np.float64), t0, 1.0, 0.0)

sfx = buf(N)
for g in MG.GLITCH: add(sfx, glitch(0.3), g, 0.7, 0.2)
for a in (0.9, 2.5, 4.1): add(sfx, whoosh(1.2), 36.5 + a, 0.25, -0.2)
add(sfx, low_hit(1.5) * 0.5, 36.5 + 6.2, 0.5)
add(sfx, low_hit(1.0), 51.42, 0.55)
for a in (3.0, 5.2, 7.6): add(sfx, ui_tick(), 52.5 + a, 0.8, 0.1)
add(sfx, latch(), 52.5 + 10.4, 0.6)
add(sfx, latch(), 65.5 + 2.62, 0.9)
for t in MG.typing_cues(): add(sfx, ui_tick(), t, 0.35, 0.15)
add(sfx, chime(1174.7), 85.5 + 2.4, 0.35, 0.1)
for a in (2.2, 4.6, 7.4): add(sfx, ui_tick(), 93 + a, 0.7)
add(sfx, chime(1480.0), 93 + 15.9, 0.35)
add(sfx, whoosh(1.2), 111.4, 0.3, -0.4)
add(sfx, glitch(0.18), 112.6, 0.6, 0.1); add(sfx, ui_tick(), 112.6, 1.0)
add(sfx, whoosh(0.8), 112.9, 0.35, 0.3)
add(sfx, chime(1318.5), 113.7, 0.3, 0.2)
for t in MG.term_cues(): add(sfx, stage_pulse(110.0), t, 0.45)
for i in range(4): add(sfx, ui_tick(), 199.0 + 1.0 + i * 0.3, 0.5)
add(sfx, riser(1.8) * 0.6, 199.0 + 8.2, 0.35)
for i in range(64): add(sfx, ui_tick(), 219.0 + 1.6 + i * (3.6 / 64), 0.22, 0.1)
for kind, t, g in MG.s27_cues():
    if kind == "latch": add(sfx, latch(), t, g); add(sfx, low_hit(2.5), t, 0.6)
    elif kind == "spark": add(sfx, ui_tick(), t, g, 0.2); add(sfx, glitch(0.12), t, 0.25, -0.2)
    elif kind == "whoosh": add(sfx, whoosh(1.4), t, g)
    elif kind == "chime": add(sfx, chime(1479.98, 4.0), t, g)
for kind, t, g in SC.cues():
    add(sfx, {"tap": key_tap, "tick": ui_tick, "chime": lambda: chime(1318.5), "whoosh": whoosh,
              "pulse": lambda: stage_pulse(98.0)}[kind](), t, g, 0.1)

music, sr = sf.read("audio/music.wav"); music = music[: len(vo)]
if len(music) < len(vo): music = np.pad(music, ((0, len(vo) - len(music)), (0, 0)))

# sidechain duck: VO envelope (fast attack, slow release)
env = np.abs(vo).max(1)
env = maximum_filter1d(env, int(0.05 * SR))
env = uniform_filter1d(env, int(0.35 * SR))
env = np.clip(env / (np.percentile(env[env > 1e-4], 90) + 1e-9), 0, 1)
duck = 1 - 0.55 * env                     # ≈ −7 dB under speech
def low_shelf(x, f0=150.0, gain_db=-6.0):
    """RBJ low-shelf biquad: trims the boom without thinning the mids."""
    from scipy.signal import lfilter
    A = 10 ** (gain_db / 40); w0 = 2 * np.pi * f0 / SR; al = np.sin(w0) / 2 * np.sqrt(2)
    cw = np.cos(w0); sA = 2 * np.sqrt(A) * al
    b0 = A * ((A + 1) - (A - 1) * cw + sA); b1 = 2 * A * ((A - 1) - (A + 1) * cw); b2 = A * ((A + 1) - (A - 1) * cw - sA)
    a0 = (A + 1) + (A - 1) * cw + sA; a1 = -2 * ((A - 1) + (A + 1) * cw); a2 = (A + 1) + (A - 1) * cw - sA
    return lfilter([b0 / a0, b1 / a0, b2 / a0], [1, a1 / a0, a2 / a0], x, axis=0)
music = hp(low_shelf(music, 170.0, -9.0), 40)
sfx = hp(low_shelf(sfx, 170.0, -8.0), 38)
mix = vo * 0.5 + sfx * 0.7 + music * duck[:, None] * 0.78
mix = np.tanh(mix * 1.1) / 1.1            # gentle safety saturation
sf.write("audio/mix_pre.wav", mix.astype(np.float32), SR)
sf.write("audio/vo_bus.wav", vo.astype(np.float32), SR)

# two-pass loudness normalisation to −14 LUFS, −1.5 dBTP
m = subprocess.run(["ffmpeg", "-hide_banner", "-i", "audio/mix_pre.wav", "-af",
                    "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"],
                   capture_output=True, text=True).stderr
j = json.loads(m[m.rfind("{"): m.rfind("}") + 1])
af = (f"loudnorm=I=-16:TP=-1.5:LRA=11:measured_I={j['input_i']}:measured_TP={j['input_tp']}:"
      f"measured_LRA={j['input_lra']}:measured_thresh={j['input_thresh']}:offset={j['target_offset']}:linear=true")
subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", "audio/mix_pre.wav", "-af", af, "-ar", "48000", "audio/mix.wav"], check=True)
print("mixed; input LUFS", j["input_i"])
