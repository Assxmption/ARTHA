# *The Gate*: production notes (27 Nov 2026)

**File:** `docs/film/ARTHA_The_Gate_1440p60.mp4` (v2). It is too large for git; keep it out of commits or use Git LFS. The v1 cuts at 1080p24 are superseded.
**Format:** 4:13 · 2560×1440 · 60 fps, rendered natively (no upscaling) · H.264 · AAC 320 kbps
**Loudness:** −16 LUFS integrated, −1.4 dBTP (lowered at the user's request), with the bass shelved by about 9 dB below 170 Hz on the score and SFX

## How it was made
- **Picture.** Every frame is rendered in code (Python, Pillow and numpy), then ffmpeg assembles them.
  - The method acts are letterboxed at 2.39:1.
  - The walkthrough opens to full 16:9 frame, the IMAX-style aspect switch.
  - The gate (`gate3d.py`) is a lit stone-and-brass portcullis with volumetric light shafts, dust and an impact shake.
  - Any text that would overflow its box is auto-fitted.
- **Real screens.** The app at `localhost:5173` was captured by Playwright with the user's own sign-in.
  - Screens were captured at a 2560×1440 viewport with the page zoomed 4/3, so the layout is identical to 1080p at native resolution.
  - Motion comes from DevTools screencast frames at about 60 fps; macros come from 3840×2160 screenshots.
  - Captures were taken on 27 Nov 2026 after the close, so the market shows as closed.
  - Each screen carries a small provenance chip with its route.
  - The archived epoch-1 PDF page is shown with a warm grade only. Its content is unaltered.
- **Terminal shot.** This is the log of a real `AnalysisCrew().run("TCS")` (job `analysis_TCS_e9024c3f`, 152 s).
  - Lines are trimmed for width; emoji and a duplicate error box are removed.
  - The real Gemini 503 is kept.
  - The FinBERT label is annotated, because FinBERT isn't installed (see below).
- **Voice.** Kokoro-82M neural TTS (Apache-2.0), run locally. It's a 70/30 blend of the British voices `bm_fable` and `bm_lewis`, at a median pitch of about 110 Hz, with no pitch shifting. The lines follow the plan's V1–V24, with natural pauses.
- **Score and SFX.** All original and synthesised in numpy: a clock tick, a Shepard–Risset rise, organ, braams, piano, a latch and ticks.
  - The music is side-chain ducked about 10 dB under the voice.
  - Voice is about 9.6 dB above the bed during speech, de-essed and with softened presence.

## Where every number comes from
| On screen | Source |
|---|---|
| 2,211 → 183 → 20 → 1; KOTAKBANK/PNB Sharpe 1.26, DD 6.6% | `data_cache/live/dashboard.json` (as of 27 Nov 2026), also on the real `/signals` capture |
| Train 2021-11-12 → 2024-11-11; test 2024-11-12 → 2026-11-27, 504 sessions | same |
| Gate: Sharpe ≥ 1 after 6% rf, DD ≤ 25%, ≥ 504 | `app/quant/backtest.py` |
| Model tiers | `app/llm/router.py` defaults |
| TPM 12,000 / 10,545 / 1,838; llama-3.3-70b; 20 of 20 failed | the log excerpt quoted in `docs/ARTHA_ARCHITECTURE.md` §1.1 (the original logs are not in the repo; labelled on screen) |
| Fact cards, TCS revenue ₹267,021 Cr, fact id `0b358fa9…` | `data_cache/factstore.db`, job `analysis_TCS_e9024c3f` |
| 87/87 citations resolved | the same real run |
| Intraday edges −0.11 / +0.43 / +0.59 / −0.55 bp vs 4.77 bp cost; 0/4 passed | `docs/backtest_reports/intraday_oos_20261127_114459.json` |
| 231 orders, sha256 `8b4c508c…0828` | `data_cache/paper/archive/ledger_epoch1_20261127_1540.manifest.json` |

**Illustrative, and labelled as such:**
- the "+38.4%" opening number;
- the random walks (captioned "no signal in any of them");
- the "Stock X" chat bubble;
- the agent and failover diagrams.

## Accuracy checklist
- [x] No return or profit claims for the live system
- [x] "Validated" used only for KOTAKBANK/PNB
- [x] Numbers dated "as of 27 Nov 2026"
- [x] No FinBERT claim; the real log line that says "FinBERT + VADER" is annotated on screen as overstated
- [x] No orchestrator or quant-narrator shown as live
- [x] Every UI shot is a real capture, and no screen content was altered
- [x] The illustrative chat bubble is labelled
- [x] The disclaimer is on the final card

## App issues found while filming (not fixed, need the owner's OK)
1. **`frontend/src/components/Fundamentals.jsx:169-171`.** A hard-coded "Quant Note" asserts a volatility-surface regime shift and "margin compression monitored". Nothing computes either. Kept out of frame.
2. **`app/crew/analysis_crew.py:189`.** The progress text says "FinBERT + VADER ensemble" even when FinBERT isn't installed.
3. **`/api/quant/fundamentals/{symbol}/narrative_stream`** raises `ValueError: Token … was created in a different Context`. The contextvar reset happens across the streaming generator. It fires after the narrative is written, and the text arrives in a single burst at the end of the stream.

## Re-rendering
The build scripts are in the session scratchpad (`film/`):
- `timeline.py` (cut)
- `vo_lines.py` + `make_vo.sh` (voice)
- `score.py` (music)
- `mix.py` (SFX and mix)
- `shots_mg.py`, `shots_screen.py`, `render.py` (picture)
- `capture.py` (screens)
