# ARTHA: Film production plan
**Working title:** *The Gate*
**Runtime:** about 4:15 (cap 5:00) · 16:9 · narrated
**Status:** research and planning only. Nothing has been generated yet.

---

## 1. What ARTHA is (verified against the code, 27–28 Nov 2026)

Each claim below is tagged:
- **[IMPL+TESTED]** built and covered by tests
- **[DEMO]** shown working live
- **[DESIGNED]** in the spec or code but not active in live runs
- **[PROPOSED]** roadmap only

### 1.1 The problem
ARTHA began as a general CrewAI research bot that never worked. The spec (`docs/ARTHA_ARCHITECTURE.md` §1) found that every one of its 20 saved job logs was a Groq rate-limit failure. The causes:
- one large model (llama-3.3-70b) did every job;
- several keys from the same account were rotated, which Groq meters per organisation, so it didn't help;
- each agent's full transcript was stacked into the next agent's prompt;
- nothing was checkpointed.

The deeper problem: LLM "trading assistants" let a language model produce numbers (returns, ratios, forecasts) that nobody can check, and backtests tuned until they look good.

### 1.2 The idea (spec §4, AGENTS.md)
**Deterministic code computes every number. AI only explains numbers that already exist.** An out-of-sample gate decides what counts as a signal.

Inspirations named in the spec:
- Screener.in (row-level fundamentals)
- Harvey AI (domain narration over structured data)
- publicly known Renaissance-style statistical arbitrage and regime detection
- the TradingAgents multi-agent framework

### 1.3 Architecture (what actually runs)
- **Data** [IMPL+TESTED, DEMO]:
  - Kite Connect, read-only: batched quotes, depth, 5-minute candles, option chains.
  - Yahoo fallback.
  - A point-in-time security master (69 names, with renames tracked).
  - The 2026 NSE holiday calendar.
- **Quant engine** [IMPL+TESTED, DEMO]: `app/quant/live_dashboard.py`.
  - Six predeclared momentum/reversal "sleeves", inverse-vol weighted, with a 10% vol target.
  - Engle-Granger and Kalman stat-arb pairs.
  - An HMM regime model.
  - Recomputed after every close.
- **Validation gate** [IMPL+TESTED]: the last 504 sessions are out-of-sample. A pass needs Sharpe ≥ 1 after a 6% risk-free rate and max drawdown ≤ 25%. Constants in `app/quant/backtest.py`.
- **Fact Store** [IMPL+TESTED]: typed Pydantic facts in SQLite (Postgres-ready). Each agent reads only the facts it needs; nothing is stacked into a growing transcript.
- **Agent pipeline** [IMPL+TESTED]: `app/crew/analysis_crew.py`, plain Python orchestration.
  1. Stage 1: fundamentals facts, plus news sentiment from VADER. FinBERT is coded [DESIGNED] but not installed.
  2. Stage 2: fundamentals narrator, sentiment narrator, risk checks and risk narration.
  3. Stage 3: the Writer synthesises the report, then a **citation gate** checks it. If any claim isn't traceable to a fact, the report falls back to a fact-only version.
  - Every stage is checkpointed, so a failure resumes where it stopped.
  - Orchestrator and Quant-Narrator agents exist but are **not in the live pipeline** [DESIGNED].
- **Models** [IMPL; verified in `app/llm/router.py`, no overrides in `.env`]:
  - **Cheap tier** (narrators): Gemini Flash (`gemini-3.6-flash`) → Groq `gpt-oss-20b`.
  - **Mid tier** (risk narration): Groq `gpt-oss-120b` → Gemini Flash.
  - **Deep tier** (Writer, once per job): Groq `gpt-oss-120b` → Gemini Flash.
  - Ollama `llama3.1:8b` is an optional local fallback, not running.
  - Failover happens through LiteLLM on real rate-limit errors (429s), with jittered backoff and no fake key rotation.
  - Visitors may bring their own Groq or Gemini key.
- **Distinctions for the narration:**
  - A **model** generates text.
  - An **agent** is a narrowly scoped function that calls a model with specific facts.
  - **Tools/APIs** (Kite, Yahoo, RSS) fetch data.
  - The **orchestration layer** sequences the stages and checkpoints each one.
  - The **quant engine** is deterministic code with no model in it.
- **Paper trading** [IMPL+TESTED, DEMO]:
  - Four ₹5 Cr books, filled at live Kite prices with itemised Indian costs.
  - Before-cost and after-cost P&L.
  - An audit-trail ledger.
  - Epochs: an archive plus a fingerprint record of each one.
- **Intraday research** [IMPL+TESTED]: 4 predeclared hypotheses on 4 years of Kite 5-minute bars. **0 passed after costs.** The best edge is ~0.6 bp per ₹ traded against ~4.8 bp of cost.
- **Security and auth** [IMPL+TESTED, DEMO]: email codes through Supabase and Brevo, ES256 tokens verified through JWKS, an admin-only operator, CSP and rate limits, and a path-traversal fix.

### 1.4 Verified numbers usable on screen (cite on screen as "as of 27 Nov 2026")

| Fact | Value | Source |
|---|---|---|
| Pairs scanned → cointegrated → tested → passed | 2,211 → 183 → 20 → 1 | `data_cache/live/dashboard.json` |
| Validated pair | KOTAKBANK/PNB: OOS Sharpe 1.26, max DD 6.6%, 17.2%/yr, PF 1.98 | same |
| Sleeve portfolio | train Sharpe 0.96 → OOS −0.41 (fails) | same |
| Intraday | 0/4 pass; edge −0.11 / +0.43 / +0.59 / −0.55 bp vs 4.77 bp cost | `docs/backtest_reports/intraday_oos_20261127_114459.json` |
| Paper epoch 1 | 231 orders, live Kite fills, archived (sha256 8b4c508c…) | archive manifest |
| Tests | 969 passing | pytest, 27 Nov |

**Never claim:**
- profitability or returns of the live system;
- FinBERT running live;
- an orchestrator or quant-narrator agent in the live run;
- live orders.

### 1.5 What can genuinely be filmed
- Live market screens (weekday, 09:15–15:30, Kite connected).
- Search and chart.
- Quant Signals funnel.
- Fundamentals AI narrative streaming with citations (`/fundamentals/TCS`).
- Paper Trading showcase view.
- Settings / sign-in by email code.
- A full multi-agent analysis run in the **terminal** (`POST /api/analyze`). There is no UI button for it, so either film the progress log in a terminal or add a button first.

---

## 2. Creative concept

**Central idea.** Every trading system makes the same promise, a number. ARTHA's story is about one decision: **a number has to earn its way through a gate before anyone acts on it.** The film keeps returning to that gate: the brass gauge of a market clock, the out-of-sample split, the citation check, the 15:20 square-off.

**Thematic threads:**
- **Time:** the market clock, 09:15 open, 15:30 close, 504 sessions.
- **Uncertainty:** noise, false positives, 183 pairs.
- **Precision:** basis points, costs.
- **Restraint:** the system that says no.

**Visual identity.** ARTHA's own palette:
- deep umber-black `#17130b`
- brass `#e8c086`
- muted teal `#a2d0c0` for "passes"
- soft coral `#ffb4ab` for "fails"

Typography: Libre Caslon Text for titles, Jost for labels, IBM Plex Mono for numbers. Most light comes from screens, in low-key shadows.

**Emotional arc:** intrigue (a confident number) → doubt (it was luck) → method (how ARTHA tests) → watching it work → the surprise (it says no, and that's the point) → quiet confidence.

---

## 3. Sequence overview (≈ 4:15)

| Time | Act | Purpose |
|---|---|---|
| 0:00–0:25 | Cold open | A confident number appears, then dissolves into noise |
| 0:25–0:55 | The problem | Why AI trading claims can't be trusted, and ARTHA's origin |
| 0:55–1:35 | The idea | Code computes, AI explains, the gate decides |
| 1:35–2:00 | The models | Tiers and roles, and why |
| 2:00–3:30 | The walkthrough | Live data, the funnel, cited narrative, paper books |
| 3:30–4:05 | The difference | Saying no: intraday results, costs, restatement |
| 4:05–4:15 | Close | Back to the gate |

---

## 4. Storyboard

Asset tags:
- **REC** screen recording
- **SS** screenshot
- **MG** motion graphic (to create)
- **TERM** terminal capture

| # | Time | On screen | Camera / animation | Asset | On-screen text | Transition | Sound | VO line (ref) |
|---|---|---|---|---|---|---|---|---|
| 1 | 0:00 | Black. A single brass digit counter ticks up: `+38.4%` | Slow push-in | MG | none | none | Low drone, a soft clock tick | V1 |
| 2 | 0:06 | The number glows, then fractures into a scatter of random-walk lines | Particles drift | MG | none | Match dissolve | Tick stops; a breath of silence | V2 |
| 3 | 0:13 | 2,211 faint lines; a few brighten | Slow pull-back | MG (driven by real pair count) | `2,211` | Cut | Low pulse begins | V3 |
| 4 | 0:20 | Title: **ARTHA** in Caslon, brass on umber | Hold 2 s | MG | ARTHA | Fade | Single piano note | none |
| 5 | 0:25 | Old error log: `RateLimitError … llama-3.3-70b` scrolling | Macro, shallow-focus feel | TERM/SS (from spec quote) | `20 of 20 runs failed` | Cut | Glitch tick | V4 |
| 6 | 0:34 | Diagram: four agents, each passing a growing transcript; a token bar fills to red | Animated left → right | MG | none | Wipe | Rising tension | V5 |
| 7 | 0:44 | An AI chat bubble asserting a stock "will rise 12%" with no source | Slow zoom; the text blurs | MG (generic, clearly illustrative) | `Source?` | Smash to black | Drop to silence | V6 |
| 8 | 0:55 | Three-part flow: **Code computes → Facts stored → AI explains**; the gate appears between | Builds piece by piece | MG | Three short labels | Morph | Score resumes, warmer | V7 |
| 9 | 1:08 | Timeline bar: 3 years train │ 504 sessions test; a brass gate slides into the split | Horizontal track | MG | `504 sessions it never saw` | Cut | Mechanical latch SFX | V8 |
| 10 | 1:20 | Gate criteria appear one at a time | Typewriter, mono | MG | `Sharpe ≥ 1 · Drawdown ≤ 25%` | Cut | Soft ticks | V9 |
| 11 | 1:28 | Fact Store: facts as small cards; an agent picks only three | Top-down | MG | none | Dissolve | none | V10 |
| 12 | 1:35 | Model tier ladder: Cheap (Gemini Flash / gpt-oss-20b), Mid, Deep (gpt-oss-120b), with arrows to agents | Clean build | MG | Model names, small | Cut | none | V11 |
| 13 | 1:48 | A 429 error hits the Groq node; the request reroutes to Gemini | Animated reroute | MG | `429 → failover` | Cut | Click + whoosh | V12 |
| 14 | 2:00 | Home screen, live gainers, losers, breadth; the ticker scrolls | Slow push on the movers cards | REC (weekday, Kite) | `Live · NSE` | Match cut from the ticker | Score lifts | V13 |
| 15 | 2:10 | Search: type `ZOMATO` → result `ETERNAL · formerly ZOMATO` | Close-up on the input | REC | none | Cut | Key taps | V14 |
| 16 | 2:17 | Candlestick chart, intraday | Gentle scale-in | REC | none | Cut | none | V14 |
| 17 | 2:22 | Quant Signals: the pairs funnel 2,211 → 183 → 20 → 1 | Number-by-number highlight | REC + MG overlay | Funnel numbers | Cut | A tick per stage | V15 |
| 18 | 2:36 | KOTAKBANK/PNB row: Sharpe 1.26, DD 6.6% | Macro on the row | REC/SS | `as of 27 Nov 2026` | Cut | Single chime | V16 |
| 19 | 2:44 | Fundamentals (TCS): AI narrative streams in, citation tags flash | Follow the streaming text | REC (owner key or BYOK) | none | Cut | Soft typing texture | V17 |
| 20 | 2:56 | Split: on the left a narrative sentence, on the right the fact it cites (ID ↔ row) | Line connects them | REC + MG | `Every number → a fact` | Cut | none | V18 |
| 21 | 3:04 | TERM: `POST /api/analyze` progress stages 1→2→3, ending "citation gate passed" (or the fallback line) | Scroll | TERM (real run) | none | Cut | Pulses per stage | V19 |
| 22 | 3:14 | Paper Trading: epoch banner, validated books "flat = no validated signal active" | Push in | REC | none | Cut | none | V20 |
| 23 | 3:22 | Open experiments: before-cost vs after-cost, the cost of each order | Pan across the stats | REC | none | Cut | Tick | V20 |
| 24 | 3:30 | Cost panel: four bars, edge vs the full cost bar | Bars grow, then the cost bar dwarfs them | REC + MG emphasis | `~0.6 bp edge · ~4.8 bp cost` | Cut | Score thins | V21 |
| 25 | 3:42 | `0 / 4 passed` alone on black | Hold | MG | `0 / 4` | Silence | Full drop | V22 |
| 26 | 3:48 | Restatement note and archive fingerprint | Macro | SS | `Archived · sha256` | Cut | Low hum returns | V23 |
| 27 | 3:56 | Brass gate closes; behind it, one teal line (the pair) passes through | Slow | MG | none | Fade | Score resolves | V24 |
| 28 | 4:05 | ARTHA wordmark; small line beneath | Hold 6 s | MG | *Simulated trading only. Not investment advice.* | Fade out | Last note | V25 |

---

## 5. Voiceover script (≈ 520 words ≈ 3:45 spoken, leaving music room)

**V1.** Every trading system eventually shows you a number.
**V2.** The question is whether it means anything, or whether it's luck dressed up as insight.
**V3.** Test two thousand ideas and some of them will look brilliant by accident.

**V4.** ARTHA started as an AI research assistant that never finished a single job. Twenty runs, twenty failures, all hitting the same rate limit.
**V5.** One large model did everything, and every agent passed its full transcript to the next until the budget ran out.
**V6.** The bigger flaw wasn't technical. When an AI writes the number, who checks it?

**V7.** So we rebuilt it around one rule. Code computes every number. Those numbers are stored as facts. AI is only allowed to explain facts that already exist.
**V8.** And before anything counts as a signal, it faces a gate: two full years of market data the strategy has never seen.
**V9.** It has to beat a Sharpe ratio of one after a risk-free return, without falling more than twenty-five percent. Most ideas don't make it.
**V10.** Each agent sees only the handful of facts it needs, never a growing pile of everything said before.

**V11.** Models are matched to the job. Fast, inexpensive ones like Gemini Flash write row-by-row explanations. A larger open-weight model, gpt-oss-120b on Groq, writes the final report, once.
**V12.** If a provider is rate-limited, the request moves to another provider instead of failing.

**V13.** Here's the live system, on National Stock Exchange data through Zerodha's Kite.
**V14.** Search knows a company's history. Type Zomato and it finds Eternal, the company's new name.
**V15.** Behind the signals page, ARTHA scanned 2,211 stock pairs. 183 moved together in the training years. Twenty were tested on unseen data.
**V16.** One passed: Kotak Mahindra Bank and Punjab National Bank, with a Sharpe of 1.26 and a worst drawdown under seven percent.
**V17.** Ask about a company's fundamentals, and an agent writes a plain-English reading of the statements…
**V18.** …where every figure points back to the row it came from.
**V19.** A full analysis runs in stages, and each stage saves its work. Before the final report is released, a citation check makes sure it invented nothing.
**V20.** Then ARTHA paper-trades at live prices, charging what real trades would cost: tax, fees, slippage. The validated books are flat today, because nothing else has earned a place in them.

**V21.** We also tested four intraday strategies on four years of five-minute bars. The best pattern earns about half a basis point per rupee traded. Trading that rupee costs nearly five.
**V22.** None passed.
**V23.** When we found a bug in our own paper engine, we fixed it, archived the record untouched, and restarted every book, the losing ones included.

**V24.** Most systems are built to say yes. ARTHA was built to say no, so that the rare yes means something.
**V25.** *(silence over the wordmark)*

---

## 6. Application demonstration plan (capture list)

**Setup (a weekday, 09:30–15:00 IST, for live screens):**
1. `uvicorn app.main:app --port 8000`
2. `cd frontend && npx vite`
3. `caffeinate -d`
4. Sign in, then Settings → Broker → Connect Kite.
5. Browser at 1920×1080, zoom 110%, dark theme. Hide the bookmarks bar and use a clean profile.
6. Make sure the Gemini/Groq keys have quota (the narrative and analysis use about 6–10 LLM calls).

**Capture sequence:**

| # | Screen | Action | Focus | Length |
|---|---|---|---|---|
| D1 | `/home` | Wait for the movers to load; hover a gainer | Movers cards, breadth bar, ticker | 15 s |
| D2 | Search | Press `/`, type `zomato` slowly, select ETERNAL | Dropdown "formerly ZOMATO" | 10 s |
| D3 | `/dashboard/ETERNAL` | Switch 1d → 5m, toggle one overlay | Candles | 10 s |
| D4 | `/signals` | Scroll to the pairs funnel and the validated pair row | Numbers | 20 s |
| D5 | `/fundamentals/TCS` | Load; let the narrative stream fully | Streaming text and citation tags | 25 s (record 60 s, speed up the middle) |
| D6 | Terminal | `curl -X POST localhost:8000/api/analyze -d '{"symbol":"TCS"}'`, then poll `/api/analyze/{id}/stream` | Stage lines | Real run ≈ 1–3 min, edited to 10 s |
| D7 | `/paper-trading` | Show the banner and validated books; click "Show experiments"; pan to the cost panel | Before/after costs, cost bars | 30 s |
| D8 | `docs/paper_restatements/2026-11-27.md` or the archive PDF | Scroll to the sha256 and the table | Hash | 6 s |
| D9 | `/auth` (signed out) | Switch to Email code; show the 8-digit field (no real code shown) | Auth UX | optional |

**Stills:**
- Architecture spec excerpt with the rate-limit log
- `intraday_oos_*.json` (optional)

---

## 7. Visual and audio direction
- **Grade:** lifted blacks at about 5%, warm shadows, brass highlights. Treat UI recordings with a subtle vignette only; keep them sharp and readable.
- **Type:** Caslon for titles (sparingly), Plex Mono for all numbers, Jost for labels. On-screen text ≤ 6 words per card.
- **Motion:** slow push-ins (5–8% over a shot), match cuts (ticker → particle lines; gate graphic → OOS split), one speed ramp on the streaming narrative.
- **Score:**
  - Act 1: drone and clock tick.
  - Act 2: pulse at 60–70 bpm.
  - Act 3: warmer piano and strings with a light rhythmic bed.
  - Drop to silence at shot 25.
  - Resolve on shot 27.
- **SFX:** a mechanical latch (gate), soft UI ticks, a low hit on "0 / 4".
- **Voice:** calm, mid-pitch, unhurried, about 140 wpm. Duck the music −12 dB under voice.
- **Rhythm:** average shot 6–9 s in the walkthrough, longer (10–13 s) for the method graphics.

---

## 8. Asset checklist

| Asset | Exists? | How |
|---|---|---|
| Live UI recordings D1–D7 | ✗ capture | Weekday session, OBS / QuickTime |
| Terminal analysis run D6 | ✗ capture | Real run; keep the true output, even the fallback line |
| Restatement doc / archive PDF | ✓ | `docs/paper_restatements/`, `docs/showcase/` |
| Funnel and pair numbers | ✓ | `dashboard.json`, recompute the day before filming |
| Intraday cost numbers | ✓ | report JSON |
| Rate-limit log excerpt | ✓ (quoted in spec) | `docs/ARTHA_ARCHITECTURE.md` §1.1; the original job logs aren't in the repo, so show the spec quote, labelled |
| ARTHA wordmark | partial | App header text; set in Caslon |
| Motion graphics shots 1–3, 6–13, 20, 24–28 | ✗ create | Keynote/Figma + After Effects or Motion; numbers driven by real values |
| Music bed | ✗ license | Royalty-free cinematic (e.g. Artlist / Epidemic / YouTube Audio Library) |
| SFX (latch, ticks, hits) | ✗ | Freesound (CC0), Zapsplat |
| Voiceover | ✗ record | Team member with a USB mic, or a licensed TTS voice |

---

## 9. Production workflow
1. **Lock the script** (this doc). Read it aloud with a timer and target 3:45 of voice.
2. **Record the VO first** (Audacity or GarageBand; −3 dB peak, de-noise). It sets the cut.
3. **Capture the screens** (OBS at 1080p60). Do two takes per shot, with no cursor jitter (move the mouse slowly or use a cursor highlighter).
4. **Motion graphics:** Keynote "Magic Move" is fast and accessible, or After Effects / Apple Motion. Export ProRes or high-bitrate MP4.
5. **Edit** in DaVinci Resolve (free): VO track, then picture, then music, then SFX. Grade in Resolve.
6. **Mix:** dialogue −14 LUFS integrated, music ducked; final at −14 LUFS for online.
7. **Review against the accuracy checklist below**, then export at 1080p H.264.

---

## 10. Gaps, uncertainties and risks
- **FinBERT isn't installed.** Live sentiment is VADER-only (`method: vader_only`). Either install `requirements-ml.txt` before filming and re-verify, or keep the narration as written, which doesn't claim FinBERT.
- **There's no UI button for the full multi-agent analysis.** Film it in the terminal (D6) or add a small "Generate AI report" button first.
- **Live screens need a weekday session and a Kite login.** On weekends, movers and quotes show delayed or closed-market data.
- **LLM quota:** Gemini Flash's free tier is about 20 requests a day. Film D5 and D6 early, ideally with a BYOK key.
- **Today's numbers move:** pair metrics are recomputed every close (1.31 on 26 Nov, 1.26 on 27 Nov). Recompute and update V16 and shots 17–18 on filming day, and caption them "as of <date>".
- **The writer may fall back.** If the citation gate rejects the writer output, the real run shows the fallback. Narrate it honestly ("…and if it can't prove a claim, it publishes only the facts").
- **Paper P&L will be red or flat on any given day.** Don't show a P&L as a result. The story is the gate.
- **Model names:** `gemini-3.6-flash`, `gpt-oss-20b` and `gpt-oss-120b` are the configured defaults; there are no overrides in `.env`. Which model answered a given call depends on failover, so the narration names roles, not guarantees.
- **The original 20 failure logs aren't in the repo.** The rate-limit evidence comes only from the architecture spec's quote. Label it as such.

### Accuracy checklist (tick before export)
- [ ] No return or profit claims for the live system
- [ ] "Validated" used only for KOTAKBANK/PNB
- [ ] Numbers dated "as of …"
- [ ] No FinBERT claim unless reinstalled and verified
- [ ] No orchestrator / quant-narrator agent shown as live
- [ ] Every UI shot is a real recording
- [ ] The illustrative chat bubble (shot 7) is clearly generic
- [ ] Disclaimer on the final card
