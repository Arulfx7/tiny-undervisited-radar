# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Arulfx7/tiny-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Arulfx7/tiny-undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
($500, 15 paid places, entries close Mon 7 Dec 2026 03:00 WIB).

## What it is

`main.py` (pure Python 3 standard library, no network, deterministic)
reads one snapshot from `/input/<id>.in` and writes `{"ranked": [...]}` to
`/output/<id>.out`: at most 10 eligible games (under 25,000 total visits)
it expects to pass 100,000 visits within the 30 days after the snapshot,
likeliest first. Locally it also accepts `python3 main.py <input> <output>`.

Important correction to the bounty listing's framing: the kit's rules state
the hidden snapshots are **simulated by make.fun, not recorded from
Roblox**, and that names, creators, ids and dates are drawn at random and
carry no signal. So this entry does **not** rank real Roblox games from
live player counts — no such data exists for the hidden tests. It is a
forecaster fitted on the kit's 12 public practice snapshots, whose
breakouts and 30-day outcomes are known.

## Method

1. **Spike-robust features.** Daily counts are despiked (a day over 3x
   the median of its ±2-day neighbours is replaced by that median —
   one-day spikes fade within days), the recent level is the median of
   the last 5 non-zero days, and growth is the log-linear slope of the
   despiked series plus a median-based slope.
2. **Logistic model** (20 features, weights fitted on all 12 practice
   snapshots, L2 λ=2.0; coefficients are hard-coded in `main.py`).
   Staying power enters through favorites share and session length
   interacted with slope; new launches (≤5 days of history) get their
   own level/slope terms; games 60+ days old are penalised (0 of 749
   such practice games broke out).
3. **Week-type gate.** The drift of established games (≥25,000 visits:
   last-3-days over first-3-days total daily visits) separates the
   week kinds — practice no-breakout weeks drift 0.85–0.88, every
   breakout week 0.98+. Below 0.93 the answer is the empty list
   (the only way to score on a nothing-broke-out week).
4. **List length follows the drift:** 3 picks below 1.0 (quiet weeks
   have 2–4 breakouts; extra picks dilute the score), 6 below 1.2,
   10 in viral weeks.

## Verification (run 2026-12-04, kit's own pack checker)

| case | type | score | bar 0.4 | picks |
|------|------|-------|---------|-------|
| ex1 | sponsor example | 1.0000 | pass | 1 |
| p01 | quiet | 0.0000 | fail | 3 |
| p02 | quiet | 0.3026 | fail | 6 |
| p03 | quiet | 0.7654 | pass | 3 |
| p04 | normal | 0.6013 | pass | 6 |
| p05 | normal | 0.4935 | pass | 6 |
| p06 | normal | 0.5356 | pass | 6 |
| p07 | viral | 0.5216 | pass | 10 |
| p08 | viral | 0.8669 | pass | 10 |
| p09 | viral | 0.7097 | pass | 10 |
| p10 | nothing broke out | 1.0000 | pass | 0 |
| p11 | nothing broke out | 1.0000 | pass | 0 |
| p12 | nothing broke out | 1.0000 | pass | 0 |

**Dev total: 84 / 100 points** (11 of 13 cases at the 0.4 bar).
Leave-one-case-out estimate before fitting on all 12: mean DCG 0.636,
10/12 pass at 0.4 — so the headline number is mildly optimistic and
the honest hidden expectation is lower, especially on quiet weeks
(p01 scores 0: both its breakouts are hard cases — a near-cap slow
grower and a 3-day-old launch whose daily counts were falling).

Runtime ~50–75 ms per case (cap 2,000 ms); output is byte-identical
across repeated runs (verified by diff).

## Honest odds

~2,767 entries for 15 paid places. The hidden set has 17 tests (15
breakout weeks at bars 0.2/0.4/0.6, 2 no-breakout weeks). This entry
should reliably take the 2 no-breakout tests (5 points each) and pass
a share of the breakout weeks; whether that lands in the top 15
depends on how strong the rest of the field is, which is unknowable
from here. It is a genuine forecasting entry, not a lottery ticket —
but it is still a long shot for 1st place ($151).

## Files

- `main.py` — the entry (entrypoint at the repo root)
- `LICENSE` — MIT
- `README.md` — this file
