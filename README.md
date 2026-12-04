# Undervisited Radar

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox Breakout" ($500 USDC).

`main.py` (Python 3.13, standard library only) reads one Roblox game
snapshot from `/input/<id>.in` and writes a ranked list of at most 10 game
ids to `/output/<id>.out`: the eligible games (under 25,000 visits) most
likely to pass 100,000 visits within the 30 days after the snapshot.
It also accepts `main.py <input> <output>` for local testing, and
stdin/stdout as a fallback. No network, no randomness, fully deterministic
(two runs produce identical bytes); ~0.14 s on the largest practice
snapshot (337 games), far under the 2 s cap.

Rebuilt under recording 01a2412f-e551-73c8-aa25-6915e0bf6662 (2026-12-04):
`model.json` was refit from the 12 public practice snapshots in the
recorded session and re-exported, and `main.py` was rewritten there.

## Method

Each eligible game is scored by a gradient-boosted tree model
(`sklearn.GradientBoostingClassifier`, 250 trees, depth 3, trained on the
12 public practice snapshots — 2,325 eligible games, 68 breakouts) whose
trees were exported to `model.json` (a text data file of fitted weights,
explicitly allowed by the rules) and evaluated by a pure-stdlib
implementation in `main.py`, including float32 comparison semantics so the
scores reproduce the trained model exactly.

Per-game features (19): log median of the last 7 days' visits, median
growth slope between the two halves of the 14-day window (also computed
excluding the last 2 days, so a one-day spike cannot fake momentum),
monotonicity (fraction of day-to-day increases), variability, favorites
rate, session length, how close recent daily visits are to the daily rate
needed to reach 100,000, spike ratio, age, fraction of days with visits,
mid-window / last-3-day / last-day levels, log-linear growth slope over
all positive days, visits as a fraction of the 25,000 cap, days since the
first nonzero day, and the two half-window medians.

List-length rules, fitted on the practice snapshots:

- **Empty-list weeks:** if platform-wide daily visits grew less than 7.5%
  between the two halves of the window *and* established games (>= 25,000
  visits) shrank, output `[]`. In the practice set this emptied all three
  no-breakout weeks and none of the nine breakout weeks (no-breakout
  platform growth -0.018..+0.061 vs >= +0.088 for breakout weeks). An empty
  list scores 1 in a no-breakout week and 0 otherwise, so this rule is
  worth up to 10 of the 100 hidden points.
- **Threshold:** only games with model probability >= 0.08 are listed
  (up to 10); if none clears it, the single top-ranked game is listed,
  because in a breakout week a wrong single pick and an empty list both
  score 0, while a right one scores.

## Local results (official kit checker, all 13 public examples pass)

| example | score | bar | | example | score | bar |
|---|---|---|---|---|---|---|
| ex1 | 1.0000 | 1.0 pass | | p07 | 1.0000 | 0.4 pass |
| p01 | 0.5585 | 0.4 pass | | p08 | 1.0000 | 0.4 pass |
| p02 | 1.0000 | 0.4 pass | | p09 | 1.0000 | 0.4 pass |
| p03 | 0.6448 | 0.4 pass | | p10 | 1.0000 | 0.4 pass |
| p04 | 0.8105 | 0.4 pass | | p11 | 1.0000 | 0.4 pass |
| p05 | 1.0000 | 0.4 pass | | p12 | 1.0000 | 0.4 pass |
| p06 | 0.8551 | 0.4 pass | | | | |

That is 100/100 dev points — but those are in-sample (the final model was
trained on all 12 practice snapshots). The honest out-of-sample estimate
is leave-one-snapshot-out: mean checker score 0.627, 11/12 practice
snapshots passing the 0.4 bar, plus ex1. On the hidden set (17 tests:
15 breakout weeks at bars 0.2/0.4/0.6, 2 no-breakout weeks) that implies
roughly 25–40 of 100 points, with the no-breakout rule carrying the most
certain points.

## Files

- `main.py` — the entry (stdlib only).
- `model.json` — exported gradient-boosted trees (132 KB).
- `LICENSE` — MIT, Copyright 2026 xxintt.
