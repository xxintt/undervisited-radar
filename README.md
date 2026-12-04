# Undervisited Radar v2

Entry for make.fun's **Undervisited Radar: Rank the Next Roblox Breakout**
bounty ($500 USDC). The program reads one Roblox game snapshot and ranks
the games under 25,000 visits most likely to pass 100,000 visits within
30 days. Output: at most 10 game ids, most likely first — or an empty list
on a week where nothing breaks out.

## How it works

- **Model:** a blend of two gradient-boosted models on the same 30
  features (250 trees each, depth 3): 0.7 × regressor on log10 of each
  game's total visits 30 days after the snapshot (the practice
  snapshots publish every game's exact 30-day outcome, so the
  regression target is exact), giving P(total ≥ 100,000) =
  Φ((μ − 5) / σ), σ from the training residuals; plus 0.3 × classifier
  on breakout (0/1), which steadies the quiet weeks.
- **Features (30):** median levels and log-linear growth slopes of the
  14 daily counts, monotonicity, variability, favorites rate, session
  length, the visits still needed, spike size, age, plus v2 additions:
  a 30-day projection of the damped log-linear trend, recent-vs-earlier
  growth, first/second-half ratio, spike decay, a retention proxy
  (favorites rate × session length), time since first nonzero day,
  growth stability, and recent volume relative to need.
- **Week type:** estimated from platform-wide drift (whole-platform and
  established-game growth between the two halves of the window). A week
  whose platform drifts down and whose established games shrink is a
  no-breakout week and gets an empty list.
- **Ranking:** top 10 games by probability (p ≥ 0.08, else the single top
  game). Choosing the list length by expected score was evaluated in
  leave-one-snapshot-out validation and rejected: breakout counts are
  systematically underestimated (many breakouts are unforeseeable from
  the snapshot), so the "optimal" length comes out too short on viral
  weeks (LOSO 0.39–0.47 vs 0.72 for the fixed top-10).

## Validation

Leave-one-snapshot-out on the 12 public practice snapshots (honest,
out-of-fold): **mean score 0.729, 11/12 above the 0.4 bar** (v1 scored
0.624). All three no-breakout weeks are correctly answered with an empty
list. Local checker: 13/13 public examples pass.

## Files

- `main.py` — the program (Python 3.13, standard library only,
  deterministic, no network; reads `/input/<id>.in`, writes
  `/output/<id>.out`)
- `model.json` — the fitted trees (250 + 250 gradient-boosted trees,
  ~268 KB)
- `README.md`, `LICENSE` (MIT)

## Run

```sh
python3 main.py snapshot.json answer.json
```
