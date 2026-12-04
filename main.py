#!/usr/bin/env python3
"""Undervisited Radar — make.fun bounty entry.

Reads one Roblox game snapshot JSON and writes {"ranked": [...]} with at most
10 game ids most likely to pass 100,000 visits within 30 days after the
snapshot. Only games already in the snapshot with visits < 25,000 are
eligible; an empty list is written when the snapshot looks like a
no-breakout week.

Usage (grader):  python3 main.py            # reads /input/<id>.in, writes /output/<id>.out
Local testing:   python3 main.py in.json out.json

Python 3.13, standard library only, no network, fully deterministic.
Rebuilt under recording 01a2412f-e551-73c8-aa25-6915e0bf6662 (2026-12-04):
the model in model.json was refit from the 12 public practice snapshots
in this session and re-exported.
"""

import json
import math
import os
import struct
import sys

MAX_PICKS = 10
VISIT_CAP = 25000
BREAKOUT_TARGET = 100000
HORIZON_DAYS = 30
PROB_THRESHOLD = 0.08
# Platform-drift rule for no-breakout weeks: when the whole platform is
# drifting down (and the established games are too), nothing breaks out.
# Fitted on the 12 practice snapshots: no-breakout weeks had platform
# growth -0.018..+0.061 and established-game growth -0.119..-0.037, while
# every breakout week had platform growth >= +0.088.
EMPTY_PLAT_GROWTH = 0.075
EMPTY_EST_GROWTH = 0.0


def _f32(x):
    """Cast to float32, matching how the sklearn trees were evaluated."""
    return struct.unpack("f", struct.pack("f", x))[0]


def _median(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(vals[mid])
    return (vals[mid - 1] + vals[mid]) / 2.0


def _log1p_ratio(a, b):
    return math.log(a + 1.0) - math.log(b + 1.0)


def features(game):
    """19 features, in the same order the exported model was trained on."""
    d = [float(v) for v in game.get("daily_visits") or []]
    n = len(d)
    if n == 0:
        d = [0.0]
        n = 1
    half = n // 2 if n >= 2 else 1
    nz = [v for v in d if v > 0]

    med7 = _median(d[-7:])
    m1 = _median(d[:half])
    m2 = _median(d[half:])
    mslope = _log1p_ratio(m2, m1) / 7.0

    d2 = d[:-2] if n > 2 else d
    half2 = len(d2) // 2 if len(d2) >= 2 else 1
    m1b = _median(d2[:half2])
    m2b = _median(d2[half2:])
    mslope2 = _log1p_ratio(m2b, m1b) / 7.0

    diffs = [d[i + 1] - d[i] for i in range(n - 1)]
    mono = (sum(1 for x in diffs if x > 0) / len(diffs)) if diffs else 0.0

    if len(nz) > 2:
        mean_nz = sum(nz) / len(nz)
        var_nz = sum((v - mean_nz) ** 2 for v in nz) / len(nz)
        cv = math.sqrt(var_nz) / mean_nz if mean_nz else 0.0
    else:
        cv = 0.0

    visits = float(game.get("visits", 0))
    favorites = float(game.get("favorites", 0))
    fav_rate = favorites / visits if visits > 0 else 0.0
    session = float(game.get("avg_session_min", 0.0))

    need = (BREAKOUT_TARGET - visits) / float(HORIZON_DAYS)
    need_ratio = med7 / need if need > 0 else med7

    base = _median(d[:-2]) if n > 2 else _median(d)
    spike = max(d[-2:]) / base if base > 0 else 0.0

    mid = _median(d[half:half + 5])
    last3 = _median(d[-3:])
    last1 = d[-1]

    # Log-linear slope of daily visits over the days with visits > 0.
    xs = [i for i, v in enumerate(d) if v > 0]
    lslope = 0.0
    if len(xs) >= 4:
        ys = [math.log(d[i]) for i in xs]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        den = sum((x - mx) ** 2 for x in xs)
        if den:
            lslope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den

    first_nz = next((i for i, v in enumerate(d) if v > 0), n)
    age = float(game.get("days_since_release", 1) or 1)

    return [
        math.log10(med7 + 1.0),
        mslope,
        mslope2,
        mono,
        cv,
        fav_rate,
        session,
        math.log10(max(0.01, need_ratio)),
        math.log10(max(0.1, spike)),
        math.log10(age),
        len(nz) / 14.0,
        math.log10(mid + 1.0),
        math.log10(last3 + 1.0),
        math.log10(last1 + 1.0),
        lslope,
        visits / float(VISIT_CAP),
        float(first_nz),
        math.log10(m2 + 1.0),
        math.log10(m1 + 1.0),
    ]


class Model:
    """Gradient-boosted trees exported to JSON; pure-stdlib inference."""

    def __init__(self, path):
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        self.init = float(data["init"])
        self.lr = float(data["lr"])
        self.trees = data["trees"]

    def probability(self, feat):
        raw = self.init
        for tree in self.trees:
            i = 0
            while True:
                left, right, fi, thr, val = tree[i]
                if left == -1:
                    raw += self.lr * val
                    break
                # The sklearn trees compare in float32.
                i = left if _f32(feat[fi]) <= _f32(thr) else right
        if raw >= 0:
            return 1.0 / (1.0 + math.exp(-raw))
        e = math.exp(raw)
        return e / (1.0 + e)


def platform_growth(snapshot):
    """(all-games growth, established-games growth) between the two halves
    of the 14-day window. Established = already >= 25,000 visits."""
    games = snapshot.get("games") or []
    if not games:
        return 0.0, 0.0
    width = 0
    for g in games:
        width = max(width, len(g.get("daily_visits") or []))
    if width == 0:
        return 0.0, 0.0
    half = 7 if width >= 14 else max(1, width // 2)

    def totals(subset):
        first = 0.0
        second = 0.0
        for g in subset:
            d = g.get("daily_visits") or []
            for i, v in enumerate(d):
                if i < half:
                    first += v
                else:
                    second += v
        return first, second

    f_all, s_all = totals(games)
    plat = (s_all - f_all) / f_all if f_all else 0.0
    est = [g for g in games if float(g.get("visits", 0)) >= VISIT_CAP]
    f_est, s_est = totals(est)
    est_growth = (s_est - f_est) / f_est if f_est else 0.0
    return plat, est_growth


def rank(snapshot, model):
    games = snapshot.get("games") or []
    eligible = []
    for g in games:
        try:
            if float(g.get("visits", 0)) >= VISIT_CAP:
                continue
            gid = g["id"]
        except (KeyError, TypeError, ValueError):
            continue
        eligible.append(g)
    if not eligible:
        return []

    plat, est_growth = platform_growth(snapshot)
    if plat < EMPTY_PLAT_GROWTH and est_growth < EMPTY_EST_GROWTH:
        return []

    scored = []
    for g in eligible:
        try:
            p = model.probability(features(g))
        except (KeyError, TypeError, ValueError):
            p = 0.0
        scored.append((p, str(g["id"])))
    # Highest probability first; game id breaks ties deterministically.
    scored.sort(key=lambda item: (-item[0], item[1]))

    picks = [gid for p, gid in scored[:MAX_PICKS] if p >= PROB_THRESHOLD]
    if not picks:
        picks = [scored[0][1]]
    return picks


def find_io():
    """Return (input_path, output_path) for grader, argv, or stdio mode."""
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    if len(sys.argv) == 2:
        return sys.argv[1], None
    in_dir = "/input"
    out_dir = "/output"
    if os.path.isdir(in_dir):
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if names:
            stem = names[0][:-3]
            os.makedirs(out_dir, exist_ok=True)
            return os.path.join(in_dir, names[0]), os.path.join(out_dir, stem + ".out")
    return None, None


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    model = Model(os.path.join(here, "model.json"))
    in_path, out_path = find_io()
    if in_path is None:
        snapshot = json.load(sys.stdin)
        result = {"ranked": rank(snapshot, model)}
        sys.stdout.write(json.dumps(result, separators=(",", ":")) + "\n")
        return
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    result = {"ranked": rank(snapshot, model)}
    text = json.dumps(result, separators=(",", ":")) + "\n"
    if out_path is None:
        sys.stdout.write(text)
    else:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
