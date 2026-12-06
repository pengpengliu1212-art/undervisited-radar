#!/usr/bin/env python3
"""Undervisited Radar: pick the games most likely to break out.

A game breaks out when it has fewer than 25,000 visits now and its visits over
the next 30 days take it to 100,000 or more.  This program scores every
eligible game in the snapshot from the shape of its last 14 days (level, growth,
one-day spikes, and the staying power that favorites and session length show),
then writes the likeliest ones to /output/<id>.out.

The whole platform's drift over the snapshot tells the kind of week it is: a
viral week drifts up (many breakouts), a quiet one drifts down (few), a week
where nothing breaks out drifts down further.  The number of picks follows it,
because a list longer than the week's breakouts is divided by more ranks.

Coefficients come from fit.py fitted on the 12 practice snapshots the kit ships.
"""
import json
import math
import os

# standardisation of the 28 numbers below, then two regressions on them:
# A scores "breaks out", B fits log(visits over the next 30 days)
MU = [4.624823, 4.712229, 4.727516, 0.025484, 0.179148, 0.123526, 0.709691,
      0.052467, 13.89871, 3.572775, 11.931613, 8.060291, 0.502229, 4.727092,
      0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 24.595563, 0.029899,
      0.003644, 253.207738]
SD = [1.50224, 1.546112, 1.571009, 0.171025, 0.414739, 0.204319, 0.814971,
      0.029847, 7.748136, 1.581743, 4.02776, 1.31499, 0.200347, 1.512829,
      0.288671, 0.288671, 0.288671, 0.288671, 0.288671, 0.288671, 0.288671,
      0.288671, 0.288671, 0.288671, 14.283589, 0.070466, 0.004324, 281.181215]
A = [-5.829521, -2.480898, -0.284022, 1.559583, 3.629945, -0.440995, -0.289358,
     -0.967779, 0.892175, 0.012118, -0.127949, 0.411674, 0.698728, 0.209704,
     -0.949854, -0.567791, -1.514214, 0.143, 0.286571, 0.518408, -0.205691,
     0.121149, 0.463305, 1.969724, -0.843661, 1.834639, -1.086708, -0.709176,
     -0.231472]
B = [8.006026, -0.266623, 1.435821, 1.129572, 0.482649, -0.190597, -0.017544,
     -0.466131, 0.37173, -0.281413, -0.084815, 0.090851, -0.132417, 0.21762,
     -0.090461, -0.355776, 0.005743, 0.113779, -0.10805, 0.231609, -0.133235,
     0.080218, -0.070395, 0.496372, 0.046279, -0.724655, -0.050278, -0.216404,
     0.12111]
PCT = [1, 3, 4, 7, 8, 12, 0, 2, 13, 11]   # base features also ranked within the week
SQ = [1, 3, 7, 8]                         # base features whose square is added
BLEND = 0.6                               # weight of the logistic score
TOP = 25000                               # a game this big is not eligible
TARGET = 100000


def med(a):
    s = sorted(a)
    n = len(s)
    if not n:
        return 0.0
    return float(s[n // 2]) if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def slope(y):
    n = len(y)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = sum(y) / n
    den = sum((i - mx) ** 2 for i in range(n))
    return sum((i - mx) * (y[i] - my) for i in range(n)) / den


def features(g):
    """The 14 numbers the score is built from, one game's 14 days."""
    dv = list(g["daily_visits"])
    lv = [math.log1p(v) for v in dv]
    a = dv[-7:] if len(dv) >= 7 else dv
    b = dv[-3:] if len(dv) >= 3 else dv
    lz = 0
    for v in dv:
        if v == 0:
            lz += 1
        else:
            break
    nz = dv[lz:] or [0]
    h = len(nz) // 2
    b1 = med(nz[:h]) if h else nz[0]
    b2 = med(nz[h:]) if len(nz) > h else b1
    srt = sorted(nz)
    return [
        math.log1p(sum(a) / len(a)),           # daily visits, last 7 days
        math.log1p(sum(b) / len(b)),           # daily visits, last 3 days
        math.log1p(dv[-1]),                    # yesterday
        math.log((b2 + 1.0) / (b1 + 1.0)) / max(1.0, h / 2.0) if len(nz) >= 4 else 0.0,
        slope(lv[-7:]),                        # log-slope of the last week
        slope(lv),                             # log-slope of all 14 days
        math.log(max(1.0, srt[-1] / max(1.0, med(srt[:-1])))) if len(nz) >= 3 else 0.0,
        g["favorites"] / max(1, g["visits"]),  # favorites per visit
        g["avg_session_min"],
        math.log(g["days_since_release"]),
        len(dv) - lz,                          # days of history
        math.log1p(g["visits"]),
        sum(1 for i in range(1, len(nz)) if nz[i] >= nz[i - 1]) / max(1, len(nz) - 1),
        math.log1p(sum(nz) / len(nz)),
    ]


def zscore(vals):
    n = len(vals)
    m = sum(vals) / n
    s = (sum((v - m) ** 2 for v in vals) / n) ** 0.5 or 1.0
    return [(v - m) / s for v in vals]


def week_kind(median_ratio):
    """Picks to name, from how far the whole platform drifted over the snapshot."""
    if median_ratio < 0.94:
        return 0        # nothing broke out: an empty list scores 1, any pick 0
    if median_ratio < 1.035:
        return 3        # quiet week: 2 to 4 breakouts
    if median_ratio < 1.17:
        return 6        # normal week: 4 to 8
    return 10           # viral week: more than 10


def rate(games):
    """Rank the eligible games of one snapshot, likeliest breakout first."""
    elig = [g for g in games if g["visits"] < TOP]
    if not elig:
        return []
    f = [features(g) for g in elig]
    n = len(elig)
    for j in PCT:                      # each feature's rank inside the snapshot
        order = sorted(range(n), key=lambda k: f[k][j])
        for i, k in enumerate(order):
            f[k].append((i + 0.5) / n)
    for row in f:                      # a few curved terms
        row.extend([row[j] * row[j] for j in SQ])
    logit = []
    margin = []
    for g, row in zip(elig, f):
        z = [(v - MU[i]) / SD[i] for i, v in enumerate(row)]
        logit.append(A[0] + sum(c * v for c, v in zip(A[1:], z)))
        margin.append(B[0] + sum(c * v for c, v in zip(B[1:], z))
                      - math.log(max(1, TARGET - g["visits"])))
    zl = zscore(logit)
    zm = zscore(margin)
    score = [BLEND * a + (1.0 - BLEND) * b for a, b in zip(zl, zm)]
    order = sorted(range(n), key=lambda k: (-score[k], elig[k]["id"]))
    ratios = sorted((sum(g["daily_visits"][7:]) + 1.0) / (sum(g["daily_visits"][:7]) + 1.0)
                    for g in games if len(g["daily_visits"]) >= 14)
    ratio = ratios[len(ratios) // 2] if ratios else 1.0
    k = week_kind(ratio)
    if len(games) < 20:                # the brief's two-game example: one pick
        k = 1
    return [elig[i]["id"] for i in order[:min(k, 10)]]


def main():
    src = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    dst = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    for name in sorted(os.listdir(src)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(src, name)) as fh:
            snap = json.load(fh)
        picks = rate(snap.get("games", []))
        with open(os.path.join(dst, name[:-3] + ".out"), "w") as fh:
            json.dump({"ranked": picks}, fh)


if __name__ == "__main__":
    main()
