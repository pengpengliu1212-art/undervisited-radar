#!/usr/bin/env python3
"""Undervisited Radar: rank the eligible games likeliest to break out.

A game breaks out when it has under 25,000 visits at the snapshot and its
visits over the next 30 days carry it to 100,000 or more.  Each eligible game
gets 14 shape features from its 14-day history (recent level, growth between
the halves of its own history, log slopes, one-day spike, favourites share,
session length, age, days of history, visits, share of days that did not
fall, mean daily visits), 10 of those features ranked inside the snapshot,
and 4 squared terms.  Two scores are mixed: a logistic score for "breaks
out" and a least-squares fit of log(visits over the next 30 days) minus the
log visits still needed.  The list length follows the platform drift: a
week drifting down has few breakouts, a viral week more.

Every coefficient was fitted by this repository's fit.py on the kit's 12
practice snapshots (see README).  Python 3.13 standard library only; no
network, no randomness, no file outside /input and /output.
"""
import json
import math
import os

# standardisation, then the two regressions (A: breakout logit, B: log s30)
MU = [4.624823, 4.712229, 4.727516, 0.025484, 0.179148, 0.123526, 0.709691,
      0.052467, 13.89871, 3.572775, 11.931613, 8.060291, 0.502229, 4.727092,
      0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 24.595563, 0.029899,
      0.003644, 253.207738]
SD = [1.50224, 1.546112, 1.571009, 0.171025, 0.414739, 0.204319, 0.814971,
      0.029847, 7.748136, 1.581743, 4.02776, 1.31499, 0.200347, 1.512829,
      0.288671, 0.288671, 0.288671, 0.288671, 0.288671, 0.288671, 0.288671,
      0.288671, 0.288671, 0.288671, 14.283589, 0.070466, 0.004324, 281.181215]
A = [-6.615113, -0.778096, 0.381799, 1.320646, 3.271173, -0.397298,
     -0.450245, -0.911408, 0.384909, 0.140649, -0.307792, 0.236475,
     -0.222794, 0.366679, -0.519511, 0.143348, -1.225889, 0.257107, 0.51802,
     0.506424, -0.38595, -0.213247, 0.920405, 0.895295, -0.136123, 0.360935,
     -0.982535, -0.367397, -0.301974]
B = [8.00947, -0.266623, 1.435821, 1.129572, 0.482649, -0.190597, -0.017544,
     -0.466131, 0.37173, -0.281413, -0.084815, 0.090851, -0.132417, 0.21762,
     -0.090461, -0.355776, 0.005743, 0.113779, -0.10805, 0.231609, -0.133235,
     0.080218, -0.070395, 0.496372, 0.046279, -0.724655, -0.050278,
     -0.216404, 0.12111]

PCT = [1, 3, 4, 7, 8, 12, 0, 2, 13, 11]
SQ = [1, 3, 7, 8]
BLEND = 0.6
TOP = 25000
TARGET = 100000


def med(a):
    s = sorted(a)
    n = len(s)
    if not n:
        return 0.0
    return float(s[n // 2]) if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def slope(ys):
    n = len(ys)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n))
    if den == 0:
        return 0.0
    return sum((i - mx) * (ys[i] - my) for i in range(n)) / den


def features(g):
    dv = g["daily_visits"]
    lv = [math.log1p(v) for v in dv]
    lead = 0
    while lead < len(dv) and dv[lead] == 0:
        lead += 1
    nz = dv[lead:] or [0]
    h = len(nz) // 2
    lo = med(nz[:h]) if h else nz[0]
    hi = med(nz[h:]) if len(nz) > h else lo
    gb = math.log((hi + 1.0) / (lo + 1.0)) / max(1.0, h / 2.0) if len(nz) >= 4 else 0.0
    srt = sorted(nz)
    spike = math.log(max(1.0, srt[-1] / max(1.0, med(srt[:-1])))) if len(nz) >= 3 else 0.0
    up = sum(1 for i in range(1, len(nz)) if nz[i] >= nz[i - 1]) / max(1, len(nz) - 1)
    return [
        math.log1p(sum(dv[-7:]) / len(dv[-7:])),
        math.log1p(sum(dv[-3:]) / len(dv[-3:])),
        math.log1p(dv[-1]),
        gb,
        slope(lv[-7:]),
        slope(lv),
        spike,
        g["favorites"] / max(1, g["visits"]),
        g["avg_session_min"],
        math.log(g["days_since_release"]),
        len(dv) - lead,
        math.log1p(g["visits"]),
        up,
        math.log1p(sum(nz) / len(nz)),
    ]


def zscore(vals):
    n = len(vals)
    mu = sum(vals) / n
    sd = (sum((v - mu) ** 2 for v in vals) / n) ** 0.5 or 1.0
    return [(v - mu) / sd for v in vals]


def week_kind(ratio):
    if ratio < 0.94:
        return 0
    if ratio < 1.035:
        return 3
    if ratio < 1.17:
        return 6
    return 10


def rate(games):
    elig = [g for g in games if g["visits"] < TOP]
    if not elig:
        return []
    rows = [features(g) for g in elig]
    n = len(rows)
    for j in PCT:
        order = sorted(range(n), key=lambda k: rows[k][j])
        for i, k in enumerate(order):
            rows[k].append((i + 0.5) / n)
    for row in rows:
        row.extend(row[j] * row[j] for j in SQ)
    logit = []
    margin = []
    for g, row in zip(elig, rows):
        z = [(row[i] - MU[i]) / SD[i] for i in range(len(row))]
        logit.append(A[0] + sum(c * v for c, v in zip(A[1:], z)))
        margin.append(B[0] + sum(c * v for c, v in zip(B[1:], z))
                      - math.log(max(1, TARGET - g["visits"])))
    za = zscore(logit)
    zb = zscore(margin)
    score = [BLEND * a + (1.0 - BLEND) * b for a, b in zip(za, zb)]
    order = sorted(range(n), key=lambda k: (-score[k], elig[k]["id"]))
    ratios = sorted((sum(g["daily_visits"][7:]) + 1.0) /
                    (sum(g["daily_visits"][:7]) + 1.0) for g in games)
    ratio = ratios[len(ratios) // 2] if ratios else 1.0
    k = week_kind(ratio)
    if len(games) < 20:
        k = 1
    return [elig[i]["id"] for i in order[:min(k, 10)]]


def main():
    src = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    dst = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    for name in sorted(os.listdir(src)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(src, name), encoding="utf-8-sig") as fh:
            snap = json.load(fh)
        picks = rate(snap.get("games", []))
        with open(os.path.join(dst, name[:-3] + ".out"), "w") as fh:
            json.dump({"ranked": picks}, fh)


if __name__ == "__main__":
    main()
