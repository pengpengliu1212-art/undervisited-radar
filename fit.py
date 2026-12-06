#!/usr/bin/env python3
"""Fit the radar's coefficients on the kit's 12 public practice snapshots.

Usage: python3 fit.py [kit-directory]

Prints the two coefficient vectors main.py carries (a logistic on "breaks out"
and a least-squares fit of log 30-day visits), plus the feature means and
deviations they were standardised by.  Run once; main.py is then standalone.
"""
import json
import math
import os
import sys

KIT = sys.argv[1] if len(sys.argv) > 1 else "."
PCT = [1, 3, 4, 7, 8, 12, 0, 2, 13, 11]   # base-feature indexes ranked within a week
SQ = [1, 3, 7, 8]                         # base features whose square is added
NBASE = 14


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


def base_features(g):
    """The 14 per-game numbers main.py ranks on (see main.py for the names)."""
    dv = list(g["daily_visits"])
    lv = [math.log1p(v) for v in dv]
    a = dv[-7:] if len(dv) >= 7 else dv
    l7 = sum(a) / len(a)
    b = dv[-3:] if len(dv) >= 3 else dv
    l3 = sum(b) / len(b)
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
    gb = math.log((b2 + 1.0) / (b1 + 1.0)) / max(1.0, h / 2.0) if len(nz) >= 4 else 0.0
    srt = sorted(nz)
    spk = srt[-1] / max(1.0, med(srt[:-1])) if len(nz) >= 3 else 1.0
    ups = sum(1 for i in range(1, len(nz)) if nz[i] >= nz[i - 1]) / max(1, len(nz) - 1)
    return [
        math.log1p(l7),                       # recent daily level, 7 days
        math.log1p(l3),                       # recent daily level, 3 days
        math.log1p(dv[-1]),                   # last day's visits
        gb,                                   # growth between the halves of the history
        slope(lv[-7:]),                       # log-slope, last 7 days
        slope(lv),                            # log-slope, all 14 days
        math.log(max(1.0, spk)),              # one-day spike over the usual day
        g["favorites"] / max(1, g["visits"]), # share of visits that became favorites
        g["avg_session_min"],                 # average session length (minutes)
        math.log(g["days_since_release"]),    # age of the game
        14 - lz,                              # days of history in the snapshot
        math.log1p(g["visits"]),              # visits so far
        ups,                                  # share of days that did not fall
        math.log1p(sum(nz) / len(nz)),        # mean daily visits over the history
    ]


def solve(a, b):
    n = len(a)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(m[r][i]))
        m[i], m[p] = m[p], m[i]
        d = m[i][i] or 1e-12
        for j in range(i, n + 1):
            m[i][j] /= d
        for r in range(n):
            if r != i and m[r][i]:
                f = m[r][i]
                for j in range(i, n + 1):
                    m[r][j] -= f * m[i][j]
    return [m[i][n] for i in range(n)]


def irls(x, y, lam=1.0, iters=25):
    k = len(x[0]) + 1
    xa = [[1.0] + r for r in x]
    w = [0.0] * k

    def cost(w):
        s = 0.0
        for r, t in zip(xa, y):
            z = max(-30.0, min(30.0, sum(p * q for p, q in zip(w, r))))
            s += math.log1p(math.exp(-z)) if t else math.log1p(math.exp(z))
        return s + 0.5 * lam * sum(v * v for v in w[1:])

    cur = cost(w)
    for _ in range(iters):
        g = [0.0] * k
        h = [[0.0] * k for _ in range(k)]
        for r, t in zip(xa, y):
            z = max(-30.0, min(30.0, sum(p * q for p, q in zip(w, r))))
            p = 1.0 / (1.0 + math.exp(-z))
            v = p * (1 - p)
            for i in range(k):
                g[i] += (p - t) * r[i]
                if v > 1e-6:
                    for j in range(i, k):
                        h[i][j] += v * r[i] * r[j]
        for i in range(k):
            h[i][i] += lam
            for j in range(i):
                h[i][j] = h[j][i]
        step = solve(h, g)
        t = 1.0
        moved = False
        for _ in range(25):
            nw = [w[i] - t * step[i] for i in range(k)]
            c = cost(nw)
            if c < cur - 1e-9:
                w, cur, moved = nw, c, True
                break
            t /= 2.0
        if not moved:
            break
    return w


def ols(x, y, lam=1.0):
    k = len(x[0]) + 1
    xa = [[1.0] + r for r in x]
    h = [[0.0] * k for _ in range(k)]
    b = [0.0] * k
    for r, t in zip(xa, y):
        for i in range(k):
            b[i] += r[i] * t
            for j in range(i, k):
                h[i][j] += r[i] * r[j]
    for i in range(k):
        h[i][i] += lam
        for j in range(i):
            h[i][j] = h[j][i]
    return solve(h, b)


def main():
    x = []
    y = []
    ly = []
    for i in range(1, 13):
        pid = "p%02d" % i
        snap = json.load(open(os.path.join(KIT, "examples", "input", pid + ".in")))
        ref = json.load(open(os.path.join(KIT, "examples", "reference", pid + ".out")))
        rows = [[base_features(g), g["id"],
                 1 if g["id"] in ref["breakouts"] else 0,
                 ref["outcomes"][g["id"]] - g["visits"]]
                for g in snap["games"] if g["visits"] < 25000]
        for j in PCT:
            order = sorted(range(len(rows)), key=lambda k: rows[k][0][j])
            for i, k in enumerate(order):
                rows[k][0].append((i + 0.5) / len(rows))
        for r in rows:
            f = r[0]
            f.extend([f[j] * f[j] for j in SQ])
            x.append(f)
            y.append(r[2])
            ly.append(math.log(r[3] + 1.0))
    nf = len(x[0])
    mu = [sum(r[j] for r in x) / len(x) for j in range(nf)]
    sd = [(sum((r[j] - mu[j]) ** 2 for r in x) / len(x)) ** 0.5 or 1.0 for j in range(nf)]
    xs = [[(r[j] - mu[j]) / sd[j] for j in range(nf)] for r in x]

    a = irls(xs, y, lam=1.0)
    b = ols(xs, ly, lam=1.0)
    print("MU = %r" % [round(v, 6) for v in mu])
    print("SD = %r" % [round(v, 6) for v in sd])
    print("A = %r" % [round(v, 6) for v in a])
    print("B = %r" % [round(v, 6) for v in b])
    print("# games %d breakouts %d" % (len(x), sum(y)))


if __name__ == "__main__":
    main()
