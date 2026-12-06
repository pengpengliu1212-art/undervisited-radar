"""Fit the coefficients main.py embeds, on the kit's 12 practice snapshots.

Feature set and model shape follow the design record (RESULT-RADAR.md sec. 2):

  14 base features per eligible game -- daily level over the last 7 and 3
  days, yesterday, growth between the halves of the game's own history
  (per day, so a long slow climb and a short fast one compare), log slopes
  of the last week and of all 14 days, one-day spike over the usual day,
  favourites share, session length, age, days of history, total visits,
  share of days that did not fall, and the mean daily visits of the history;

  10 within-week percentile ranks of the strongest of them;

  4 squares of the level, growth, favourites and session features.

  A = IRLS Newton logistic regression on "breaks out" (L2, lam 1.0)
  B = ridge least squares on log1p(visits in the 30 days after the snapshot)

main.py ranks by 0.6 * z(A) + 0.4 * z(B) inside the week and cuts the list by
the platform drift.  Every coefficient printed here is computed by this run;
none is copied from an earlier build.

Run:  python3 fit.py [<kit>/examples]
"""

import json
import math
import os
import sys

PCT = [1, 3, 4, 7, 8, 12, 0, 2, 13, 11]   # base indices also ranked in-week
SQ = [1, 3, 7, 8]                         # base indices whose square is added
NBASE = 14
NDIM = NBASE + len(PCT) + len(SQ)
LAM_A = 1.0
LAM_B = 1.0

DRIFT_EMPTY = 0.94
DRIFT_NORMAL = 1.035
DRIFT_VIRAL = 1.17
LEN_QUIET, LEN_NORMAL, LEN_VIRAL = 3, 6, 10
BLEND = 0.6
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


def base_features(g):
    dv = g["daily_visits"]
    lv = [math.log1p(v) for v in dv]
    last7 = dv[-7:]
    last3 = dv[-3:]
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
        math.log1p(sum(last7) / len(last7)),
        math.log1p(sum(last3) / len(last3)),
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


def week_features(games):
    if not games:
        return []
    rows = [base_features(g) for g in games]
    n = len(rows)
    for j in PCT:
        order = sorted(range(n), key=lambda k: rows[k][j])
        for i, k in enumerate(order):
            rows[k].append((i + 0.5) / n)
    for row in rows:
        row.extend(row[j] * row[j] for j in SQ)
    return rows


def drift_of(games):
    ratios = sorted((sum(g["daily_visits"][7:]) + 1.0) / (sum(g["daily_visits"][:7]) + 1.0)
                    for g in games)
    return ratios[len(ratios) // 2] if ratios else 1.0


def week_kind(ratio):
    if ratio < DRIFT_EMPTY:
        return 0
    if ratio < DRIFT_NORMAL:
        return LEN_QUIET
    if ratio < DRIFT_VIRAL:
        return LEN_NORMAL
    return LEN_VIRAL


def zscore(vals):
    n = len(vals)
    mu = sum(vals) / n
    sd = (sum((v - mu) ** 2 for v in vals) / n) ** 0.5 or 1.0
    return [(v - mu) / sd for v in vals]


# ---------------------------------------------------------------- linear algebra


def solve(a, b):
    n = len(a)
    m = [list(map(float, a[i])) + [float(b[i])] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-13:
            continue
        m[col], m[piv] = m[piv], m[col]
        pv = m[col][col]
        for j in range(col, n + 1):
            m[col][j] /= pv
        for r in range(n):
            if r != col and m[r][col]:
                f = m[r][col]
                for j in range(col, n + 1):
                    m[r][j] -= f * m[col][j]
    return [m[i][n] for i in range(n)]


def standardize(rows):
    n = len(rows)
    d = len(rows[0])
    mu = [sum(r[j] for r in rows) / n for j in range(d)]
    sd = []
    for j in range(d):
        v = sum((r[j] - mu[j]) ** 2 for r in rows) / n
        sd.append(math.sqrt(v) or 1.0)
    return mu, sd


def apply_std(rows, mu, sd):
    return [[(r[j] - mu[j]) / sd[j] for j in range(len(mu))] for r in rows]


def fit_logistic(x, y, lam=LAM_A, iters=25):
    """Newton-Raphson / IRLS with an unpenalised intercept (first weight)."""
    n = len(x)
    d = len(x[0])
    w = [0.0] * (d + 1)
    for _ in range(iters):
        a = [[0.0] * (d + 1) for _ in range(d + 1)]
        b = [0.0] * (d + 1)
        for i in range(n):
            eta = w[0] + sum(w[j + 1] * x[i][j] for j in range(d))
            eta = max(-30.0, min(30.0, eta))
            p = 1.0 / (1.0 + math.exp(-eta))
            v = max(p * (1.0 - p), 1e-9)
            z = eta + (y[i] - p) / v
            row = [1.0] + x[i]
            for j in range(d + 1):
                b[j] += v * row[j] * z
                for k in range(j, d + 1):
                    a[j][k] += v * row[j] * row[k]
        for j in range(d + 1):
            for k in range(j):
                a[j][k] = a[k][j]
        for j in range(1, d + 1):
            a[j][j] += lam
        new = solve(a, b)
        delta = max(abs(new[j] - w[j]) for j in range(d + 1))
        w = new
        if delta < 1e-8:
            break
    return w


def fit_ridge(x, y, lam=LAM_B):
    n = len(x)
    d = len(x[0])
    a = [[0.0] * (d + 1) for _ in range(d + 1)]
    b = [0.0] * (d + 1)
    for i in range(n):
        row = [1.0] + x[i]
        for j in range(d + 1):
            b[j] += row[j] * y[i]
            for k in range(j, d + 1):
                a[j][k] += row[j] * row[k]
    for j in range(d + 1):
        for k in range(j):
            a[j][k] = a[k][j]
    for j in range(1, d + 1):
        a[j][j] += lam
    return solve(a, b)


# ---------------------------------------------------------------- evaluation


def score_picks(picks, truth):
    if not truth:
        return 1.0 if not picks else 0.0
    if not picks:
        return 0.0
    got = sum(1.0 / math.log2(i + 2) for i, p in enumerate(picks) if p in truth)
    denom = sum(1.0 / math.log2(i + 2) for i in range(max(len(picks), min(len(truth), 10))))
    return got / denom


def rank_week(games, model, blend=BLEND):
    mu, sd, wa, wb = model
    elig = [g for g in games if g["visits"] < 25000]
    if not elig:
        return []
    rows = week_features(elig)
    logit = []
    margin = []
    for g, row in zip(elig, rows):
        z = [(row[i] - mu[i]) / sd[i] for i in range(len(row))]
        logit.append(wa[0] + sum(c * v for c, v in zip(wa[1:], z)))
        margin.append(wb[0] + sum(c * v for c, v in zip(wb[1:], z))
                      - math.log(max(1, TARGET - g["visits"])))
    za = zscore(logit)
    zb = zscore(margin)
    score = [blend * a + (1.0 - blend) * b for a, b in zip(za, zb)]
    order = sorted(range(len(elig)), key=lambda k: (-score[k], elig[k]["id"]))
    k = week_kind(drift_of(games))
    if len(games) < 20:
        k = 1
    return [elig[i]["id"] for i in order[:min(k, 10)]]


def prepare(games, out):
    elig = [g for g in games if g["visits"] < 25000]
    feats = week_features(elig)
    y = [1.0 if out[g["id"]] >= TARGET else 0.0 for g in elig]
    reg = [math.log1p(max(0, out[g["id"]] - g["visits"])) for g in elig]
    return feats, y, reg


def build_model(prepared):
    rows, ys, reg = [], [], []
    for f, y, r in prepared:
        rows.extend(f)
        ys.extend(y)
        reg.extend(r)
    mu, sd = standardize(rows)
    xs = apply_std(rows, mu, sd)
    return (mu, sd, fit_logistic(xs, ys), fit_ridge(xs, reg))


def load_weeks(exdir):
    weeks = []
    for i in range(1, 13):
        pid = "p%02d" % i
        with open(os.path.join(exdir, "input", pid + ".in")) as f:
            snap = json.load(f)
        with open(os.path.join(exdir, "reference", pid + ".out")) as f:
            ref = json.load(f)
        weeks.append((pid, snap["games"], ref["outcomes"], ref["breakouts"]))
    return weeks


def fmt(v):
    return "%.6f" % v


def main():
    exdir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..",
        "u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-kit", "examples")
    weeks = load_weeks(exdir)
    prepared = [prepare(g, o) for _, g, o, _ in weeks]
    model = build_model(prepared)
    mu, sd, wa, wb = model

    print("# fit: %d rows, %d breakouts, %d features" % (
        sum(len(p[0]) for p in prepared), int(sum(sum(p[1]) for p in prepared)), NDIM))
    print("MU = %r" % [round(v, 6) for v in mu])
    print("SD = %r" % [round(v, 6) for v in sd])
    print("A = %r" % [round(v, 6) for v in wa])
    print("B = %r" % [round(v, 6) for v in wb])

    print("\n# in-sample")
    total = 0.0
    for pid, games, out, truth in weeks:
        picks = rank_week(games, model)
        s = score_picks(picks, set(truth))
        total += s
        print("%s drift=%.3f n=%2d score=%.4f %s %s" % (
            pid, drift_of(games), len(picks), s, "PASS" if s >= 0.4 else "FAIL", picks))
    print("in-sample total: %.4f" % total)

    print("\n# leave-one-week-out")
    ctot = 0.0
    for k, (pid, games, out, truth) in enumerate(weeks):
        m = build_model([p for j, p in enumerate(prepared) if j != k])
        picks = rank_week(games, m)
        s = score_picks(picks, set(truth))
        ctot += s
        print("%s cv=%.4f n=%2d %s" % (pid, s, len(picks), picks))
    print("cv total: %.4f" % ctot)


if __name__ == "__main__":
    main()
