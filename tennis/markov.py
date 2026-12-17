"""Exact tennis scoring from two point probabilities.

pA = P(A wins a point on A's serve), pB = P(B wins a point on B's serve); points are
independent given (pA, pB). Everything else is recursion: game -> tiebreak -> set score
-> match, tracking who serves first in each set.

On the logit scale  x = logit pA, y = logit pB:
    delta = x - y   (who wins)        sigma = x + y   (how serve-dominated: totals, tiebreaks)

Set scores are indexed 0..13:
    A wins 6-0, 6-1, 6-2, 6-3, 6-4, 7-5, 7-6  -> 0..6
    B wins 0-6, 1-6, 2-6, 3-6, 4-6, 5-7, 6-7  -> 7..13

Deciding-set formats (final_fmt):
    0  normal set, tiebreak to 7 at 6-6
    1  normal set, tiebreak to 10 at 6-6 (Grand Slams since 2022)
    2  match tiebreak to 10 instead of a set (ITF qualifying); counted as one game
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

NS = 14
SET_GA = np.array([6, 6, 6, 6, 6, 7, 7, 0, 1, 2, 3, 4, 5, 6], dtype=np.int64)
SET_GB = np.array([0, 1, 2, 3, 4, 5, 6, 6, 6, 6, 6, 6, 7, 7], dtype=np.int64)
GMAX = 40           # games one player can win in a match (best of 5: 33)
TMAX = 2 * GMAX     # total games
MOFF = GMAX         # margin offset: index = (gA - gB) + MOFF

# Gauss-Hermite nodes for N(0,1) mixtures
_h9, _w9 = np.polynomial.hermite_e.hermegauss(9)
GH9_X, GH9_W = _h9.astype(np.float64), (_w9 / _w9.sum()).astype(np.float64)
_h5, _w5 = np.polynomial.hermite_e.hermegauss(5)
GH5_X, GH5_W = _h5.astype(np.float64), (_w5 / _w5.sum()).astype(np.float64)


@njit(cache=True)
def expit(z):
    return 1.0 / (1.0 + math.exp(-z))


@njit(cache=True)
def hold(p):
    """P(server wins the game)."""
    q = 1.0 - p
    return p ** 4 * (1.0 + 4.0 * q + 10.0 * q * q) + 20.0 * p ** 3 * q ** 3 * p * p / (1.0 - 2.0 * p * q)


@njit(cache=True)
def tiebreak(pA, pB, first, n):
    """P(A wins a tiebreak to n, win by two). first = 0 if A serves the first point."""
    f = np.zeros((n, n))
    f[0, 0] = 1.0
    win = 0.0
    for s in range(0, 2 * n - 2):
        server = first if ((s + 1) // 2) % 2 == 0 else 1 - first
        pw = pA if server == 0 else 1.0 - pB
        for i in range(max(0, s - (n - 1)), min(s, n - 1) + 1):
            j = s - i
            pr = f[i, j]
            if pr == 0.0:
                continue
            if i + 1 == n:
                win += pr * pw
            else:
                f[i + 1, j] += pr * pw
            if j + 1 < n:
                f[i, j + 1] += pr * (1.0 - pw)
    a2 = pA * (1.0 - pB)
    b2 = (1.0 - pA) * pB
    return win + f[n - 1, n - 1] * a2 / (a2 + b2)


@njit(cache=True)
def set_dist(pA, pB, first, tb_to, out):
    """Fill out[14] with the set-score probabilities. first = 0 if A serves first."""
    hA = hold(pA)
    hB = hold(pB)
    f = np.zeros((7, 7))
    f[0, 0] = 1.0
    for k in range(NS):
        out[k] = 0.0
    for s in range(0, 12):
        gw = hA if ((s % 2 == 0) == (first == 0)) else 1.0 - hB
        for i in range(max(0, s - 6), min(s, 6) + 1):
            j = s - i
            pr = f[i, j]
            if pr == 0.0:
                continue
            if (i == 6 and j <= 4) or (j == 6 and i <= 4):
                continue
            # A wins the game
            ni = i + 1
            if ni == 6 and j <= 4:
                out[j] += pr * gw
            elif ni == 7:
                out[5] += pr * gw          # 7-5
            else:
                f[ni, j] += pr * gw
            nj = j + 1
            if nj == 6 and i <= 4:
                out[7 + i] += pr * (1.0 - gw)
            elif nj == 7:
                out[12] += pr * (1.0 - gw)  # 5-7
            else:
                f[i, nj] += pr * (1.0 - gw)
    tb = tiebreak(pA, pB, first, tb_to)
    out[6] += f[6, 6] * tb
    out[13] += f[6, 6] * (1.0 - tb)


@njit(cache=True)
def set_win(pA, pB, tb_to):
    out = np.zeros(NS)
    set_dist(pA, pB, 0, tb_to, out)
    return out[0] + out[1] + out[2] + out[3] + out[4] + out[5] + out[6]


@njit(cache=True)
def _set_wins(x, y, carry, final_fmt, s, d):
    """Set-win probabilities by who won the previous set: index 0 = B did, 1 = no previous set,
    2 = A did. s: an ordinary set, d: the deciding set."""
    for k in range(3):
        if k != 1 and carry == 0.0:
            continue
        sh = 0.5 * carry * (k - 1)
        pA = expit(x + sh)
        pB = expit(y - sh)
        s[k] = set_win(pA, pB, 7)
        if final_fmt == 0:
            d[k] = s[k]
        elif final_fmt == 1:
            d[k] = set_win(pA, pB, 10)
        else:
            d[k] = tiebreak(pA, pB, 0, 10)
    if carry == 0.0:
        s[0] = s[1]
        s[2] = s[1]
        d[0] = d[1]
        d[2] = d[1]


@njit(cache=True)
def match_win(x, y, best_of, final_fmt, carry):
    """P(A wins the match) at logits x, y. After each set the winner's strength is raised by
    `carry` (logit of delta) for the next set. Set win does not depend on who serves first."""
    s = np.zeros(3)
    d = np.zeros(3)
    _set_wins(x, y, carry, final_fmt, s, d)
    if best_of == 3:
        return s[1] * (s[2] + (1.0 - s[2]) * d[0]) + (1.0 - s[1]) * s[0] * d[2]
    need = best_of // 2 + 1
    f = np.zeros((need + 1, need + 1, 3))
    f[0, 0, 1] = 1.0
    win = 0.0
    for n in range(best_of):
        for sA in range(max(0, n - need + 1), min(n, need - 1) + 1):
            sB = n - sA
            for prev in range(3):
                pr = f[sA, sB, prev]
                if pr == 0.0:
                    continue
                ps = d[prev] if n == best_of - 1 else s[prev]
                if sA + 1 == need:
                    win += pr * ps
                else:
                    f[sA + 1, sB, 2] += pr * ps
                if sB + 1 < need:
                    f[sA, sB + 1, 0] += pr * (1.0 - ps)
    return win


@njit(cache=True)
def match_win_mix(delta, sigma, sd_delta, best_of, final_fmt, carry):
    """Match win averaged over a match-day shift of delta ~ N(0, sd_delta^2)."""
    if sd_delta <= 0.0:
        return match_win(0.5 * (sigma + delta), 0.5 * (sigma - delta), best_of, final_fmt, carry)
    tot = 0.0
    for k in range(GH9_X.shape[0]):
        d = delta + sd_delta * GH9_X[k]
        tot += GH9_W[k] * match_win(0.5 * (sigma + d), 0.5 * (sigma - d), best_of, final_fmt, carry)
    return tot


@njit(cache=True)
def _logit(p):
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    return math.log(p / (1.0 - p))


@njit(cache=True)
def pin_delta(m, sigma, sd_delta, best_of, final_fmt, carry):
    """delta such that the (mixed) match-win probability equals m. Secant on the logit scale,
    bisection if that fails."""
    target = _logit(m)
    d0 = 0.0
    g0 = _logit(match_win_mix(d0, sigma, sd_delta, best_of, final_fmt, carry)) - target
    d1 = target / 4.0 if abs(target) > 1e-9 else 0.05
    for _ in range(14):
        g1 = _logit(match_win_mix(d1, sigma, sd_delta, best_of, final_fmt, carry)) - target
        if abs(g1) < 1e-9:
            return d1
        if g1 == g0:
            break
        d2 = d1 - g1 * (d1 - d0) / (g1 - g0)
        if not (abs(d2) < 12.0):
            break
        d0, g0, d1 = d1, g1, d2
    lo, hi = -12.0, 12.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if match_win_mix(mid, sigma, sd_delta, best_of, final_fmt, carry) < m:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@njit(cache=True)
def _fill_sets(x, y, carry, tb_to, sd):
    """sd[prev, first server, score] for prev = 0 (B won the last set), 1 (none), 2 (A won it)."""
    for k in range(3):
        if k != 1 and carry == 0.0:
            continue
        sh = 0.5 * carry * (k - 1)
        pA = expit(x + sh)
        pB = expit(y - sh)
        set_dist(pA, pB, 0, tb_to, sd[k, 0])
        set_dist(pA, pB, 1, tb_to, sd[k, 1])
    if carry == 0.0:
        sd[0] = sd[1]
        sd[2] = sd[1]


@njit(cache=True)
def match_add(x, y, best_of, final_fmt, carry, w, sets, total, margin, first_set, set_a):
    """Add w * the match distribution at logits (x, y), averaged over who serves first.

    sets[sA, sB]: final set score; total[t]: total games; margin[m + MOFF]: games A - B;
    first_set[k]: first-set score (14 outcomes); set_a[n]: P(set n+1 is played and A wins it).
    """
    need = best_of // 2 + 1
    sd = np.zeros((3, 2, NS))
    _fill_sets(x, y, carry, 7, sd)
    dd = sd
    if final_fmt == 1:
        dd = np.zeros((3, 2, NS))
        _fill_sets(x, y, carry, 10, dd)
    tbm = np.zeros((3, 2))
    if final_fmt == 2:
        for k in range(3):
            sh = 0.5 * carry * (k - 1)
            tbm[k, 0] = tiebreak(expit(x + sh), expit(y - sh), 0, 10)
            tbm[k, 1] = tiebreak(expit(x + sh), expit(y - sh), 1, 10)
    for k in range(NS):
        first_set[k] += w * 0.5 * (sd[1, 0, k] + sd[1, 1, k])
    G = 7 * best_of + 1
    f = np.zeros((need, need, 2, 3, G, G))
    f[0, 0, 0, 1, 0, 0] = 0.5
    f[0, 0, 1, 1, 0, 0] = 0.5
    for n in range(0, best_of):
        deciding = n == best_of - 1
        lim = min(7 * n + 1, G)
        for sA in range(max(0, n - need + 1), min(n, need - 1) + 1):
            sB = n - sA
            for srv in range(2):
                for prev in range(3):
                    if (n == 0) != (prev == 1):
                        continue
                    for gA in range(0, lim):
                        for gB in range(0, lim):
                            pr = f[sA, sB, srv, prev, gA, gB]
                            if pr == 0.0:
                                continue
                            if deciding and final_fmt == 2:
                                tb = tbm[prev, srv]
                                set_a[n] += w * pr * tb
                                sets[sA + 1, sB] += w * pr * tb
                                total[gA + gB + 1] += w * pr
                                margin[gA + 1 - gB + MOFF] += w * pr * tb
                                sets[sA, sB + 1] += w * pr * (1.0 - tb)
                                margin[gA - gB - 1 + MOFF] += w * pr * (1.0 - tb)
                                continue
                            for k in range(NS):
                                ps = dd[prev, srv, k] if deciding else sd[prev, srv, k]
                                if ps == 0.0:
                                    continue
                                q = pr * ps
                                a = gA + SET_GA[k]
                                b = gB + SET_GB[k]
                                if k < 7:
                                    set_a[n] += w * q
                                nsA = sA + (1 if k < 7 else 0)
                                nsB = sB + (0 if k < 7 else 1)
                                if nsA == need or nsB == need:
                                    sets[nsA, nsB] += w * q
                                    total[a + b] += w * q
                                    margin[a - b + MOFF] += w * q
                                else:
                                    nsrv = srv if (SET_GA[k] + SET_GB[k]) % 2 == 0 else 1 - srv
                                    f[nsA, nsB, nsrv, 2 if k < 7 else 0, a, b] += q


@njit(cache=True)
def price(delta, sigma, sd_delta, sd_sigma, best_of, final_fmt, carry):
    """Match distribution with delta ~ N(delta, sd_delta^2) and sigma ~ N(sigma, sd_sigma^2).

    Returns (sets[4,4], total[TMAX+1], margin[2*GMAX+1], first_set[14], set_a[5]).
    """
    sets = np.zeros((4, 4))
    total = np.zeros(TMAX + 1)
    margin = np.zeros(2 * GMAX + 1)
    first_set = np.zeros(NS)
    set_a = np.zeros(5)
    nd = GH9_X.shape[0] if sd_delta > 0.0 else 1
    ns = GH5_X.shape[0] if sd_sigma > 0.0 else 1
    for i in range(nd):
        d = delta + (sd_delta * GH9_X[i] if nd > 1 else 0.0)
        wd = GH9_W[i] if nd > 1 else 1.0
        for j in range(ns):
            s = sigma + (sd_sigma * GH5_X[j] if ns > 1 else 0.0)
            ws = GH5_W[j] if ns > 1 else 1.0
            match_add(0.5 * (s + d), 0.5 * (s - d), best_of, final_fmt, carry, wd * ws, sets, total, margin,
                      first_set, set_a)
    return sets, total, margin, first_set, set_a


@njit(cache=True)
def loglik_sets(x, y, ga, gb, nsets, best_of, final_fmt, carry):
    """log P(observed set scores | x, y), averaged over who served first.

    ga, gb: games per set. A deciding match tiebreak is given as (1, 0) or (0, 1).
    Returns -1e9 for a score the format cannot produce.
    """
    sd = np.zeros((3, 2, NS))
    _fill_sets(x, y, carry, 7, sd)
    dd = sd
    if final_fmt == 1:
        dd = np.zeros((3, 2, NS))
        _fill_sets(x, y, carry, 10, dd)
    tot = 0.0
    for first in range(2):
        srv = first
        prev = 1
        pr = 0.5
        for s in range(nsets):
            a = ga[s]
            b = gb[s]
            deciding = s == best_of - 1
            if deciding and final_fmt == 2:
                sh = 0.5 * carry * (prev - 1)
                tb = tiebreak(expit(x + sh), expit(y - sh), srv, 10)
                pr *= tb if a > b else 1.0 - tb
                continue
            k = -1
            for c in range(NS):
                if SET_GA[c] == a and SET_GB[c] == b:
                    k = c
            if k < 0:
                return -1e9
            pr *= dd[prev, srv, k] if deciding else sd[prev, srv, k]
            if (a + b) % 2 == 1:
                srv = 1 - srv
            prev = 2 if a > b else 0
        tot += pr
    if tot <= 0.0:
        return -1e9
    return math.log(tot)


@njit(cache=True)
def pinned_loglik(m, sigma, sd_delta, sd_sigma, best_of, final_fmt, carry, ga, gb, nsets):
    """log P(observed set scores) when delta is pinned to the moneyline m and both delta and sigma
    are spread over their match-level uncertainty."""
    delta = pin_delta(m, sigma, sd_delta, best_of, final_fmt, carry)
    nd = GH9_X.shape[0] if sd_delta > 0.0 else 1
    ns = GH5_X.shape[0] if sd_sigma > 0.0 else 1
    tot = 0.0
    for i in range(nd):
        d = delta + (sd_delta * GH9_X[i] if nd > 1 else 0.0)
        wd = GH9_W[i] if nd > 1 else 1.0
        for j in range(ns):
            s = sigma + (sd_sigma * GH5_X[j] if ns > 1 else 0.0)
            ws = GH5_W[j] if ns > 1 else 1.0
            ll = loglik_sets(0.5 * (s + d), 0.5 * (s - d), ga, gb, nsets, best_of, final_fmt, carry)
            if ll > -1e8:
                tot += wd * ws * math.exp(ll)
    if tot <= 0.0:
        return -30.0
    return math.log(tot)


@njit(cache=True)
def simulate(pA0, pB0, best_of, final_fmt, carry, n, seed):
    """Point-by-point Monte Carlo, for tests. Returns (winsA, mean total games, share straight sets,
    first-set wins A, tiebreak sets per match)."""
    np.random.seed(seed)
    x0 = math.log(pA0 / (1.0 - pA0))
    y0 = math.log(pB0 / (1.0 - pB0))
    need = best_of // 2 + 1
    wins = 0
    tg = 0
    straight = 0
    fs = 0
    tbs = 0
    for _ in range(n):
        srv = 0 if np.random.random() < 0.5 else 1
        sA = 0
        sB = 0
        games = 0
        nset = 0
        prev = 0
        while sA < need and sB < need:
            deciding = nset == best_of - 1
            pA = expit(x0 + 0.5 * carry * prev)
            pB = expit(y0 - 0.5 * carry * prev)
            gA = 0
            gB = 0
            if deciding and final_fmt == 2:
                target = 10
                a = 0
                b = 0
                s = 0
                while not ((a >= target or b >= target) and abs(a - b) >= 2):
                    sv = srv if ((s + 1) // 2) % 2 == 0 else 1 - srv
                    if sv == 0:
                        if np.random.random() < pA:
                            a += 1
                        else:
                            b += 1
                    else:
                        if np.random.random() < pB:
                            b += 1
                        else:
                            a += 1
                    s += 1
                if a > b:
                    sA += 1
                    prev = 1
                else:
                    sB += 1
                    prev = -1
                games += 1
                nset += 1
                continue
            while True:
                if gA == 6 and gB == 6:
                    target = 10 if (deciding and final_fmt == 1) else 7
                    a = 0
                    b = 0
                    s = 0
                    while not ((a >= target or b >= target) and abs(a - b) >= 2):
                        sv = srv if ((s + 1) // 2) % 2 == 0 else 1 - srv
                        if sv == 0:
                            if np.random.random() < pA:
                                a += 1
                            else:
                                b += 1
                        else:
                            if np.random.random() < pB:
                                b += 1
                            else:
                                a += 1
                        s += 1
                    if a > b:
                        gA += 1
                    else:
                        gB += 1
                    tbs += 1
                    srv = 1 - srv
                    break
                a = 0
                b = 0
                p = pA if srv == 0 else pB
                while not ((a >= 4 or b >= 4) and abs(a - b) >= 2):
                    if np.random.random() < p:
                        a += 1
                    else:
                        b += 1
                if (a > b) == (srv == 0):
                    gA += 1
                else:
                    gB += 1
                srv = 1 - srv
                if (gA >= 6 or gB >= 6) and abs(gA - gB) >= 2:
                    break
            games += gA + gB
            if nset == 0 and gA > gB:
                fs += 1
            if gA > gB:
                sA += 1
                prev = 1
            else:
                sB += 1
                prev = -1
            nset += 1
        tg += games
        if sA == need:
            wins += 1
        if sA == 0 or sB == 0:
            straight += 1
    return wins / n, tg / n, straight / n, fs / n, tbs / n
