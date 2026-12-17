"""Sequential strength / style filter.

Per player a 5-vector state  [a, o_hard, o_clay, o_grass, d]  with a 5x5 covariance:
    a   strength (serve + return skill), a random walk in time
    o_s surface offsets of strength, shrunk to zero
    d   style (serve minus return skill), a much slower random walk

For a match on surface s at level l, on the logit scale of serve-point probabilities:
    delta = (a_A + o_A,s) - (a_B + o_B,s) + e_delta        e_delta ~ N(0, q_delta^2)   match-day form
    sigma = c_s + g_l + d_A + d_B        + e_sigma        e_sigma ~ N(0, q_sigma^2)   conditions
    logit pA = (sigma + delta) / 2,   logit pB = (sigma - delta) / 2

Evidence, by what the match has:
    serve statistics   logit of each player's serve-point share, Gaussian with binomial variance
    set scores only    exact likelihood of the scores (tennis.markov.loglik_sets), Laplace step
Both give a Gaussian belief N(theta*, C) about this match's (delta, sigma); the players' states
are then updated by ordinary Gaussian conditioning (players independent of each other a priori).

Parameters (theta vector), see PARAM_NAMES.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from tennis.markov import loglik_sets

PARAM_NAMES = ["sd_a_day", "sd_d_day", "q_delta", "q_sigma", "v0_a", "v0_d", "v_surf",
               "alpha_a", "beta_a", "alpha_d", "beta_d", "kappa", "eta"]
DEFAULT = np.array([0.012, 0.002, 0.25, 0.20, 0.50, 0.10, 0.03, 2.2, -0.42, 0.25, -0.04, 1.5, 0.0005])
DEFAULT_RANK = np.array([1300.0, 450.0, 150.0])
MAX_GAP = 1500.0


@njit(cache=True)
def _inv2(m):
    det = m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]
    out = np.empty((2, 2))
    out[0, 0] = m[1, 1] / det
    out[1, 1] = m[0, 0] / det
    out[0, 1] = -m[0, 1] / det
    out[1, 0] = -m[1, 0] / det
    return out, det


@njit(cache=True)
def _psd2(h):
    """Clip a symmetric 2x2 matrix to positive semi-definite."""
    a, b, d = h[0, 0], 0.5 * (h[0, 1] + h[1, 0]), h[1, 1]
    tr, df = 0.5 * (a + d), 0.5 * (a - d)
    r = math.sqrt(df * df + b * b)
    l1, l2 = tr + r, tr - r
    if l2 >= 0.0:
        out = np.empty((2, 2))
        out[0, 0], out[0, 1], out[1, 0], out[1, 1] = a, b, b, d
        return out
    if r < 1e-14:
        return np.zeros((2, 2))
    # eigenvector of l1
    vx, vy = b, l1 - a
    if abs(vx) + abs(vy) < 1e-14:
        vx, vy = l1 - d, b
    nrm = math.sqrt(vx * vx + vy * vy)
    vx, vy = vx / nrm, vy / nrm
    l1 = max(l1, 0.0)
    out = np.empty((2, 2))
    out[0, 0] = l1 * vx * vx
    out[0, 1] = l1 * vx * vy
    out[1, 0] = out[0, 1]
    out[1, 1] = l1 * vy * vy
    return out


@njit(cache=True)
def _ll(th, ga, gb, nsets, best_of, fmt):
    return loglik_sets(0.5 * (th[1] + th[0]), 0.5 * (th[1] - th[0]), ga, gb, nsets, best_of, fmt, 0.0)


@njit(cache=True)
def _laplace(th0, Sinv, ga, gb, nsets, best_of, fmt):
    """Posterior mode and covariance of (delta, sigma) given set scores and prior N(th0, S)."""
    th = th0.copy()
    h = 2e-3
    H = np.zeros((2, 2))
    g = np.zeros(2)
    e0 = np.array([h, 0.0])
    e1 = np.array([0.0, h])
    f0 = _ll(th, ga, gb, nsets, best_of, fmt)
    if f0 < -1e8:
        return th0, np.zeros((2, 2)), False, 0.0
    for _ in range(4):
        f0 = _ll(th, ga, gb, nsets, best_of, fmt)
        fp0 = _ll(th + e0, ga, gb, nsets, best_of, fmt)
        fm0 = _ll(th - e0, ga, gb, nsets, best_of, fmt)
        fp1 = _ll(th + e1, ga, gb, nsets, best_of, fmt)
        fm1 = _ll(th - e1, ga, gb, nsets, best_of, fmt)
        fpp = _ll(th + e0 + e1, ga, gb, nsets, best_of, fmt)
        fmm = _ll(th - e0 - e1, ga, gb, nsets, best_of, fmt)
        g[0] = (fp0 - fm0) / (2 * h)
        g[1] = (fp1 - fm1) / (2 * h)
        H[0, 0] = -(fp0 - 2 * f0 + fm0) / (h * h)
        H[1, 1] = -(fp1 - 2 * f0 + fm1) / (h * h)
        H[0, 1] = -(fpp - fp0 - fp1 + 2 * f0 - fm0 - fm1 + fmm) / (2 * h * h)
        H[1, 0] = H[0, 1]
        Hc = _psd2(H)
        A = Sinv + Hc
        Ainv, _ = _inv2(A)
        r = th - th0
        grad = np.array([g[0] - (Sinv[0, 0] * r[0] + Sinv[0, 1] * r[1]),
                         g[1] - (Sinv[1, 0] * r[0] + Sinv[1, 1] * r[1])])
        step = np.array([Ainv[0, 0] * grad[0] + Ainv[0, 1] * grad[1], Ainv[1, 0] * grad[0] + Ainv[1, 1] * grad[1]])
        # backtrack on the log posterior
        cur = f0 - 0.5 * (r[0] * (Sinv[0, 0] * r[0] + Sinv[0, 1] * r[1]) + r[1] * (Sinv[1, 0] * r[0] + Sinv[1, 1] * r[1]))
        t = 1.0
        ok = False
        for _b in range(8):
            cand = th + t * step
            rc = cand - th0
            fc = _ll(cand, ga, gb, nsets, best_of, fmt) - 0.5 * (
                rc[0] * (Sinv[0, 0] * rc[0] + Sinv[0, 1] * rc[1]) + rc[1] * (Sinv[1, 0] * rc[0] + Sinv[1, 1] * rc[1]))
            if fc >= cur - 1e-12:
                ok = True
                th = cand
                break
            t *= 0.5
        if (not ok) or abs(t * step[0]) + abs(t * step[1]) < 3e-3:
            break
    Hc = _psd2(H)
    C, detA = _inv2(Sinv + Hc)
    r = th - th0
    lp = _ll(th, ga, gb, nsets, best_of, fmt) - 0.5 * (
        r[0] * (Sinv[0, 0] * r[0] + Sinv[0, 1] * r[1]) + r[1] * (Sinv[1, 0] * r[0] + Sinv[1, 1] * r[1]))
    detSinv = Sinv[0, 0] * Sinv[1, 1] - Sinv[0, 1] * Sinv[1, 0]
    # Laplace evidence: L(th*) N(th*; th0, S) (2 pi) |C|^(1/2), with |C| = 1 / det(Sinv + H)
    evid = lp - 0.5 * math.log(max(detA, 1e-300)) + 0.5 * math.log(max(detSinv, 1e-300))
    return th, C, True, evid


@njit(cache=True)
def run(par, n_players, iA, iB, day, surf, level, best_of, fmt, kind, lA, lB, vA, vB,
        nsets, ga, gb, rankA, rankB, c_init):
    """One pass. kind: 1 serve statistics, 2 set scores only, 0 no evidence.

    Returns pred[n, 6] = (delta0, sigma0, S_dd, S_ss, S_ds, log evidence), post[n, 2] = (delta*, sigma*),
    histA / histB[n, 9] = state of each player after the row
    (d, var d, a_hard, a_clay, a_grass, var a_hard, var a_clay, var a_grass, day), glob[n, 6] = (c_s, g_l),
    and the final mean and covariance.
    """
    sd_a, sd_d, q_delta, q_sigma, v0a, v0d, vsurf = par[0], par[1], par[2], par[3], par[4], par[5], par[6]
    al_a, be_a, al_d, be_d, kappa, eta = par[7], par[8], par[9], par[10], par[11], par[12]
    n = iA.shape[0]
    mean = np.zeros((n_players, 5))
    cov = np.zeros((n_players, 5, 5))
    last = np.full(n_players, -1.0)
    cs = c_init.copy()
    gl = np.zeros(3)
    pred = np.zeros((n, 6))
    post = np.zeros((n, 2))
    histA = np.zeros((n, 9))
    histB = np.zeros((n, 9))
    glob = np.zeros((n, 6))
    HA = np.zeros((2, 5))
    HB = np.zeros((2, 5))
    for r in range(n):
        s, l, t = surf[r], level[r], day[r]
        for side in range(2):
            p = iA[r] if side == 0 else iB[r]
            if last[p] < 0.0:
                rk = rankA[r] if side == 0 else rankB[r]
                if not (rk > 0.0):
                    rk = DEFAULT_RANK[l]
                lr = math.log(rk)
                mean[p, 0] = al_a + be_a * lr
                mean[p, 4] = al_d + be_d * lr
                cov[p, 0, 0] = v0a
                cov[p, 1, 1] = vsurf
                cov[p, 2, 2] = vsurf
                cov[p, 3, 3] = vsurf
                cov[p, 4, 4] = v0d
            else:
                dt = min(max(t - last[p], 0.0), MAX_GAP)
                cov[p, 0, 0] += sd_a * sd_a * dt
                cov[p, 4, 4] += sd_d * sd_d * dt
        a, b = iA[r], iB[r]
        HA[:, :] = 0.0
        HB[:, :] = 0.0
        HA[0, 0] = 1.0
        HA[0, 1 + s] = 1.0
        HA[1, 4] = 1.0
        HB[0, 0] = -1.0
        HB[0, 1 + s] = -1.0
        HB[1, 4] = 1.0
        th0 = np.array([mean[a, 0] + mean[a, 1 + s] - mean[b, 0] - mean[b, 1 + s],
                        cs[s] + gl[l] + mean[a, 4] + mean[b, 4]])
        PHA = cov[a] @ HA.T
        PHB = cov[b] @ HB.T
        S = HA @ PHA + HB @ PHB
        S[0, 0] += q_delta * q_delta
        S[1, 1] += q_sigma * q_sigma
        Sinv, detS = _inv2(S)
        pred[r, 0], pred[r, 1] = th0[0], th0[1]
        pred[r, 2], pred[r, 3], pred[r, 4] = S[0, 0], S[1, 1], S[0, 1]
        glob[r, 0:3] = cs
        glob[r, 3:6] = gl
        done = False
        ths = th0
        C = S
        if kind[r] == 1:
            y = np.array([lA[r] - lB[r], lA[r] + lB[r]])
            R = np.empty((2, 2))
            R[0, 0] = kappa * (vA[r] + vB[r])
            R[1, 1] = R[0, 0]
            R[0, 1] = kappa * (vA[r] - vB[r])
            R[1, 0] = R[0, 1]
            Rinv, _ = _inv2(R)
            C, _ = _inv2(Sinv + Rinv)
            w = Sinv @ th0 + Rinv @ y
            ths = C @ w
            T = S + R
            Tinv, detT = _inv2(T)
            e = y - th0
            pred[r, 5] = -0.5 * (e[0] * (Tinv[0, 0] * e[0] + Tinv[0, 1] * e[1]) + e[1] * (Tinv[1, 0] * e[0] + Tinv[1, 1] * e[1])) \
                - 0.5 * math.log(detT) - math.log(2 * math.pi)
            innov = e[1]
            done = True
        elif kind[r] == 2:
            ths, C, ok, evid = _laplace(th0, Sinv, ga[r], gb[r], nsets[r], best_of[r], fmt[r])
            if ok:
                pred[r, 5] = evid
                innov = ths[1] - th0[1]
                done = True
        if done:
            dth = ths - th0
            KA = PHA @ Sinv
            KB = PHB @ Sinv
            mean[a] += KA @ dth
            mean[b] += KB @ dth
            cov[a] += -KA @ (HA @ cov[a]) + KA @ C @ KA.T
            cov[b] += -KB @ (HB @ cov[b]) + KB @ C @ KB.T
            cs[s] += eta * innov
            gl[l] += eta * innov
            last[a] = t
            last[b] = t
            post[r, 0], post[r, 1] = ths[0], ths[1]
        else:
            post[r, 0], post[r, 1] = th0[0], th0[1]
            if last[a] < 0.0:
                last[a] = t
            if last[b] < 0.0:
                last[b] = t
        for side in range(2):
            p = a if side == 0 else b
            h = histA if side == 0 else histB
            h[r, 0] = mean[p, 4]
            h[r, 1] = cov[p, 4, 4]
            for k in range(3):
                h[r, 2 + k] = mean[p, 0] + mean[p, 1 + k]
                h[r, 5 + k] = cov[p, 0, 0] + cov[p, 1 + k, 1 + k] + 2.0 * cov[p, 0, 1 + k]
            h[r, 8] = t
    return pred, post, histA, histB, glob, mean, cov


def arrays(d, min_pts: int = 20):
    """Numpy inputs for run() from a tennis.data table."""
    import pandas as pd  # noqa: F401
    sA, wA = d.svptA.values.astype(float), d.wonA.values.astype(float)
    sB, wB = d.svptB.values.astype(float), d.wonB.values.astype(float)
    stats = (sA >= min_pts) & (sB >= min_pts) & (wA >= 0) & (wB >= 0) & (wA <= sA) & (wB <= sB)
    pa = np.where(stats, (wA + 0.5) / (sA + 1.0), 0.5)
    pb = np.where(stats, (wB + 0.5) / (sB + 1.0), 0.5)
    lA, lB = np.log(pa / (1 - pa)), np.log(pb / (1 - pb))
    vA = np.where(stats, 1.0 / (np.maximum(sA, 1) * pa * (1 - pa)), 1.0)
    vB = np.where(stats, 1.0 / (np.maximum(sB, 1) * pb * (1 - pb)), 1.0)
    kind = np.where(stats, 1, np.where(d.nsets.values > 0, 2, 0)).astype(np.int64)
    ga = d[[f"ga{j}" for j in range(5)]].values.astype(np.int64)
    gb = d[[f"gb{j}" for j in range(5)]].values.astype(np.int64)
    c_init = np.zeros(3)
    early = stats & (d.day.values < d.day.values.min() + 365)
    overall = (lA[early] + lB[early]).mean() if early.sum() else 1.0
    for s in range(3):
        m = early & (d.surf.values == s)
        c_init[s] = (lA[m] + lB[m]).mean() if m.sum() > 50 else overall
    return dict(iA=d.iA.values.astype(np.int64), iB=d.iB.values.astype(np.int64), day=d.day.values.astype(float),
                surf=d.surf.values.astype(np.int64), level=d.level.values.astype(np.int64),
                best_of=d.best_of.values.astype(np.int64), fmt=d.final_fmt.values.astype(np.int64), kind=kind,
                lA=lA, lB=lB, vA=vA, vB=vB, nsets=d.nsets.values.astype(np.int64), ga=ga, gb=gb,
                rankA=np.nan_to_num(d.rankA.values.astype(float), nan=-1.0),
                rankB=np.nan_to_num(d.rankB.values.astype(float), nan=-1.0), c_init=c_init)


def fit(par, d, arr=None):
    arr = arr or arrays(d)
    n_players = int(max(d.iA.max(), d.iB.max())) + 1
    return run(np.asarray(par, dtype=float), n_players, **arr)
