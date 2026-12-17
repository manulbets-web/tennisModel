"""Market-pinned derivative pricing.

The moneyline fixes who wins; the model supplies everything else.

    sigma_i = base[surface, level] + lam * (sigma_filter_i - base[surface, level]) + shift[level]
              + shift_indoor (indoor hard courts; only Valuebetennis says which matches those are)
    delta_i : solved so that  E[ match win ] = de-vigged moneyline
    delta ~ N(delta_i, sd_pin[level]^2),   sigma ~ N(sigma_i, sd_sig^2)
    after each set the winner's delta is raised by `carry` for the next set

sd_pin is what the price does not know about the match: the day's form plus the market's own
uncertainty about the players. It is identified by how lopsided results are for a given price
(share of straight sets, game margins). lam is how much of the filter's player-style signal
survives out of sample (0 = none, 1 = all). shift moves the average number of games per level.
carry is identified separately from sd_pin: a wider sd_pin makes every set more lopsided,
the first included, while carry leaves the first set alone and only makes the next set go the
same way.

The calibration vector is  [sd_pin x3, shift x3, lam, sd_sig, carry, shift_indoor], fitted by maximum likelihood of
the observed set scores.
"""
from __future__ import annotations

import numpy as np
from numba import njit
from scipy.optimize import minimize

from tennis import markov as mk

CAL_NAMES = ["sd_pin_itf", "sd_pin_chall", "sd_pin_tour", "shift_itf", "shift_chall", "shift_tour", "lam", "sd_sig", "carry",
             "shift_indoor"]
CAL0 = np.array([0.30, 0.25, 0.25, 0.0, 0.0, 0.0, 0.9, 0.15, 0.15, 0.0])


@njit(cache=True)
def loglik_many(cal, m, sig0, base, level, best_of, fmt, ga, gb, nsets, indoor):
    out = np.zeros(m.shape[0])
    for i in range(m.shape[0]):
        l = level[i]
        sg = base[i] + cal[6] * (sig0[i] - base[i]) + cal[3 + l] + cal[9] * indoor[i]
        out[i] = mk.pinned_loglik(m[i], sg, cal[l], cal[7], best_of[i], fmt[i], cal[8], ga[i], gb[i], nsets[i])
    return out


@njit(cache=True)
def price_many(cal, m, sig0, base, level, best_of, fmt, indoor):
    """Per match: delta, sigma and the distributions (sets 4x4 flattened, total, margin, first set,
    P(A wins set n))."""
    n = m.shape[0]
    par = np.zeros((n, 2))
    sets = np.zeros((n, 16))
    total = np.zeros((n, mk.TMAX + 1))
    margin = np.zeros((n, 2 * mk.GMAX + 1))
    first = np.zeros((n, mk.NS))
    set_a = np.zeros((n, 5))
    for i in range(n):
        l = level[i]
        sg = base[i] + cal[6] * (sig0[i] - base[i]) + cal[3 + l] + cal[9] * indoor[i]
        d = mk.pin_delta(m[i], sg, cal[l], best_of[i], fmt[i], cal[8])
        s_, t_, m_, f_, a_ = mk.price(d, sg, cal[l], cal[7], best_of[i], fmt[i], cal[8])
        par[i, 0], par[i, 1] = d, sg
        sets[i] = s_.ravel()
        total[i] = t_
        margin[i] = m_
        first[i] = f_
        set_a[i] = a_
    return par, sets, total, margin, first, set_a


def fit(m, sig0, base, level, best_of, fmt, ga, gb, nsets, indoor, free_lam=True, free_carry=True, maxfev=260, x0=None):
    """Maximum likelihood calibration. With free_lam False, lam is held at 0 (no player styles);
    with free_carry False, carry is held at 0."""
    z0 = np.array(CAL0 if x0 is None else x0, dtype=float)
    if z0.size < CAL0.size:
        z0 = np.r_[z0, CAL0[z0.size:] * 0.0]
    if not free_lam:
        z0[6] = 0.0
    if not free_carry:
        z0[8] = 0.0
    free = [0, 1, 2, 3, 4, 5, 7, 9] + ([6] if free_lam else []) + ([8] if free_carry else [])
    pos = {0, 1, 2, 7}

    def unpack(z):
        c = z0.copy()
        for k, i in enumerate(free):
            c[i] = np.exp(z[k]) if i in pos else z[k]
        return c

    def obj(z):
        c = unpack(z)
        return -loglik_many(c, m, sig0, base, level, best_of, fmt, ga, gb, nsets, indoor).mean()

    start = np.array([np.log(z0[i]) if i in pos else z0[i] for i in free])
    step = np.array([0.25 if i in pos else 0.08 for i in free])
    sim = np.vstack([start] + [start + step * np.eye(len(free))[k] for k in range(len(free))])
    r = minimize(obj, start, method="Nelder-Mead", options={"maxfev": maxfev, "initial_simplex": sim, "xatol": 2e-3, "fatol": 1e-6})
    return unpack(r.x), float(r.fun)


def pad(cal):
    """Calibration vectors saved by earlier versions are shorter; missing terms are zero."""
    c = np.zeros(len(CAL_NAMES))
    c[:len(cal)] = cal
    return c
