import math

import numpy as np
import pytest

from tennis import markov as mk


def logit(p):
    return math.log(p / (1 - p))


def test_hold_known_values():
    assert mk.hold(0.5) == pytest.approx(0.5)
    # classic value: 60% of points on serve -> 73.6% holds
    assert mk.hold(0.6) == pytest.approx(0.7357, abs=1e-4)
    assert mk.hold(0.7) + mk.hold(0.3) == pytest.approx(1.0)


def test_tiebreak_symmetry_and_first_server():
    assert mk.tiebreak(0.65, 0.65, 0, 7) == pytest.approx(0.5)
    # under independent points the winner does not depend on who serves first
    assert mk.tiebreak(0.68, 0.61, 0, 7) == pytest.approx(mk.tiebreak(0.68, 0.61, 1, 7), abs=1e-12)
    assert mk.tiebreak(0.68, 0.61, 0, 10) > mk.tiebreak(0.68, 0.61, 0, 7)


def test_set_dist_sums_to_one_and_mirrors():
    a = np.zeros(14)
    b = np.zeros(14)
    mk.set_dist(0.66, 0.60, 0, 7, a)
    mk.set_dist(0.60, 0.66, 1, 7, b)
    assert a.sum() == pytest.approx(1.0)
    assert np.allclose(a[:7], b[7:])
    assert np.allclose(a[7:], b[:7])
    c = np.zeros(14)
    mk.set_dist(0.66, 0.60, 1, 7, c)
    assert a[:7].sum() == pytest.approx(c[:7].sum(), abs=1e-12)   # set winner: no first-server effect
    assert not np.allclose(a, c)                                  # but the score does depend on it


@pytest.mark.parametrize("pA,pB,bo,fmt", [(0.64, 0.60, 3, 0), (0.70, 0.69, 3, 0), (0.58, 0.55, 3, 2),
                                           (0.66, 0.63, 5, 1), (0.55, 0.62, 3, 0)])
def test_price_matches_simulation(pA, pB, bo, fmt):
    x, y = logit(pA), logit(pB)
    sets, total, margin, fs, set_a = mk.price(x - y, x + y, 0.0, 0.0, bo, fmt, 0.0)
    need = bo // 2 + 1
    assert sets.sum() == pytest.approx(1.0, abs=1e-9)
    assert total.sum() == pytest.approx(1.0, abs=1e-9)
    assert margin.sum() == pytest.approx(1.0, abs=1e-9)
    win = sets[need, :].sum()
    assert win == pytest.approx(mk.match_win(x, y, bo, fmt, 0.0), abs=1e-9)
    n = 400_000
    w, tg, straight, fsw, _ = mk.simulate(pA, pB, bo, fmt, 0.0, n, 7)
    se = 3.5 / math.sqrt(n)
    assert win == pytest.approx(w, abs=se)
    assert (sets[need, 0] + sets[0, need]) == pytest.approx(straight, abs=se)
    assert fs[:7].sum() == pytest.approx(fsw, abs=se)
    mean_total = (np.arange(total.size) * total).sum()
    assert mean_total == pytest.approx(tg, abs=0.06)
    mean_margin = ((np.arange(margin.size) - mk.MOFF) * margin).sum()
    assert mean_margin * (1 if pA > pB else -1) > 0


def test_delta_drives_winner_sigma_drives_totals():
    base = mk.price(0.2, 1.0, 0.0, 0.0, 3, 0, 0.0)
    more_serve = mk.price(0.2, 1.6, 0.0, 0.0, 3, 0, 0.0)
    t = np.arange(base[1].size)
    assert (t * more_serve[1]).sum() > (t * base[1]).sum() + 0.5        # more games
    assert abs(more_serve[0][2].sum() - base[0][2].sum()) < 0.05       # winner moves little
    assert more_serve[3][6] + more_serve[3][13] > base[3][6] + base[3][13]  # more tiebreaks


def test_pin_recovers_moneyline_and_day_effect_adds_straight_sets():
    for m in (0.15, 0.5, 0.8, 0.95):
        d = mk.pin_delta(m, 1.1, 0.25, 3, 0, 0.1)
        assert mk.match_win_mix(d, 1.1, 0.25, 3, 0, 0.1) == pytest.approx(m, abs=1e-8)
    d0 = mk.pin_delta(0.6, 1.1, 0.0, 3, 0, 0.0)
    d1 = mk.pin_delta(0.6, 1.1, 0.4, 3, 0, 0.0)
    s0 = mk.price(d0, 1.1, 0.0, 0.0, 3, 0, 0.0)[0]
    s1 = mk.price(d1, 1.1, 0.4, 0.0, 3, 0, 0.0)[0]
    assert s0[2].sum() == pytest.approx(0.6, abs=1e-6) and s1[2].sum() == pytest.approx(0.6, abs=1e-6)
    assert s1[2, 0] + s1[0, 2] > s0[2, 0] + s0[0, 2]


def test_loglik_sets_consistent_with_price():
    x, y = logit(0.65), logit(0.61)
    # total probability over all two-set A wins equals P(2-0)
    tot = 0.0
    for a in range(7):
        for b in range(7):
            ga = np.array([mk.SET_GA[a], mk.SET_GA[b], 0, 0, 0])
            gb = np.array([mk.SET_GB[a], mk.SET_GB[b], 0, 0, 0])
            tot += math.exp(mk.loglik_sets(x, y, ga, gb, 2, 3, 0, 0.0))
    sets = mk.price(x - y, x + y, 0.0, 0.0, 3, 0, 0.0)[0]
    assert tot == pytest.approx(sets[2, 0], abs=1e-9)
    assert mk.loglik_sets(x, y, np.array([6, 5, 0, 0, 0]), np.array([4, 5, 0, 0, 0]), 2, 3, 0, 0.0) < -1e8


@pytest.mark.parametrize("bo,fmt", [(3, 0), (5, 1), (3, 2)])
def test_carry_over_matches_simulation_and_leaves_first_set_alone(bo, fmt):
    pA, pB, carry = 0.64, 0.61, 0.5
    x, y = logit(pA), logit(pB)
    need = bo // 2 + 1
    sets, total, margin, fs, set_a = mk.price(x - y, x + y, 0.0, 0.0, bo, fmt, carry)
    base = mk.price(x - y, x + y, 0.0, 0.0, bo, fmt, 0.0)
    assert np.allclose(fs, base[3])                                    # set 1 unchanged
    assert sets[need, 0] + sets[0, need] > base[0][need, 0] + base[0][0, need] + 0.02
    assert sets[need, :].sum() == pytest.approx(mk.match_win(x, y, bo, fmt, carry), abs=1e-9)
    assert set_a[0] == pytest.approx(fs[:7].sum(), abs=1e-9)
    n = 400_000
    w, tg, straight, fsw, _ = mk.simulate(pA, pB, bo, fmt, carry, n, 11)
    se = 3.5 / math.sqrt(n)
    assert sets[need, :].sum() == pytest.approx(w, abs=se)
    assert sets[need, 0] + sets[0, need] == pytest.approx(straight, abs=se)
    assert (np.arange(total.size) * total).sum() == pytest.approx(tg, abs=0.06)
    # the likelihood of all two-set A wins adds up to P(A wins 2-0) under carry-over too
    if bo == 3:
        tot = 0.0
        for a in range(7):
            for b in range(7):
                ga = np.array([mk.SET_GA[a], mk.SET_GA[b], 0, 0, 0])
                gb = np.array([mk.SET_GB[a], mk.SET_GB[b], 0, 0, 0])
                tot += math.exp(mk.loglik_sets(x, y, ga, gb, 2, 3, fmt, carry))
        assert tot == pytest.approx(sets[2, 0], abs=1e-9)
