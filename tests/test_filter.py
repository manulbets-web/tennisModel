import numpy as np
import pandas as pd

from tennis import data as D, filter as F, markov as mk


def _table(rows):
    d = pd.DataFrame(rows)
    for c, v in (("src", 0), ("slam", False), ("qual", False), ("rankA", np.nan), ("rankB", np.nan), ("level", 1),
                 ("surf", 0), ("best_of", 3), ("winA", 1), ("vbt_id", "")):
        if c not in d:
            d[c] = v
    for c in ("svptA", "wonA", "svptB", "wonB"):
        if c not in d:
            d[c] = np.nan
    d["week"] = d.t
    return D.finish(d)


def test_score_parsing():
    assert D.parse_score("7-6(5) 3-6 6-2")[0] == [(7, 6), (3, 6), (6, 2)]
    sets, comp, mtb, wo = D.parse_score("6-3 2-6 10-7")
    assert sets[-1] == (1, 0) and mtb and comp
    assert D.parse_score("6-4 2-1 RET")[1] is False
    assert D.parse_score("W/O")[3] is True
    assert D.sets_ok([(6, 4), (2, 1)], False, False, 3) == [(6, 4)]
    assert D.sets_ok([(6, 4), (6, 5)], False, True, 3) is None
    assert D.sets_ok([(6, 4), (4, 6)], False, True, 3) is None        # complete but nobody won


def test_filter_recovers_strength_and_style_from_statistics():
    rng = np.random.default_rng(0)
    n_p, n_m = 60, 9000
    a = rng.normal(0, 0.5, n_p)
    dd = rng.normal(0, 0.15, n_p)
    rows = []
    t0 = pd.Timestamp("2020-01-01")
    for k in range(n_m):
        i, j = rng.choice(n_p, 2, replace=False)
        delta = a[i] - a[j] + rng.normal(0, 0.2)
        sigma = 1.0 + dd[i] + dd[j] + rng.normal(0, 0.1)
        pA, pB = mk.expit(0.5 * (sigma + delta)), mk.expit(0.5 * (sigma - delta))
        nA, nB = 70, 70
        rows.append({"t": t0 + pd.Timedelta(hours=3 * k), "A": f"p{i}", "B": f"p{j}", "nameA": f"p{i}", "nameB": f"p{j}",
                     "score": "6-4 6-4", "svptA": nA, "wonA": rng.binomial(nA, pA), "svptB": nB, "wonB": rng.binomial(nB, pB)})
    d = _table(rows)
    par = F.DEFAULT.copy()
    par[[0, 1]] = 1e-4            # nearly static skills
    par[[7, 8, 9, 10]] = 0.0      # flat priors
    pred, post, hA, hB, glob, mean, cov = F.fit(par, d)
    ids = {s: i for s, i in zip(np.r_[d.A.values, d.B.values], np.r_[d.iA.values, d.iB.values])}
    est_a = np.array([mean[ids[f"p{i}"], 0] + mean[ids[f"p{i}"], 1] for i in range(n_p)])
    est_d = np.array([mean[ids[f"p{i}"], 4] for i in range(n_p)])
    assert np.corrcoef(est_a, a)[0, 1] > 0.97
    assert np.corrcoef(est_d, dd)[0, 1] > 0.9
    # predictions carry no systematic error late in the sample
    y_sig = (F.arrays(d)["lA"] + F.arrays(d)["lB"])[-3000:]
    assert abs((y_sig - pred[-3000:, 1]).mean()) < 0.02


def test_set_scores_move_the_right_parameter():
    t0 = pd.Timestamp("2021-01-01")
    base = {"nameA": "a", "nameB": "b"}
    blow = _table([{**base, "t": t0, "A": "a", "B": "b", "score": "6-0 6-1"}])
    tight = _table([{**base, "t": t0, "A": "a", "B": "b", "score": "7-6(4) 7-6(8)"}])
    breaks = _table([{**base, "t": t0, "A": "a", "B": "b", "score": "6-3 3-6 6-3"}])
    pb, qb = F.fit(F.DEFAULT, blow)[:2]
    pt, qt = F.fit(F.DEFAULT, tight)[:2]
    pk, qk = F.fit(F.DEFAULT, breaks)[:2]
    assert qb[0, 0] > pb[0, 0] + 0.1            # a rout raises the strength gap
    assert qt[0, 1] > pt[0, 1] + 0.02           # two tiebreaks raise serve dominance
    assert qt[0, 1] > qk[0, 1]                  # more than a break-heavy three-setter does
    assert abs(qt[0, 0] - pt[0, 0]) < abs(qb[0, 0] - pb[0, 0])
    assert np.isfinite(pb[0, 5]) and pb[0, 5] < 0


def test_valuebetennis_winner_first_scores_are_turned_to_player_a():
    t0 = pd.Timestamp("2026-03-01")
    rows = []
    for k in range(80):
        a_wins = k % 2 == 0
        rows.append({"t": t0 + pd.Timedelta(hours=k), "A": f"x{k}", "B": f"y{k}", "nameA": "x", "nameB": "y", "src": 1,
                     "score": "6-3 6-4" if k < 78 else "6-2 2-1 ret.", "winA": 1 if a_wins else 0})
    d = _table(rows).sort_values("A")
    lost = d[d.winA == 0]
    assert (lost.ga0 < lost.gb0).all()                       # B won, so B's games are the larger
    assert (d[d.winA == 1].ga0 > d[d.winA == 1].gb0).all()
    ret = d[~d.complete & (d.winA == 0)]
    assert len(ret) == 1 and ret.ga0.iloc[0] == 2 and ret.gb0.iloc[0] == 6   # unfinished: month's convention
    old = _table([{"t": pd.Timestamp("2024-03-01"), "A": "x", "B": "y", "nameA": "x", "nameB": "y", "src": 1,
                   "score": "3-6 4-6", "winA": 0}])
    assert old.ga0.iloc[0] == 3 and not old.flipped.iloc[0]
