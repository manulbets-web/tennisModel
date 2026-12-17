"""Build one match table per tour (atp, wta) from the raw files.

Sackmann archive (to June 2026): results with serve statistics, tournament week only.
Valuebetennis (2021 on): results with set scores, real start times, Pinnacle odds.

Player A / player B: for Sackmann rows A is the winner; for Valuebetennis rows A is joueur1.
"""
from __future__ import annotations

import glob
import pathlib
import re
import unicodedata

import numpy as np
import pandas as pd

RAW = pathlib.Path("data/raw")
SACK = RAW / "players" / "tennis-sackmann-archive"
VBT = RAW / "valuebetennis"
VALID_SETS = {(6, 0), (6, 1), (6, 2), (6, 3), (6, 4), (7, 5), (7, 6)}
SURF = {"hard": 0, "carpet": 0, "clay": 1, "grass": 2,
        "dur": 0, "dur intérieur": 0, "moquette intérieur": 0, "terre battue": 1, "gazon": 2}
ROUND_DAY = {"Q1": 0, "Q2": 1, "Q3": 2, "R128": 1, "R64": 2, "R32": 2, "R16": 3, "QF": 4, "SF": 5, "F": 6,
             "RR": 2, "BR": 6, "ER": 1}
ROUND_DAY_BIG = {"Q1": -4, "Q2": -3, "Q3": -2, "R128": 1, "R64": 3, "R32": 5, "R16": 7, "QF": 9, "SF": 11, "F": 13}
SLAM_TB10_FROM = np.datetime64("2022-03-01")   # every Slam: 10-point tiebreak at 6-6 in the decider


def norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return " ".join(re.sub(r"[^a-z ]", " ", s.replace("-", " ")).split())


def parse_score(score: str):
    """-> (sets [(a, b)...] from the first-named side, complete, deciding match tiebreak, walkover)."""
    s = str(score).strip()
    low = s.lower()
    if not s or low in ("nan", "w/o", "wo") or "w/o" in low or "walkover" in low:
        return [], False, False, True
    complete = not any(k in low for k in ("ret", "def", "abd", "aban", "unfinished"))
    sets, mtb = [], False
    for tok in s.split():
        t = tok.strip()
        br = t.startswith("[")
        m = re.match(r"^\[?(\d+)-(\d+)(?:\(\d+\))?\]?$", t)
        if not m:
            continue
        a, b = int(m.group(1)), int(m.group(2))
        if br or (max(a, b) >= 10 and abs(a - b) >= 2 and len(sets) >= 2 and (max(a, b) == 10 or abs(a - b) == 2)
                  and (a, b) not in VALID_SETS and (b, a) not in VALID_SETS and not _adv_set(a, b)):
            sets.append((1, 0) if a > b else (0, 1))
            mtb = True
        else:
            sets.append((a, b))
    return sets, complete, mtb, False


def _adv_set(a, b):
    # old advantage final sets (e.g. 13-11) are not match tiebreaks; 10-8 is ambiguous and is
    # treated as a match tiebreak, which is what it is in every event since 2022
    return False


def _valid_set(a, b):
    return (a, b) in VALID_SETS or (b, a) in VALID_SETS


def sets_ok(sets, mtb, complete, best_of):
    """Completed sets a standard format can produce (drops a trailing unfinished set)."""
    s = list(sets)
    if not complete and s:
        a, b = s[-1]
        if mtb or not _valid_set(a, b):
            s = s[:-1]
    need = best_of // 2 + 1
    wa = wb = 0
    out = []
    for i, (a, b) in enumerate(s):
        last_mtb = mtb and i == len(s) - 1
        if not last_mtb and not _valid_set(a, b):
            return None
        out.append((a, b))
        wa += a > b
        wb += b > a
        if wa == need or wb == need:
            if i != len(s) - 1:
                return None
    if complete and max(wa, wb) != need:
        return None
    if not out:
        return None
    return out


def _level_atp(file_kind, lvl):
    if file_kind == "futures":
        return 0
    if file_kind == "qual_chall":
        return 1 if str(lvl) == "C" else 2
    return 2


def _level_wta(file_kind, lvl):
    l = str(lvl).replace("+H", "")
    if l.isdigit():
        return 0 if int(l) <= 25 else 1
    if l == "C":
        return 1
    return 2


def load_sackmann(tour: str) -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(str(SACK / f"{tour}__{tour}_matches_*.csv.gz"))):
        name = pathlib.Path(f).name
        if "doubles" in name or "amateur" in name:
            continue
        kind = "futures" if "futures" in name else "qual_chall" if "qual_chall" in name else \
            "qual_itf" if "qual_itf" in name else "tour"
        d = pd.read_csv(f, low_memory=False)
        d["kind"] = kind
        rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    d = d[d.winner_id.notna() & d.loser_id.notna()].copy()
    lvl = _level_atp if tour == "atp" else _level_wta
    d["level"] = [lvl(k, l) for k, l in zip(d.kind, d.tourney_level)]
    d["slam"] = d.tourney_level.astype(str).eq("G") & d["round"].astype(str).str.match(r"^(R\d+|QF|SF|F)$")
    d["surf"] = d.surface.astype(str).str.lower().map(SURF).fillna(0).astype(int)
    day0 = pd.to_datetime(d.tourney_date.astype(str), format="%Y%m%d", errors="coerce")
    big = d.draw_size.fillna(0).astype(float) >= 96
    off = np.where(big, d["round"].map(ROUND_DAY_BIG), d["round"].map(ROUND_DAY))
    d["t"] = day0 + pd.to_timedelta(pd.Series(off, index=d.index).fillna(3), unit="D")
    d["week"] = day0
    d = d[d.t.notna()]
    out = pd.DataFrame({
        "src": 0, "t": d.t.values, "week": d.week.values,
        "A": d.winner_id.astype(int).values, "B": d.loser_id.astype(int).values,
        "nameA": d.winner_name.values, "nameB": d.loser_name.values,
        "surf": d.surf.values, "level": d.level.values, "best_of": d.best_of.fillna(3).astype(int).values,
        "slam": d.slam.values, "score": d.score.astype(str).values, "winA": 1,
        "svptA": d.w_svpt.values, "wonA": (d.w_1stWon + d.w_2ndWon).values,
        "svptB": d.l_svpt.values, "wonB": (d.l_1stWon + d.l_2ndWon).values,
        "rankA": d.winner_rank.values, "rankB": d.loser_rank.values,
        "tourney": d.tourney_name.astype(str).values, "round": d["round"].astype(str).values,
        "oA_open": np.nan, "oB_open": np.nan, "oA_close": np.nan, "oB_close": np.nan, "vbt_id": "",
        "qual": d["round"].astype(str).str.startswith("Q").values,
        "indoor": False,          # the Sackmann files do not say
    })
    return out


def load_vbt(tour: str) -> pd.DataFrame:
    v = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in sorted(glob.glob(str(VBT / "matches_*.csv.gz")))],
                  ignore_index=True)
    v = v[v.genre == tour].drop_duplicates("match_id").copy()
    t = pd.to_datetime(v.date, errors="coerce")
    v = v[t.notna()]
    t = t[t.notna()]
    num = lambda c: pd.to_numeric(v[c], errors="coerce")  # noqa: E731
    rnd = pd.to_numeric(v.tour, errors="coerce").fillna(0).astype(int)
    lvl = v.categorie.map({"ITF": 0, "Challenger": 1}).fillna(2).astype(int)
    slam_main = (v.categorie == "Grand Chelem") & (rnd >= 4)
    out = pd.DataFrame({
        "src": 1, "t": t.values, "week": t.dt.normalize().values,
        "A": ("v" + v.joueur1_id).values, "B": ("v" + v.joueur2_id).values,
        "nameA": v.joueur1.values, "nameB": v.joueur2.values,
        "surf": v.surface.map(SURF).fillna(0).astype(int).values, "level": lvl.values,
        "best_of": np.where(slam_main & (tour == "atp"), 5, 3), "slam": slam_main.values,
        "score": v.score.values,
        "winA": np.where(v.vainqueur_id == v.joueur1_id, 1, np.where(v.vainqueur_id == v.joueur2_id, 0, -1)),
        "svptA": np.nan, "wonA": np.nan, "svptB": np.nan, "wonB": np.nan, "rankA": np.nan, "rankB": np.nan,
        "tourney": v.tournoi.values, "round": rnd.astype(str).values,
        "oA_open": num("cote1_ouverture").values, "oB_open": num("cote2_ouverture").values,
        "oA_close": num("cote1_cloture").values, "oB_close": num("cote2_cloture").values,
        "vbt_id": v.match_id.values,
        "qual": ((rnd <= 3) & (v.categorie != "Coupe Davis / BJK Cup")).values,
        "indoor": v.surface.eq("dur intérieur").values,
    })
    return out


def _tokens(n: str):
    return norm_name(str(n).replace("'", "").replace("\u2019", ""))


def link_players(sack: pd.DataFrame, vbt: pd.DataFrame):
    """Map Valuebetennis player ids to Sackmann ids. Returns (vbt with ids replaced, report).

    1. same full name (accents, case, hyphens, apostrophes and word order ignored);
    2. one name's words contained in the other's with the same first word, if only one such player;
    3. by matches: a Valuebetennis match whose other player is already linked and whose set scores
       equal a Sackmann match of that player within 9 days names the unlinked player.
    """
    cnt: dict = {}
    for ids, names in ((sack.A, sack.nameA), (sack.B, sack.nameB)):
        for i, n in zip(ids.values, names.values):
            cnt.setdefault(_tokens(n), {}).setdefault(int(i), 0)
            cnt[_tokens(n)][int(i)] += 1
    by_name = {k: max(v, key=v.get) for k, v in cnt.items()}
    by_sorted: dict = {}
    by_first: dict = {}
    for k, i in by_name.items():
        by_sorted.setdefault(" ".join(sorted(k.split())), set()).add(i)
        t = k.split()
        if t:
            by_first.setdefault(t[0], []).append((set(t), i))
    by_sorted = {k: next(iter(v)) for k, v in by_sorted.items() if len(v) == 1}
    names = pd.concat([vbt[["A", "nameA"]].rename(columns={"A": "id", "nameA": "name"}),
                       vbt[["B", "nameB"]].rename(columns={"B": "id", "nameB": "name"})]).drop_duplicates("id")
    vmap, how = {}, {"name": 0, "subset": 0, "match": 0}
    for vid, n in zip(names.id.values, names.name.values):
        k = _tokens(n)
        sid = by_name.get(k) or by_sorted.get(" ".join(sorted(k.split())))
        if sid is not None:
            vmap[vid] = sid
            how["name"] += 1
            continue
        t = k.split()
        if len(t) >= 2:
            ts = set(t)
            c = {i for s_, i in by_first.get(t[0], []) if len(s_) >= 2 and (s_ <= ts or ts <= s_)}
            if len(c) == 1:
                vmap[vid] = next(iter(c))
                how["subset"] += 1
    # 3. by matches
    sp: dict = {}
    wk = sack.week.values.astype("datetime64[D]").astype(int)
    for a_, b_, w_, sc in zip(sack.A.values, sack.B.values, wk, sack.score.values):
        sets, comp, mtb, wo = parse_score(sc)
        if wo or not sets:
            continue
        key = tuple(sets)
        sp.setdefault(int(a_), []).append((w_, key, int(b_)))
        sp.setdefault(int(b_), []).append((w_, tuple((y, x) for x, y in key), int(a_)))
    vd = vbt.t.values.astype("datetime64[D]").astype(int)
    parsed = [parse_score(sc) for sc in vbt.score.values]
    for _ in range(2):
        votes: dict = {}
        for a_, b_, d_, (sets, comp, mtb, wo) in zip(vbt.A.values, vbt.B.values, vd, parsed):
            la, lb = vmap.get(a_), vmap.get(b_)
            if wo or not sets or (la is None) == (lb is None):
                continue
            key = tuple(sets) if la is not None else tuple((y, x) for x, y in sets)
            known, unknown = (la, b_) if la is not None else (lb, a_)
            c = {o for w_, k_, o in sp.get(known, []) if k_ == key and -3 <= d_ - w_ <= 16}
            if len(c) == 1:
                o = next(iter(c))
                votes.setdefault(unknown, {}).setdefault(o, 0)
                votes[unknown][o] += 1
        taken = set(vmap.values())
        for vid, c in votes.items():
            best = max(c, key=c.get)
            if c[best] >= 2 and c[best] >= 0.8 * sum(c.values()) and best not in taken:
                vmap[vid] = best
                taken.add(best)
                how["match"] += 1
    v = vbt.copy()
    v["A"] = [vmap.get(x, x) for x in v.A.values]
    v["B"] = [vmap.get(x, x) for x in v.B.values]
    linked_rows = np.mean([not str(a_).startswith("v") and not str(b_).startswith("v")
                           for a_, b_ in zip(v.A.values, v.B.values)])
    return v, {"vbt_players": len(names), "linked": how, "rows_both_linked": float(linked_rows)}


def finish(d: pd.DataFrame) -> pd.DataFrame:
    """Parse scores, formats and numeric player indices."""
    ga = np.zeros((len(d), 5), dtype=np.int64)
    gb = np.zeros((len(d), 5), dtype=np.int64)
    nsets = np.zeros(len(d), dtype=np.int64)
    complete = np.zeros(len(d), dtype=bool)
    mtbs = np.zeros(len(d), dtype=bool)
    wo = np.zeros(len(d), dtype=bool)
    for i, (sc, bo) in enumerate(zip(d.score.values, d.best_of.values)):
        sets, comp, mtb, w = parse_score(sc)
        wo[i] = w
        ok = None if w else sets_ok(sets, mtb, comp, int(bo))
        if ok is None:
            continue
        nsets[i] = len(ok)
        complete[i] = comp
        mtbs[i] = mtb and comp
        for j, (a, b) in enumerate(ok[:5]):
            ga[i, j], gb[i, j] = a, b
    d = d.copy()
    # Score orientation. Sackmann scores are winner-first and A is the winner. Valuebetennis scores
    # were joueur1-first until the end of 2025 and are winner-first from January 2026 (checked on
    # the file: completed matches agree with vainqueur_id 99.9% of the time under that rule and
    # 60-69% without it). Completed matches are oriented by who won; unfinished ones by the month's
    # convention, measured from the completed matches of that month.
    win_a = d.winA.values
    sa, sb = (ga > gb).sum(1), (gb > ga).sum(1)
    decided = complete & (nsets > 0) & (sa != sb) & (win_a >= 0)
    wrong = decided & ((sa > sb) != (win_a == 1))
    month = d.t.values.astype("datetime64[M]")
    winner_first = np.zeros(len(d), dtype=bool)
    for mth in np.unique(month[d.src.values == 1]):
        k = (month == mth) & (d.src.values == 1) & decided & (win_a == 0)
        if k.sum() >= 30 and (sa[k] > sb[k]).mean() > 0.9:
            winner_first |= (month == mth) & (d.src.values == 1)
    flip = wrong | (winner_first & ~complete & (nsets > 0) & (win_a == 0))
    ga[flip], gb[flip] = gb[flip].copy(), ga[flip].copy()
    d["flipped"] = flip
    d["nsets"], d["complete"], d["mtb"], d["walkover"] = nsets, complete, mtbs, wo
    for j in range(5):
        d[f"ga{j}"], d[f"gb{j}"] = ga[:, j], gb[:, j]
    tb10 = d.slam.values & (d.t.values >= SLAM_TB10_FROM)
    itf_q = (d.src.values == 1) & (d.level.values == 0) & d.qual.values
    d["final_fmt"] = np.where(d.mtb.values | itf_q, 2, np.where(tb10, 1, 0))
    d["A"], d["B"] = d.A.astype(str), d.B.astype(str)
    ids = pd.unique(np.concatenate([d.A.astype(str).values, d.B.astype(str).values]))
    idx = {k: i for i, k in enumerate(ids)}
    d["iA"] = d.A.astype(str).map(idx).values
    d["iB"] = d.B.astype(str).map(idx).values
    d["day"] = (d.t.values.astype("datetime64[s]").astype("int64") / 86400.0)
    return d.sort_values("day", kind="stable").reset_index(drop=True)


def build(tour: str, cutoff: str = "2026-06-08"):
    """Sackmann rows to the cutoff, then Valuebetennis rows; plus the full Valuebetennis table (linked)."""
    sack = load_sackmann(tour)
    vbt, report = link_players(sack, load_vbt(tour))
    cut = np.datetime64(cutoff)
    stream = pd.concat([sack[sack.week.values < cut], vbt[vbt.t.values >= cut]], ignore_index=True)
    stream = finish(stream)
    return stream, vbt, report
