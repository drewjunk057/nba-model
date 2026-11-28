"""Early-line picks: stats-only picks against the opening line.

The regular spread picks can't beat the closing line (47-53% in testing):
by tip-off the line has priced in every stat the model uses. The opening
line is softer. In walk-forward tests a stats-only model (no market inputs,
nothing about who's missing) that disagreed with the OPENING spread by 5+
points covered 55.2% (2024-25, 192 games) and 53.5% (2025-26, 198 games);
against the closing line the same picks were about 50%. So these only work
if they're bet early, before the line moves.

A pick is recorded once per game, the first time all of these hold before
tip-off:
  1. the early model disagrees with the opening line by >= MIN_EDGE points;
  2. it disagrees with the current line by >= MIN_EDGE points the same way;
  3. the current line is within MAX_MOVE points of the opener (still early).
It's graded at the line when it fired, separately from the other records.
The edge is thin and could be luck: judge it after a few hundred picks.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from .alerts import notify
from .db import read_df, session

MIN_EDGE = 5.0      # points, model vs line
MAX_MOVE = 1.5      # points the line may have moved from the opener


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def scan(gf: pd.DataFrame, bundle, now: str | None = None, quiet: bool = False) -> list[dict]:
    now = now or _now()
    if "early" not in bundle.boosters or "open_home_spread" not in gf:
        return []
    tips = pd.to_datetime(gf.tip_time, utc=True, errors="coerce")
    nowts = pd.Timestamp(now)
    up = gf[gf.home_score.isna() & (tips > nowts) & (tips < nowts + pd.Timedelta(hours=30))
            & gf.closing_home_spread.notna() & gf.open_home_spread.notna()]
    if "lines_estimated" in up:
        up = up[up.lines_estimated == 0]
    if up.empty:
        return []
    ids = list(up.game_id)
    existing = set(read_df(f"SELECT game_id FROM early_picks WHERE game_id IN ({','.join('?' * len(ids))})",
                           ids).game_id)
    up = up[~up.game_id.isin(existing)]
    if up.empty:
        return []
    new = []
    for g, p in zip(up.itertuples(), bundle.predict(up)):
        em = p.get("early_margin")
        if em is None:
            continue
        cur, opn = float(g.closing_home_spread), float(g.open_home_spread)
        e_open, e_now = em + opn, em + cur
        if abs(cur - opn) > MAX_MOVE or min(abs(e_open), abs(e_now)) < MIN_EDGE or (e_open > 0) != (e_now > 0):
            continue
        side_home = e_now > 0
        from .data.books import best_spread
        line, book = best_spread(g.game_id, side_home, cur, nowts)
        row = dict(game_id=g.game_id, created_at=now, model_version=bundle.version,
                   side_team=g.home_team if side_home else g.away_team, side_is_home=int(side_home),
                   home_spread=line, open_home_spread=opn, model_home_spread=round(-em, 1),
                   edge_points=round(abs(em + line), 1), book=book)
        with session() as con:
            con.execute(f"INSERT OR IGNORE INTO early_picks ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
                        tuple(row.values()))
        new.append(dict(row, home=g.home_team, away=g.away_team))
    if not quiet:
        for a in new:
            line = a["home_spread"] if a["side_is_home"] else -a["home_spread"]
            notify(f"Early-line pick: {a['side_team']} {line:+g} ({a['book']})",
                   f"{a['away']} at {a['home']}. Stats model makes it {a['home']} {a['model_home_spread']:+g}, "
                   f"{a['edge_points']:g} pts off the line. Bet it before the line moves.")
    return new


def settle() -> int:
    with session() as con:
        rows = con.execute("""SELECT e.game_id, e.side_is_home, e.home_spread, g.home_score, g.away_score,
                                     g.closing_home_spread FROM early_picks e JOIN games g USING(game_id)
                              WHERE e.settled_at IS NULL AND g.home_score IS NOT NULL""").fetchall()
        for gid, side_home, line, hs, as_, close in rows:
            m = hs - as_ + line
            res = "p" if m == 0 else ("w" if (m > 0) == bool(side_home) else "l")
            con.execute("UPDATE early_picks SET result=?, closing_home_spread=?, settled_at=? WHERE game_id=?",
                        (res, close, _now(), gid))
    return len(rows)


def summary() -> dict:
    a = read_df("SELECT e.*, g.date, g.home_team, g.away_team, g.home_score, g.away_score "
                "FROM early_picks e JOIN games g USING(game_id) ORDER BY e.created_at DESC")
    rec = dict(w=0, l=0, p=0, units=0.0, clv_n=0, moved_our_way=0, clv_points=0.0)
    out = []
    for r in a.itertuples():
        line = r.home_spread if r.side_is_home else -r.home_spread
        item = dict(game_id=r.game_id, date=r.date, home=r.home_team, away=r.away_team, created_at=r.created_at,
                    pick=f"{r.side_team} {line:+g}", edge_points=r.edge_points,
                    model_line=f"{r.home_team} {r.model_home_spread:+g}", result=r.result,
                    book=getattr(r, "book", None) or "DraftKings")
        if r.result in ("w", "l", "p"):
            rec[r.result] += 1
            rec["units"] += (100 / 110) if r.result == "w" else (-1.0 if r.result == "l" else 0.0)
            item["final"] = f"{r.away_team} {int(r.away_score)}, {r.home_team} {int(r.home_score)}"
        if pd.notna(r.closing_home_spread):
            clv = (r.home_spread - r.closing_home_spread) if r.side_is_home else (r.closing_home_spread - r.home_spread)
            item["clv_points"] = round(float(clv), 1)
            rec["clv_n"] += 1
            rec["clv_points"] += float(clv)
            rec["moved_our_way"] += int(clv > 0)
        out.append(item)
    n = rec["w"] + rec["l"]
    rec["pct"] = round(rec["w"] / n, 3) if n else None
    rec["units"] = round(rec["units"], 2)
    rec["avg_clv_points"] = round(rec["clv_points"] / rec["clv_n"], 2) if rec["clv_n"] else None
    rec["moved_our_way_pct"] = round(rec["moved_our_way"] / rec["clv_n"], 3) if rec["clv_n"] else None
    return dict(record=rec, picks=out[:100], min_edge=MIN_EDGE)


def active(game_ids: list[str]) -> dict:
    if not game_ids:
        return {}
    a = read_df(f"SELECT * FROM early_picks WHERE game_id IN ({','.join('?' * len(game_ids))})", game_ids)
    return {r.game_id: dict(side_team=r.side_team, side_is_home=int(r.side_is_home), home_spread=r.home_spread,
                            open_home_spread=r.open_home_spread, model_home_spread=r.model_home_spread,
                            edge_points=r.edge_points, created_at=r.created_at, result=r.result,
                            book=getattr(r, "book", None) or "DraftKings")
            for r in a.itertuples()}
