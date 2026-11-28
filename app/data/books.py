"""Caesars lines from The Odds API (the-odds-api.com), next to ESPN's DraftKings.

Off until a key is saved: put the key from the-odds-api.com (free plan:
500 credits a month) in data/odds_api_key.txt, or set ODDS_API_KEY. data/ is
never published, so the key stays on that PC.

Each fetch asks for Caesars spreads and totals for every upcoming NBA game in
one request (2 credits). To stay inside the free plan it fetches at most every
FETCH_EVERY_MIN minutes, only between 7 AM and 7 PM, and stops for the month
when fewer than RESERVE credits are left: about 13 credits a day, ~400 a month.

Lines land in the book_lines table (one row per game and book). The app shows
them on each game card, and injury-alert and early-line picks take the better
of the DraftKings and Caesars numbers for the side they pick.
"""
from __future__ import annotations

import json
import logging
import os
import urllib.parse
import urllib.request
from datetime import datetime, timedelta

import pandas as pd

from ..config import DATA_DIR
from ..db import read_df, session

log = logging.getLogger("books")
KEY_FILE = DATA_DIR / "odds_api_key.txt"
STATUS_FILE = DATA_DIR / "odds_api_status.json"
URL = "https://api.the-odds-api.com/v4/sports/basketball_nba/odds/"
BOOK = "caesars"
BOOK_LABEL = "Caesars"
FETCH_EVERY_MIN = 110        # ~6 fetches a day x 2 credits
HOURS = (7, 19)              # local hours a fetch may start (picks go out in the morning)
RESERVE = 20                 # stop when this few credits are left
FRESH_MIN = 150              # a line older than this isn't used for picks

# The Odds API team names -> app abbreviations
NAMES = {
    "Atlanta Hawks": "ATL", "Boston Celtics": "BOS", "Brooklyn Nets": "BKN", "Charlotte Hornets": "CHA",
    "Chicago Bulls": "CHI", "Cleveland Cavaliers": "CLE", "Dallas Mavericks": "DAL", "Denver Nuggets": "DEN",
    "Detroit Pistons": "DET", "Golden State Warriors": "GSW", "Houston Rockets": "HOU", "Indiana Pacers": "IND",
    "Los Angeles Clippers": "LAC", "LA Clippers": "LAC", "Los Angeles Lakers": "LAL", "Memphis Grizzlies": "MEM",
    "Miami Heat": "MIA", "Milwaukee Bucks": "MIL", "Minnesota Timberwolves": "MIN", "New Orleans Pelicans": "NOP",
    "New York Knicks": "NYK", "Oklahoma City Thunder": "OKC", "Orlando Magic": "ORL", "Philadelphia 76ers": "PHI",
    "Phoenix Suns": "PHX", "Portland Trail Blazers": "POR", "Sacramento Kings": "SAC", "San Antonio Spurs": "SAS",
    "Toronto Raptors": "TOR", "Utah Jazz": "UTA", "Washington Wizards": "WAS",
}


def api_key() -> str | None:
    k = os.environ.get("ODDS_API_KEY")
    if not k and KEY_FILE.exists():
        k = KEY_FILE.read_text(encoding="utf-8").strip()
    return k or None


def status() -> dict:
    try:
        return json.loads(STATUS_FILE.read_text())
    except Exception:
        return {}


def _save_status(**kw):
    st = status()
    st.update(kw)
    try:
        STATUS_FILE.write_text(json.dumps(st, indent=1))
    except OSError:
        pass


def _due(now: datetime) -> bool:
    if not (HOURS[0] <= now.hour < HOURS[1]):
        return False
    st = status()
    rem = st.get("remaining")
    month = now.strftime("%Y-%m")
    if rem is not None and rem < RESERVE and st.get("month") == month:
        return False                                   # quota resets monthly
    last = st.get("last_fetch")
    return not last or now - datetime.fromisoformat(last) >= timedelta(minutes=FETCH_EVERY_MIN)


def parse(events: list, games: pd.DataFrame, now_utc: pd.Timestamp | None = None) -> list[tuple]:
    """Odds API events -> book_lines rows, matched to our games by teams and date."""
    g = games[games.home_score.isna()].copy()
    g["tip"] = pd.to_datetime(g.tip_time, utc=True, errors="coerce")
    now_utc = now_utc or pd.Timestamp.now(tz="UTC")
    now = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = []
    for ev in events or []:
        h, a = NAMES.get(ev.get("home_team")), NAMES.get(ev.get("away_team"))
        start = pd.to_datetime(ev.get("commence_time"), utc=True, errors="coerce")
        if not h or not a or pd.isna(start) or start <= now_utc:
            continue                                   # started games: in-game odds, never used
        m = g[(g.home_team == h) & (g.away_team == a) & ((g.tip - start).abs() < pd.Timedelta(hours=18))]
        if m.empty:
            continue
        gid = m.game_id.iat[0]
        for bk in ev.get("bookmakers") or []:
            if bk.get("key") != BOOK:
                continue
            spread = sp_price = sa_price = total = o_price = u_price = None
            for mk in bk.get("markets") or []:
                outs = {o.get("name"): o for o in mk.get("outcomes") or []}
                if mk.get("key") == "spreads":
                    ho, ao = outs.get(ev["home_team"]), outs.get(ev["away_team"])
                    if ho and ho.get("point") is not None:
                        spread, sp_price = float(ho["point"]), ho.get("price")
                        sa_price = ao.get("price") if ao else None
                elif mk.get("key") == "totals":
                    ov, un = outs.get("Over"), outs.get("Under")
                    if ov and ov.get("point") is not None:
                        total, o_price = float(ov["point"]), ov.get("price")
                        u_price = un.get("price") if un else None
            if spread is not None or total is not None:
                rows.append((gid, BOOK, spread, sp_price, sa_price, total, o_price, u_price, now))
    return rows


def store(rows: list[tuple]) -> int:
    if not rows:
        return 0
    with session() as con:
        con.executemany("INSERT OR REPLACE INTO book_lines (game_id, book, home_spread, home_spread_price, "
                        "away_spread_price, total, over_price, under_price, fetched_at) VALUES (?,?,?,?,?,?,?,?,?)",
                        rows)
    return len(rows)


def refresh(games: pd.DataFrame | None = None, force: bool = False, now: datetime | None = None,
            fetch=None) -> dict:
    """Fetch Caesars lines if a key is saved and a fetch is due. Never raises."""
    key = api_key()
    if not key:
        return dict(status="off")
    now = now or datetime.now()
    if not force and not _due(now):
        return dict(status="not due")
    try:
        if games is None:
            games = read_df("SELECT * FROM games WHERE home_score IS NULL")
        q = urllib.parse.urlencode(dict(apiKey=key, bookmakers=BOOK, markets="spreads,totals",
                                        oddsFormat="american", dateFormat="iso"))
        if fetch is None:
            req = urllib.request.Request(f"{URL}?{q}", headers={"User-Agent": "nba-predictor"})
            with urllib.request.urlopen(req, timeout=30) as r:
                events, hdr = json.load(r), dict(r.headers)
        else:
            events, hdr = fetch(f"{URL}?{q}")
        rem = hdr.get("x-requests-remaining") or hdr.get("X-Requests-Remaining")
        n = store(parse(events, games))
        _save_status(last_fetch=now.isoformat(timespec="seconds"), month=now.strftime("%Y-%m"),
                     remaining=int(float(rem)) if rem is not None else None, games=n, error=None)
        return dict(status="ok", games=n, remaining=rem)
    except Exception as e:
        msg = str(e)
        if "401" in msg:
            msg = "the API key was rejected (check data\\odds_api_key.txt)"
        log.warning("Caesars lines unavailable: %s", msg)
        _save_status(last_fetch=now.isoformat(timespec="seconds"), error=msg[:200])
        return dict(status="failed", error=msg)


def lines_for(game_ids: list[str]) -> dict:
    """{game_id: {home_spread, total, prices, fetched_at}} for Caesars."""
    if not game_ids:
        return {}
    try:
        d = read_df(f"SELECT * FROM book_lines WHERE book = ? AND game_id IN ({','.join('?' * len(game_ids))})",
                    [BOOK, *game_ids])
    except Exception:
        return {}
    out = {}
    for r in d.itertuples():
        num = lambda v: None if pd.isna(v) else float(v)
        out[r.game_id] = dict(book=BOOK_LABEL, home_spread=num(r.home_spread), total=num(r.total),
                              home_spread_price=num(r.home_spread_price), away_spread_price=num(r.away_spread_price),
                              over_price=num(r.over_price), under_price=num(r.under_price), fetched_at=r.fetched_at)
    return out


def best_spread(game_id: str, side_is_home: bool, dk_home_spread: float,
                now_utc: pd.Timestamp | None = None) -> tuple[float, str]:
    """The better number for the side we're picking: (home_spread, book label).
    Higher is better for the home side (fewer points laid / more received)."""
    ln = lines_for([game_id]).get(game_id, {})
    c = ln.get("home_spread")
    age = (now_utc or pd.Timestamp.now(tz="UTC")) - pd.to_datetime(ln.get("fetched_at"), utc=True, errors="coerce")
    if c is None or pd.isna(age) or age > pd.Timedelta(minutes=FRESH_MIN):
        return dk_home_spread, "DraftKings"
    better = c > dk_home_spread if side_is_home else c < dk_home_spread
    return (c, BOOK_LABEL) if better else (dk_home_spread, "DraftKings")
