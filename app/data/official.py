"""The NBA's official injury report (the PDF teams must file), next to ESPN's.

Teams file it for every game, the league posts it every 15 minutes on game
days, and it uses the real game statuses: Out, Doubtful, Questionable,
Probable, Available. When a team has filed for a game, its list replaces
ESPN's for that game: Out/Doubtful count as out, Questionable stays
questionable, Probable/Available (and anyone not listed) are playing.
G League assignments are left out. Teams that haven't filed yet, and games
past the report, keep ESPN's list.

If the PDF can't be downloaded or read, the app carries on with ESPN alone
and says why in data/update.log and on the History tab's status line.
"""
from __future__ import annotations

import io
import json
import logging
import re
import urllib.request
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from ..config import DATA_DIR

log = logging.getLogger("official")
URL = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{d}_{hm}.pdf"
ET = ZoneInfo("America/New_York")
STATUS_FILE = DATA_DIR / "official_report_status.json"
LOOKBACK_HOURS = 8

# team names as the report prints them -> app abbreviations
TEAM_NAMES = {
    "Atlanta Hawks": "ATL", "Boston Celtics": "BOS", "Brooklyn Nets": "BKN", "Charlotte Hornets": "CHA",
    "Chicago Bulls": "CHI", "Cleveland Cavaliers": "CLE", "Dallas Mavericks": "DAL", "Denver Nuggets": "DEN",
    "Detroit Pistons": "DET", "Golden State Warriors": "GSW", "Houston Rockets": "HOU", "Indiana Pacers": "IND",
    "LA Clippers": "LAC", "Los Angeles Clippers": "LAC", "Los Angeles Lakers": "LAL", "Memphis Grizzlies": "MEM",
    "Miami Heat": "MIA", "Milwaukee Bucks": "MIL", "Minnesota Timberwolves": "MIN", "New Orleans Pelicans": "NOP",
    "New York Knicks": "NYK", "Oklahoma City Thunder": "OKC", "Orlando Magic": "ORL", "Philadelphia 76ers": "PHI",
    "Phoenix Suns": "PHX", "Portland Trail Blazers": "POR", "Sacramento Kings": "SAC", "San Antonio Spurs": "SAS",
    "Toronto Raptors": "TOR", "Utah Jazz": "UTA", "Washington Wizards": "WAS",
}
_SQUASHED = {k.replace(" ", "").lower(): v for k, v in TEAM_NAMES.items()}
STATUSES = {"out": "OUT", "doubtful": "OUT", "questionable": "QUESTIONABLE",
            "probable": "AVAILABLE", "available": "AVAILABLE"}
HEADERS = ("Game Date", "Game Time", "Matchup", "Team", "Player Name", "Current Status", "Reason")


def team_abbr(name: str) -> str | None:
    return _SQUASHED.get(re.sub(r"\s+", "", name or "").lower())


def player_name(last_first: str) -> str:
    """'Jackson Jr., Jaren' -> 'Jaren Jackson Jr.'"""
    if "," not in last_first:
        return last_first.strip()
    last, first = last_first.split(",", 1)
    m = re.match(r"^(.*?)\s+(Jr\.?|Sr\.?|II|III|IV)$", last.strip())
    if m:
        return f"{first.strip()} {m.group(1)} {m.group(2)}"
    return f"{first.strip()} {last.strip()}"


def _columns(words):
    """x positions where each column starts, from the header row."""
    starts = {}
    for i, w in enumerate(words):
        for h in HEADERS:
            first = h.split()[0]
            if w["text"] == first and h not in starts:
                rest = h.split()[1:]
                nxt = [x["text"] for x in words[i + 1:i + 1 + len(rest)]]
                if nxt == rest and all(abs(x["top"] - w["top"]) < 2 for x in words[i + 1:i + 1 + len(rest)]):
                    starts[h] = w["x0"] - 2
    return starts if len(starts) == len(HEADERS) else None


def parse_pdf(data: bytes) -> dict:
    """-> {report_time, rows: [dict(date, team, player, status, reason)], filed: {(date, team)}, not_filed}"""
    import pdfplumber                                  # loaded only when a report is read
    rows, filed, not_filed = [], set(), set()
    report_time = None
    cur = dict(date=None, time=None, matchup=None, team=None)
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        cols = None
        for page in pdf.pages:
            words = page.extract_words(x_tolerance=1)
            if report_time is None:
                txt = " ".join(w["text"] for w in words[:12])
                m = re.search(r"Injury Report:\s*(\d{2}/\d{2}/\d{2})\s+(\d{1,2}:\d{2})\s*(AM|PM)", txt)
                if m:
                    report_time = datetime.strptime(" ".join(m.groups()), "%m/%d/%y %I:%M %p").replace(tzinfo=ET)
            cols = _columns(words) or cols
            if not cols:
                continue
            head_top = max((w["top"] for w in words if w["text"] == "Reason"), default=0)
            edges = sorted(cols.values())
            names = [h for h, _ in sorted(cols.items(), key=lambda kv: kv[1])]

            def col(x):
                i = max((k for k, e in enumerate(edges) if x >= e), default=0)
                return names[i]
            lines = {}
            for w in words:
                if w["top"] <= head_top + 2 or re.match(r"^Page$", w["text"]):
                    continue
                key = round(w["top"])
                k = next((t for t in lines if abs(t - key) <= 2), key)
                lines.setdefault(k, []).append(w)
            players, frags = [], []
            for top in sorted(lines):
                cells = {}
                for w in sorted(lines[top], key=lambda w: w["x0"]):
                    cells.setdefault(col(w["x0"]), []).append(w["text"])
                cells = {k: " ".join(v) for k, v in cells.items()}
                if re.match(r"^Page \d+ of \d+$", " ".join(cells.values())) or "of" in cells.get("Player Name", "") and re.match(r"^\d+ of \d+$", cells.get("Player Name", "")):
                    continue
                if cells.get("Game Date"):
                    cur["date"] = cells["Game Date"]
                if cells.get("Game Time"):
                    cur["time"] = cells["Game Time"]
                if cells.get("Matchup"):
                    cur["matchup"] = cells["Matchup"]
                if cells.get("Team"):
                    cur["team"] = team_abbr(cells["Team"])
                reason = cells.get("Reason", "")
                if "NOT YET SUBMITTED" in reason.upper().replace("  ", " "):
                    not_filed.add((cur["date"], cur["team"]))
                    continue
                if cells.get("Player Name") and cells.get("Current Status"):
                    filed.add((cur["date"], cur["team"]))
                    players.append(dict(top=top, date=cur["date"], team=cur["team"], matchup=cur["matchup"],
                                        player=player_name(cells["Player Name"]),
                                        raw_status=cells["Current Status"], reason=[(top, reason)] if reason else []))
                elif reason:
                    frags.append((top, reason, cur["team"]))
            for top, text, team in frags:          # wrapped reasons sit just above/below their player
                near = [p for p in players if p["team"] == team] or players
                if near:
                    p = min(near, key=lambda p: abs(p["top"] - top))
                    p["reason"].append((top, text))
            for p in players:
                p["reason"] = " ".join(t for _, t in sorted(p["reason"])).replace("/ ", "/").strip()
                st = STATUSES.get(p["raw_status"].strip().lower())
                if st is None or not p["team"] or not p["date"]:
                    continue
                rows.append(dict(date=datetime.strptime(p["date"], "%m/%d/%Y").date().isoformat(),
                                 team=p["team"], player=p["player"], status=st,
                                 raw_status=p["raw_status"].strip(), reason=p["reason"]))
    iso = lambda s: {(datetime.strptime(d, "%m/%d/%Y").date().isoformat(), t) for d, t in s if d and t}
    return dict(report_time=report_time.isoformat() if report_time else None, rows=rows,
                filed=iso(filed), not_filed=iso(not_filed))


def _status(**kw):
    try:
        STATUS_FILE.write_text(json.dumps(kw, indent=1))
    except OSError:
        pass


def status() -> dict:
    try:
        return json.loads(STATUS_FILE.read_text())
    except Exception:
        return {}


def report_urls(now: datetime | None = None):
    """Newest-first URLs for the last LOOKBACK_HOURS of 15-minute report slots (ET)."""
    t = (now or datetime.now(timezone.utc)).astimezone(ET)
    t = t.replace(minute=t.minute - t.minute % 15, second=0, microsecond=0)
    for i in range(LOOKBACK_HOURS * 4):
        s = t - timedelta(minutes=15 * i)
        hm = s.strftime("%I_%M%p")                     # e.g. 12_00AM (seen), 07_30PM
        yield URL.format(d=s.strftime("%Y-%m-%d"), hm=hm), s
        if hm.startswith("0"):                          # in case single-digit hours aren't padded
            yield URL.format(d=s.strftime("%Y-%m-%d"), hm=hm[1:]), s


def latest(now: datetime | None = None, get=None) -> dict | None:
    """Download and read the newest official report. None (and a logged reason) if unavailable."""
    def _get(url):
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (nba-predictor)"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.read()
    get = get or _get
    last_err = None
    for url, slot in report_urls(now):
        try:
            data = get(url)
        except Exception as e:
            last_err = e
            if "404" in str(e) or "403" in str(e):
                continue
            break                                       # network down: don't hammer
        try:
            rep = parse_pdf(data)
        except ImportError:
            _status(ok=False, error="pdfplumber isn't installed (run start.bat once)", url=url)
            return None
        except Exception as e:
            _status(ok=False, error=f"couldn't read {url.rsplit('/', 1)[-1]}: {e!r}"[:300], url=url)
            return None
        if not rep["rows"] and not rep["not_filed"]:
            _status(ok=False, error=f"{url.rsplit('/', 1)[-1]} had no rows", url=url)
            return None
        rep["url"] = url
        _status(ok=True, url=url, report_time=rep["report_time"], players=len(rep["rows"]),
                teams_filed=len(rep["filed"]), checked_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        return rep
    _status(ok=False, error=f"no report found in the last {LOOKBACK_HOURS} hours ({last_err!r})"[:300])
    return None
