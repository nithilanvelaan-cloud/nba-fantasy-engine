"""The official NBA game-day injury report (a PDF, republished every 15 minutes).

READ-ONLY: GET requests to the NBA's public file server. Never raises.

    python -m src.injury_report     # show the latest report

The PDF is a table. pypdf tells us where on the page each word sits, so we can
put every word back in its column.
"""

from __future__ import annotations

import io
import json
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
from pypdf import PdfReader

from src.adapters.base import CACHE_DIR, Result, _load_cache, _save_cache
from src.player_matcher import normalize_name

URL = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{stamp}.pdf"
CACHE_FILE = CACHE_DIR / "injury_report.json"
EASTERN = ZoneInfo("America/New_York")
TIMEOUT = 8.0
TTL_SECONDS = 15 * 60       # a new report appears every 15 minutes
STALE_HOURS = 36            # older than this says nothing about tonight
MAX_SLOTS = 96              # walk back at most 24 hours of 15-minute slots
TIME_BUDGET = 25.0          # seconds; never let a slow feed freeze the app
RETRY_AFTER_FAILURE = 300   # don't hammer a feed that just failed

STATUSES = ("Out", "Doubtful", "Questionable", "Probable", "Available")
NOT_SUBMITTED = "NOT YET SUBMITTED"
# Left edge of each column, in page points. The header row overrides these.
COLUMNS = {"date": 0, "time": 112, "matchup": 194, "team": 258, "player": 419,
           "status": 579, "reason": 660}
HEADER_WORDS = {"Matchup": "matchup", "Team": "team", "Player": "player",
                "Current": "status", "Reason": "reason"}
ROW_HEIGHT = 17.0           # wrapped reason text sits this close to its row

TEAMS = {
    "atlantahawks": "ATL", "bostonceltics": "BOS", "brooklynnets": "BKN",
    "charlottehornets": "CHA", "chicagobulls": "CHI", "clevelandcavaliers": "CLE",
    "dallasmavericks": "DAL", "denvernuggets": "DEN", "detroitpistons": "DET",
    "goldenstatewarriors": "GSW", "houstonrockets": "HOU", "indianapacers": "IND",
    "laclippers": "LAC", "losangelesclippers": "LAC", "losangeleslakers": "LAL",
    "memphisgrizzlies": "MEM", "miamiheat": "MIA", "milwaukeebucks": "MIL",
    "minnesotatimberwolves": "MIN", "neworleanspelicans": "NOP", "newyorkknicks": "NYK",
    "oklahomacitythunder": "OKC", "orlandomagic": "ORL", "philadelphia76ers": "PHI",
    "phoenixsuns": "PHX", "portlandtrailblazers": "POR", "sacramentokings": "SAC",
    "sanantoniospurs": "SAS", "torontoraptors": "TOR", "utahjazz": "UTA",
    "washingtonwizards": "WAS",
}

_last_failure = 0.0


def report_url(when: datetime) -> str:
    """when is Eastern time on a 15-minute mark: ..._2026-12-28_05_30PM.pdf"""
    return URL.format(stamp=when.strftime("%Y-%m-%d_%I_%M%p"))


def slots(now: datetime, count: int = MAX_SLOTS):
    """15-minute marks in Eastern time, newest first."""
    now = now.astimezone(EASTERN)
    mark = now.replace(minute=now.minute - now.minute % 15, second=0, microsecond=0)
    for step in range(count):
        # Count back in UTC so a daylight-saving change can't skip or repeat a slot.
        yield (mark.astimezone(timezone.utc) - timedelta(minutes=15 * step)).astimezone(EASTERN)


# --- Reading the PDF ---

def pdf_fragments(content: bytes) -> list[list[tuple[float, float, str]]]:
    """One list per page of (x, y, text)."""
    pages = []
    for page in PdfReader(io.BytesIO(content)).pages:
        found: list[tuple[float, float, str]] = []

        def collect(text, cm, tm, font, size, found=found):
            if text.strip():
                x = tm[4] * cm[0] + tm[5] * cm[2] + cm[4]
                y = tm[4] * cm[1] + tm[5] * cm[3] + cm[5]
                found.append((x, y, text.strip()))

        page.extract_text(visitor_text=collect)
        pages.append(found)
    return pages


def _join(words: list[str]) -> str:
    """'Jackson-', 'Davis,' -> 'Jackson-Davis,' but 'Illness', '-', 'Left' stays apart."""
    text = ""
    for word in words:
        glue = "" if not text or (text.endswith("-") and len(text) > 1
                                  and text[-2] != " ") else " "
        text += glue + word
    return text


def _player_name(text: str) -> str:
    """'Pierre Jr.,Jaron' -> 'Jaron Pierre Jr.'"""
    last, comma, first = text.partition(",")
    return f"{first.strip()} {last.strip()}".strip() if comma else text.strip()


def _team_code(text: str) -> str:
    return TEAMS.get(re.sub(r"[^a-z0-9]", "", text.lower()), "")


def parse_pages(pages: list[list[tuple[float, float, str]]]) -> dict:
    """{"entries": [...], "not_submitted": [{"team", "game_date"}], "submitted": [...]}"""
    edges = dict(COLUMNS)
    for x, _, text in (pages[0] if pages else []):
        if text in HEADER_WORDS and 450 < _ < 510:
            edges[HEADER_WORDS[text]] = x - 6
    ordered = sorted(edges.items(), key=lambda item: item[1])

    def column(x: float) -> str:
        return next(name for name, edge in reversed(ordered) if x >= edge)

    entries, waiting, teams_seen = [], [], []
    carry = {"date": "", "time": "", "matchup": "", "team": ""}
    for page in pages:
        header = {round(y) for _, y, text in page if text == "Matchup"}
        cells = [(column(x), x, y, text) for x, y, text in page
                 if 60 < y < 525 and round(y) not in header]
        # A row is wherever a status sits, or a team's "not yet submitted" line.
        anchors = sorted({round(y, 1) for c, _, y, t in cells
                          if c == "status" or (c == "reason" and t == "NOT")}, reverse=True)
        rows: dict[float, dict] = {a: {} for a in anchors}
        for name, x, y, text in sorted(cells, key=lambda c: (-c[2], c[1])):
            if not anchors:
                continue
            anchor = min(anchors, key=lambda a: abs(a - y))
            if abs(anchor - y) <= ROW_HEIGHT:
                rows[anchor].setdefault(name, []).append(text)
        for anchor in anchors:
            row = {name: _join(words) for name, words in rows[anchor].items()}
            if row.get("date"):
                try:
                    carry["date"] = datetime.strptime(row["date"], "%m/%d/%Y").date().isoformat()
                except ValueError:
                    pass
            for name in ("time", "matchup", "team"):
                carry[name] = row.get(name) or carry[name]
            code = _team_code(carry["team"])
            game = {"team": code, "game_date": carry["date"]}
            if row.get("reason") == NOT_SUBMITTED:
                waiting.append(game)
                continue
            status, player = row.get("status", ""), row.get("player", "")
            if status in STATUSES and player and code:
                teams_seen.append(game)
                entries.append({"name": _player_name(player), "status": status.upper(),
                                "reason": row.get("reason", ""), "matchup": carry["matchup"],
                                "game_time": carry["time"], **game})
    submitted = [dict(t) for t in {tuple(sorted(g.items())) for g in teams_seen}]
    return {"entries": entries, "not_submitted": waiting, "submitted": submitted}


# --- Getting the newest one ---

def _download(now: datetime, getter, clock=time.monotonic) -> tuple[dict | None, str]:
    """(report, "") or (None, why)."""
    started, unreachable = clock(), 0
    for when in slots(now):
        if clock() - started > TIME_BUDGET:
            break
        try:
            response = getter(report_url(when), timeout=TIMEOUT)
        except requests.RequestException:
            unreachable += 1
            if unreachable >= 2:
                return None, "Couldn't reach the NBA injury report. Check your connection."
            continue
        if response.status_code in (403, 404):  # not published at that time
            continue
        if response.status_code != 200 or not response.content.startswith(b"%PDF"):
            unreachable += 1
            if unreachable >= 3:
                return None, "The NBA injury report server is having trouble."
            continue
        try:
            report = parse_pages(pdf_fragments(response.content))
        except Exception as error:  # a damaged or redesigned PDF must not crash
            return None, f"Couldn't read the injury report PDF ({type(error).__name__})."
        if not report["entries"] and not report["not_submitted"]:
            return None, "The injury report's layout wasn't recognized."
        report.update(report_time=when.isoformat(), url=report_url(when))
        return report, ""
    return None, "No official injury report has been published in the last day."


def _age_seconds(stamp: str, now: datetime) -> float:
    try:
        return (now - datetime.fromisoformat(stamp)).total_seconds()
    except (TypeError, ValueError):
        return float("inf")


def latest_report(now: datetime | None = None, force: bool = False,
                  cache_file: Path | None = None, getter=None) -> Result:
    """The newest report: saved copy if under 15 minutes old, else downloaded.
    Falls back to the saved copy (if recent enough to matter) when the feed fails."""
    global _last_failure
    now = now or datetime.now(EASTERN)
    cache_file = cache_file or CACHE_FILE
    saved = _load_cache(cache_file)
    saved = saved if isinstance(saved, dict) and "entries" in saved else None
    if saved and not force and _age_seconds(saved.get("fetched_at"), now) < TTL_SECONDS:
        return Result(ok=True, data=saved, from_cache=True)

    if not force and time.monotonic() - _last_failure < RETRY_AFTER_FAILURE and _last_failure:
        report, why = None, "The NBA injury report couldn't be reached a moment ago."
    else:
        try:
            report, why = _download(now, getter or requests.get)
        except Exception as error:  # last safety net
            report, why = None, f"Injury report failed ({type(error).__name__})."
    if report:
        report["fetched_at"] = now.isoformat()
        _save_cache(cache_file, report)
        _last_failure = 0.0
        return Result(ok=True, data=report)
    _last_failure = time.monotonic()
    if saved and _age_seconds(saved.get("report_time"), now) < STALE_HOURS * 3600:
        return Result(ok=True, data=saved, from_cache=True,
                      message=f"{why} Using the last saved injury report.")
    return Result(ok=False, message=why)


def find(entries: list[dict], name: str) -> list[dict]:
    wanted = normalize_name(name)
    return [e for e in entries if normalize_name(e["name"]) == wanted]


def main() -> None:
    result = latest_report(force=True)
    if result.message:
        print(result.message)
    if result.ok:
        print(json.dumps(result.data, indent=1)[:3000])
        print(f"{len(result.data['entries'])} players, from {result.data['url']}")


if __name__ == "__main__":
    main()
