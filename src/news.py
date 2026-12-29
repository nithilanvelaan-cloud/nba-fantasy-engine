"""ESPN's public NBA news and injury blurbs. READ-ONLY (GET) and never raises."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

from src.adapters.base import CACHE_DIR, Result, _load_cache, _save_cache
from src.player_matcher import normalize_name

HOSTS = ("https://site.web.api.espn.com", "https://site.api.espn.com")  # second is backup
PATH = "/apis/site/v2/sports/basketball/nba/"
CACHE_FILE = CACHE_DIR / "news.json"
TIMEOUT = 8.0
TTL = timedelta(minutes=30)
STALE = timedelta(days=3)
SNIPPET = 220  # characters


def _get(endpoint: str, getter, params: dict | None = None):
    """The first host that answers with JSON, or None."""
    for host in HOSTS:
        try:
            response = getter(host + PATH + endpoint, params=params, timeout=TIMEOUT)
            if response.status_code == 200:
                data = response.json()
                if isinstance(data, dict):
                    return data
        except (requests.RequestException, ValueError):
            continue
    return None


def _clip(text) -> str:
    text = " ".join(str(text or "").split()).lstrip("— ")
    return text if len(text) <= SNIPPET else text[:SNIPPET].rsplit(" ", 1)[0] + "…"


def parse_news(data) -> list[dict]:
    out = []
    for article in (data or {}).get("articles") or []:
        try:
            names = [c["description"] for c in article.get("categories") or []
                     if c.get("type") == "athlete" and c.get("description")]
            out.append({"headline": _clip(article["headline"]),
                        "text": _clip(article.get("description")),
                        "date": str(article.get("published") or "")[:10],
                        "athletes": names})
        except (AttributeError, KeyError, TypeError):
            continue
    return out


def parse_injuries(data) -> dict[str, dict]:
    """{normalized name: {"status", "text", "date"}}"""
    out = {}
    for team in (data or {}).get("injuries") or []:
        for entry in (team or {}).get("injuries") or []:
            try:
                name = normalize_name(entry["athlete"]["displayName"])
                out[name] = {"status": str(entry.get("status") or ""),
                             "text": _clip(entry.get("shortComment")),
                             "date": str(entry.get("date") or "")[:10]}
            except (AttributeError, KeyError, TypeError):
                continue
    return out


def latest_news(now: datetime | None = None, force: bool = False,
                cache_file: Path | None = None, getter=None) -> Result:
    """data = {"articles": [...], "injuries": {...}, "fetched_at"}."""
    now = now or datetime.now(timezone.utc)
    cache_file = cache_file or CACHE_FILE
    saved = _load_cache(cache_file)
    try:
        age = now - datetime.fromisoformat(saved["fetched_at"])
    except (KeyError, TypeError, ValueError):
        saved, age = None, STALE * 2
    if saved and not force and age < TTL:
        return Result(ok=True, data=saved, from_cache=True)
    try:
        getter = getter or requests.get
        news = _get("news", getter, {"limit": 50})
        injuries = _get("injuries", getter)
        if news is not None or injuries is not None:
            data = {"articles": parse_news(news), "injuries": parse_injuries(injuries),
                    "fetched_at": now.isoformat()}
            _save_cache(cache_file, data)
            return Result(ok=True, data=data)
    except Exception:  # last safety net
        pass
    if saved and age < STALE:
        return Result(ok=True, data=saved, from_cache=True,
                      message="ESPN news couldn't be reached. Using saved news.")
    return Result(ok=False, message="ESPN news couldn't be reached.")
