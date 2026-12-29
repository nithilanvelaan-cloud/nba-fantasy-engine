"""Today's official injury report plus ESPN blurbs, ready for the projections.

Only the OFFICIAL report changes whether someone is expected to play, and only
for the game it names. ESPN text is shown to you but never changes a number.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from src import injury_report, news
from src.player_matcher import normalize_name

SITTING = {"OUT", "DOUBTFUL"}
PLAYING = {"AVAILABLE", "PROBABLE"}


@dataclass
class Updates:
    entries: dict = field(default_factory=dict)   # name -> {game_date: report entry}
    blurbs: dict = field(default_factory=dict)    # name -> ESPN injury blurb
    articles: dict = field(default_factory=dict)  # name -> newest headline
    submitted: set = field(default_factory=set)   # (team, game_date) with a report in
    report_time: str = ""
    report_url: str = ""
    messages: list = field(default_factory=list)

    @property
    def report_label(self) -> str:
        """'Dec 28, 11:45 PM ET'"""
        try:
            when = datetime.fromisoformat(self.report_time)
        except ValueError:
            return ""
        return f"{when:%b} {when.day}, {when:%I:%M %p} ET".replace(", 0", ", ")

    def entry(self, name: str, game_date: str) -> dict | None:
        return self.entries.get(normalize_name(name), {}).get(game_date)

    def newest_entry(self, name: str) -> dict | None:
        found = self.entries.get(normalize_name(name), {})
        return found[max(found)] if found else None

    def out_on(self, team: str, game_date: str) -> set[str]:
        """Normalized names the report rules out for this team's game."""
        return {name for name, days in self.entries.items()
                if (e := days.get(game_date)) and e["team"] == team and e["status"] in SITTING}

    def news_for(self, name: str) -> str:
        key = normalize_name(name)
        blurb = self.blurbs.get(key)
        if blurb and blurb["text"]:
            return f"ESPN ({blurb['date']}): {blurb['text']}"
        article = self.articles.get(key)
        return f"News ({article['date']}): {article['headline']}" if article else ""


def build(report: dict | None, found: dict | None) -> Updates:
    updates = Updates()
    if report:
        for e in report.get("entries", []):
            updates.entries.setdefault(normalize_name(e["name"]), {})[e["game_date"]] = e
        updates.submitted = {(t["team"], t["game_date"]) for t in report.get("submitted", [])}
        updates.report_time = report.get("report_time", "")
        updates.report_url = report.get("url", "")
    if found:
        updates.blurbs = found.get("injuries", {})
        for article in found.get("articles", []):  # newest first
            words = set(normalize_name(f"{article['headline']} {article.get('text', '')}").split())
            for name in article["athletes"]:
                key = normalize_name(name)
                # Skip game recaps and highlight reels that merely tag the player.
                if key and key.split()[-1] in words:
                    updates.articles.setdefault(key, article)
    return updates


def load_updates(force: bool = False) -> Updates:
    """Never raises. A dead feed just leaves that part empty, with a message."""
    messages, report, found = [], None, None
    for name, fetch in (("injury report", injury_report.latest_report),
                        ("news", news.latest_news)):
        try:
            result = fetch(force=force)
        except Exception as error:
            messages.append(f"Couldn't load the {name} ({type(error).__name__}).")
            continue
        if result.message:
            messages.append(result.message)
        if result.ok:
            if name == "news":
                found = result.data
            else:
                report = result.data
    try:
        updates = build(report, found)
    except (KeyError, TypeError, AttributeError):
        updates, messages = Updates(), messages + ["The saved injury data was unreadable."]
    updates.messages = messages
    return updates
