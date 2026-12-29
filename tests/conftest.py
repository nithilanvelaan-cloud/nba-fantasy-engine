"""Shared safety net: tests behave the same in any season and never read or write
your real live-feed caches."""

from datetime import date

import pytest

from src import injury_report, news, season


@pytest.fixture(autouse=True)
def pinned_season(monkeypatch):
    """The committed sample data is from 2026-27."""
    monkeypatch.setattr(season, "today", lambda: date(2026, 12, 28))


@pytest.fixture(autouse=True)
def private_live_caches(monkeypatch, tmp_path):
    monkeypatch.setattr(injury_report, "CACHE_FILE", tmp_path / "injury_report.json")
    monkeypatch.setattr(news, "CACHE_FILE", tmp_path / "news.json")
    monkeypatch.setattr(injury_report, "_last_failure", 0.0)
