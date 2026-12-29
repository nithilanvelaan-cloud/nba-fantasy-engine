"""LOCAL-ONLY script: save Sleeper's public player list, which has positions.

    python -m src.fetch_positions

One read-only GET. It saves data/player_cache.json, the same file the Sleeper
adapter uses. Sleeper asks apps to download it at most once a day.
"""

from __future__ import annotations

from src.adapters.sleeper_adapter import API, PLAYER_CACHE
from src.adapters.base import safe_get


def main() -> None:
    result = safe_get(f"{API}/players/nba", "Sleeper", cache_file=PLAYER_CACHE, timeout=30)
    if not result.ok:
        raise SystemExit(result.message)
    print(result.message or f"Saved {len(result.data)} players to {PLAYER_CACHE}")


if __name__ == "__main__":
    main()
