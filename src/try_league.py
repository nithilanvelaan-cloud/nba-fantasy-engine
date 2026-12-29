"""Try connecting your own league from the Terminal (read-only).

    .venv/bin/python -m src.try_league sleeper YOUR_USERNAME [LEAGUE_ID]
    .venv/bin/python -m src.try_league espn LEAGUE_ID [TEAM_ID]
    .venv/bin/python -m src.try_league yahoo-login
    .venv/bin/python -m src.try_league yahoo LEAGUE_ID
    .venv/bin/python -m src.try_league demo
"""

from __future__ import annotations

import sys

from src.adapters.base import LeagueContext, Result
from src.adapters.demo_adapter import load_demo_league


def summary(league: LeagueContext) -> str:
    scoring = (", ".join(f"{k} {v:g}" for k, v in league.scoring.point_weights.items())
               if league.scoring.kind == "points" else ", ".join(league.scoring.categories))
    teams = {t.team_id: t.name for t in league.all_teams}
    lines = [
        f"{league.league_name} ({league.platform}, {league.season})",
        f"Scoring: {league.scoring.kind}: {scoring}",
        f"Slots: {', '.join(league.roster_slots)}",
        f"Waivers: {league.waiver_type} | FAAB left: {league.faab_remaining} | "
        f"Adds left this week: {league.adds_remaining_this_week}",
        f"Teams: {len(league.all_teams)} | Free agents: {len(league.waiver_pool)}",
        f"Opponent: {teams.get(getattr(league.current_matchup, 'opponent_team_id', ''), 'none')}",
        f"Your team: {league.my_team.name}",
    ]
    lines += [f"  {p.lineup_slot or '-':5} {p.name} ({p.nba_team}) {p.injury_status}"
              for p in league.my_team.roster]
    lines += [f"Note: {n}" for n in league.notices]
    return "\n".join(lines)


def show(result: Result) -> None:
    if result.ok:
        print(summary(result.data))
        return
    print(result.message)
    for team_id, name in (result.data or {}).get("teams", []):
        print(f"  {team_id}: {name}")


def main(args: list[str]) -> None:
    command, rest = (args[0].lower(), args[1:]) if args else ("", [])

    if command == "demo":
        print(summary(load_demo_league()))
    elif command == "sleeper" and rest:
        from src.adapters.sleeper_adapter import list_leagues, load_sleeper_league
        if len(rest) > 1:
            show(load_sleeper_league(rest[0], rest[1]))
            return
        found = list_leagues(rest[0])
        if not found.ok:
            print(found.message)
            return
        print("Run again with one of these league IDs:")
        for league in found.data["leagues"]:
            print(f"  {league['league_id']}: {league['name']}")
    elif command == "espn" and rest:
        from src.adapters.espn_adapter import load_espn_league
        show(load_espn_league(rest[0], rest[1] if len(rest) > 1 else None))
    elif command == "yahoo-login":
        from src.adapters.yahoo_adapter import yahoo_finish_login, yahoo_login_url
        url = yahoo_login_url()
        if not url.ok:
            print(url.message)
            return
        print(f"Open this page, approve read access, and copy the code:\n\n{url.data}\n")
        try:
            code = input("Code: ")
        except (EOFError, KeyboardInterrupt):
            print("\nSign-in cancelled.")
            return
        print(yahoo_finish_login(code).message)
    elif command == "yahoo" and rest:
        from src.adapters.yahoo_adapter import load_yahoo_league
        show(load_yahoo_league(rest[0]))
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
