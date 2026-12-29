"""A built-in practice league that works with no internet and no account.

IMPORTANT: this is SAMPLE DATA, a snapshot that does not update itself.
  * Real: NBA teams, positions, injuries (Sleeper, 2026-12-28) and per-game
    averages from 2026-27 box scores through 2026-12-27,
    including FG% and FT% from actual makes and attempts.
  * Older made-up stats: players with no game yet this season.
  * Made up: the fantasy league itself (rosters, matchup, FAAB, adds).
"""

from __future__ import annotations

from src.adapters.base import LeagueContext, Matchup, Player, ScoringSettings, Team

DEMO_NOTICE = ("Demo Mode: this is sample data. The fantasy league is made up, and "
               "NBA stats and injuries are a saved snapshot.")

ROSTER_SLOTS = ["PG", "SG", "SF", "PF", "C", "G", "F", "UTIL", "BE", "BE", "IR"]
NINE_CATEGORIES = ["FG%", "FT%", "3PM", "PTS", "REB", "AST", "STL", "BLK", "TOV"]
POINT_WEIGHTS = {
    "PTS": 1, "REB": 1, "AST": 2, "STL": 4, "BLK": 4, "TOV": -2,
    "3PM": 1, "FGM": 2, "FGA": -1, "FTM": 1, "FTA": -1,
}
GAMES_PLAYED_THIS_WEEK = 2  # pretend every starter has played twice so far

# Columns: name | NBA team | positions | MIN FGA FG% 3PM FTA FT% REB AST STL BLK TOV
# Points are calculated from the shooting columns so the numbers always agree.
# Each team's rows are listed in ROSTER_SLOTS order (PG first, IR last).
_TEAMS = {
    "Your Demo Team": """
Tyrese Haliburton|IND|PG,SG|26.7 14.0 0.500 2.8 3.6 0.862 3.4 7.9 0.8 0.8 2.0
Desmond Bane|ORL|PG,SG,SF|34.1 14.2 0.451 4.2 3.2 0.884 3.4 3.2 1.0 0.5 1.9
Mikal Bridges|NYK|SG,SF,PF|30.6 11.0 0.442 1.8 0.6 0.722 3.6 3.0 1.1 0.6 1.3
Jaren Jackson Jr.|UTA|PF,C|21.5 10.5 0.452 1.0 3.9 0.744 4.5 1.8 0.8 0.8 1.9
Ivica Zubac|IND|C|26.2 8.6 0.584 0.0 2.7 0.730 10.3 1.9 0.2 0.4 1.7
Austin Reaves|LAL|PG,SG|35.9 17.7 0.478 2.5 7.1 0.886 4.1 5.3 1.0 0.2 3.4
OG Anunoby|NYK|SF,PF|33.2 12.0 0.410 2.1 4.4 0.851 5.4 2.2 1.2 0.9 1.7
Naz Reid|CHA|PF,C|33.3 16.0 0.401 2.4 3.5 0.695 8.7 2.6 0.9 0.6 2.9
Herbert Jones|NOP|SG,SF|23.5 6.2 0.333 0.9 0.8 0.667 2.5 1.4 1.2 0.3 1.3
Coby White|CHA|PG,SG|25.5 14.3 0.413 2.4 4.1 0.942 2.5 4.2 0.8 0.3 2.7
Kristaps Porzingis|GSW|C|28 13.4 .483 2.4 5.2 .810 6.8 2.1 0.7 1.5 1.4""",
    "Rim Runners": """
Trae Young|WAS|PG|34.1 12.6 0.393 2.4 6.0 0.859 2.8 9.1 1.2 0.2 2.8
Dyson Daniels|ATL|PG,SG,SF|32.3 8.5 0.491 0.4 1.5 0.543 8.4 5.7 2.9 0.3 1.5
Kawhi Leonard|TOR|SG,SF,PF|25.8 18.5 0.324 2.0 5.5 1.000 7.5 1.5 3.5 0.5 2.0
Evan Mobley|CLE|PF,C|32.4 11.5 0.535 1.7 4.3 0.567 8.0 3.3 0.5 0.9 1.5
Rudy Gobert|MIN|C|31.0 6.6 0.539 0.0 5.7 0.449 10.6 2.2 0.6 1.0 1.3
Jalen Suggs|ORL|PG,SG|29.1 11.3 0.396 1.7 2.9 0.791 5.5 5.0 1.5 0.3 3.1
Toumani Camara|POR|SG,SF,PF|32.4 11.5 0.436 3.1 1.3 0.767 4.7 1.6 0.9 0.6 1.4
Jarrett Allen|CLE|C|28.2 7.7 0.647 0.1 4.1 0.706 8.4 1.9 0.7 1.2 1.2
Christian Braun|DEN|SG,SF|31.5 9.3 0.509 1.5 1.6 0.804 4.3 2.4 1.6 0.3 1.3
Walker Kessler|LAL|C|31.8 7.6 0.665 0.0 3.5 0.537 11.3 2.0 0.9 2.4 1.6""",
    "Splash Zone": """
Stephen Curry|GSW|PG|28.4 16.8 0.495 4.8 7.2 0.971 4.1 3.9 0.8 0.4 2.1
Klay Thompson|MIA|SG,SF,PF|24.5 11.3 0.413 3.5 1.3 0.878 2.0 2.1 0.5 0.7 0.8
Michael Porter Jr.|NOP|SG,SF,PF|33.2 14.6 0.444 3.0 4.2 0.792 7.1 1.9 1.0 0.3 1.9
Lauri Markkanen|UTA|SF,PF,C|31.5 13.5 0.417 3.6 4.2 0.859 6.1 1.8 0.7 0.6 1.5
Brook Lopez|LAC|C|24.2 9.5 0.503 2.0 2.5 0.772 5.0 1.6 0.6 0.9 1.1
Buddy Hield|CHI|SG|19.2 7.8 0.489 2.6 0.5 0.800 3.2 2.1 0.8 0.2 1.1
Keegan Murray|SAC|SF,PF|30.7 10.5 0.408 1.2 1.4 0.739 4.6 1.5 0.9 0.6 1.2
Tyler Herro|MIL|PG,SG|31.5 16.3 0.439 3.0 4.0 0.850 4.1 4.6 0.8 0.2 2.8
Malik Beasley||SG,SF|27 12.4 .430 3.8 0.8 .680 2.6 1.7 0.9 0.1 0.8
Zach LaVine|SAC|SG,SF|32.0 13.6 0.489 2.7 4.4 0.842 3.7 2.6 1.1 0.5 2.0""",
    "Triple Threats": """
Cade Cunningham|DET|PG|34.8 18.3 0.467 1.9 6.3 0.830 5.1 8.3 1.3 0.9 3.3
Josh Hart|NYK|SG,SF,PF|32.1 7.9 0.392 1.5 1.1 0.621 6.8 4.8 1.3 0.2 1.5
Jalen Johnson|ATL|SF,PF|33.1 15.4 0.474 0.9 5.3 0.786 8.9 6.2 0.8 0.5 3.3
Domantas Sabonis|SAC|PF,C|31.3 9.2 0.616 0.2 3.8 0.757 12.7 4.5 0.6 0.2 3.0
Nikola Jokic|DEN|C|35.7 16.7 0.530 1.3 5.0 0.848 10.0 9.2 1.5 0.8 3.6
James Harden|CLE|PG|34.0 13.1 0.427 2.9 6.1 0.891 4.5 6.7 0.9 0.5 3.1
Scottie Barnes|TOR|SG,SF,PF|34.9 22.1 0.507 0.9 6.4 0.742 6.8 5.5 1.6 1.1 2.8
Alperen Sengun|HOU|PF,C|33.3 15.6 0.558 0.9 6.3 0.739 9.2 7.2 0.9 0.8 2.9
Josh Giddey|CHI|PG,SG|28.7 10.0 0.414 1.1 1.6 0.630 6.7 8.9 0.5 0.5 3.1
Draymond Green|GSW|PF,C|25.9 4.1 0.388 0.6 0.9 0.571 4.5 5.7 0.9 0.7 2.6""",
    "Bucket Getters": """
Shai Gilgeous-Alexander|OKC|PG,SG|34.5 23.4 0.464 2.2 7.9 0.861 4.1 5.2 1.0 1.0 2.2
Devin Booker|PHX|PG,SG|35.1 19.2 0.454 2.2 8.0 0.879 3.1 4.9 1.0 0.2 2.5
Jaylen Brown|PHI|SG,SF,PF|32.3 15.7 0.464 1.5 5.3 0.714 5.6 3.3 1.2 0.4 2.1
Paolo Banchero|ORL|PF|33.8 11.5 0.696 1.5 10.0 0.700 6.5 7.5 1.0 0.0 4.0
Karl-Anthony Towns|NYK|PF,C|33.2 13.6 0.560 1.7 5.4 0.801 13.4 4.0 0.8 0.8 2.8
Jalen Brunson|NYK|PG|35.4 21.0 0.429 2.3 6.6 0.814 3.0 6.1 0.8 0.3 2.3
Jimmy Butler III|GSW|SG,SF,PF|32 11.4 .475 0.6 6.8 .801 5.4 5.4 1.3 0.3 1.5
De'Aaron Fox|SAS|PG|29.7 9.1 0.468 0.9 4.0 0.830 4.0 5.8 0.9 0.4 2.5
DeMar DeRozan|DEN|SG,SF,PF|20.7 7.5 0.410 0.2 4.0 0.865 2.3 2.2 0.7 0.2 1.0
Pascal Siakam|IND|SF,PF,C|31.5 16.4 0.497 1.8 4.9 0.769 5.4 3.5 0.8 0.4 1.8""",
    "Lockdown Crew": """
Luka Dončić|LAL|PG|35.9 25.3 0.457 4.8 9.5 0.853 6.5 7.8 1.7 0.5 4.9
Anthony Edwards|MIN|PG,SG|33.7 26.0 0.481 4.5 5.0 0.750 4.8 3.5 2.0 0.8 3.5
Jayson Tatum|BOS|SF,PF|35.1 20.8 0.432 3.2 7.9 0.829 7.0 6.9 1.1 0.7 3.6
Giannis Antetokounmpo|MIA|PF,C|31.9 17.5 0.597 0.7 9.1 0.612 12.3 5.1 1.0 1.3 3.0
Victor Wembanyama|SAS|C|31.8 21.8 0.522 2.1 8.8 0.799 12.6 2.9 1.4 3.6 2.3
Derrick White|BOS|PG,SG|30.4 11.8 0.423 2.0 2.0 0.898 3.6 5.1 1.2 0.7 1.5
Amen Thompson|HOU|PG,SG,SF|32.5 11.1 0.578 0.6 4.5 0.694 7.0 3.1 0.8 0.6 1.7
Bam Adebayo|MIA|PF,C|33.1 12.8 0.516 1.0 7.1 0.744 8.6 3.5 1.6 0.7 1.6
Ausar Thompson|DET|SG,SF,PF|29.8 8.8 0.527 0.0 2.7 0.718 8.5 5.8 1.5 1.1 2.1
Fred VanVleet|HOU|PG|29.4 10.3 0.410 2.5 1.5 0.763 2.6 5.6 1.5 0.4 1.1""",
}

_WAIVERS = """
Tre Jones|CHI|PG,SG,SF|20.5 8.8 0.511 0.3 3.8 0.864 2.5 4.6 0.9 0.2 1.4
T.J. McConnell|IND|PG|15.2 7.2 0.477 0.1 0.6 0.800 2.3 4.6 1.2 0.2 1.2
Ayo Dosunmu|MIN|PG,SG|33.2 13.9 0.499 2.1 2.1 0.838 4.2 3.7 1.2 0.5 2.2
Keon Ellis|BKN|PG,SG|18.7 4.2 0.352 0.9 0.9 0.741 1.7 1.4 0.8 0.4 0.6
Luke Kennard|PHX|PG,SG,SF|16.9 5.6 0.453 1.4 0.4 0.727 1.7 1.4 0.4 0.0 0.5
Sam Hauser|BOS|SF,PF|20.9 6.2 0.446 2.2 0.2 0.857 2.8 1.4 0.5 0.2 0.2
Royce O'Neale|CHA|SF,PF|18.5 4.3 0.368 1.3 0.4 0.875 2.8 0.7 0.5 0.1 0.6
Kris Dunn|DEN|PG,SG|23.3 5.2 0.439 0.6 0.9 0.815 3.7 3.8 1.9 0.4 1.4
Isaiah Joe|DET|SG,SF|26.8 10.8 0.432 2.9 2.6 0.873 2.3 3.1 1.3 0.2 1.2
Aaron Nesmith|IND|SG,SF|29.0 10.1 0.429 2.0 3.6 0.840 3.4 2.4 0.8 0.3 1.4
Jaden McDaniels|MIN|SF,PF|34.3 13.6 0.524 1.5 1.9 0.833 6.5 3.8 1.3 0.8 2.3
Dean Wade|PHI|SF,PF|25.5 3.6 0.438 1.1 0.8 0.667 4.2 1.8 1.1 0.5 0.3
Santi Aldama|DAL|SF,PF|17.4 5.6 0.504 1.0 1.3 0.778 3.6 1.4 0.5 0.2 1.0
Isaiah Stewart|MEM|PF,C|18.8 7.6 0.528 0.8 1.8 0.840 4.4 0.6 0.3 1.1 1.1
Daniel Gafford|DAL|C|24.9 6.2 0.684 0.3 2.7 0.617 6.4 2.1 1.0 1.4 1.5
Goga Bitadze|ORL|C|18.9 3.8 0.628 0.0 1.5 0.632 6.1 0.9 0.3 1.1 0.8
Clint Capela|HOU|C|11.4 2.1 0.593 0.0 0.2 0.333 4.5 1.0 0.5 0.7 0.5
Jaylin Williams|OKC|PF,C|17.3 3.9 0.191 0.7 0.8 0.700 4.1 1.4 0.4 0.2 0.8
Kevin Huerter|DET|SG,SF|27.1 9.0 0.450 1.5 1.2 0.750 3.1 3.3 0.8 0.7 1.6
Scoot Henderson|POR|PG,SG|25.5 10.3 0.366 1.6 3.1 0.790 2.7 2.0 0.8 0.2 1.9"""

# Sleeper's injury report, saved 2026-12-28.
_INJURIES = {
    "Tyrese Haliburton": "OUT",
    "Naz Reid": "QUESTIONABLE",
    "Coby White": "OUT",
    "Kristaps Porzingis": "OUT",
    "Kawhi Leonard": "OUT",
    "Stephen Curry": "OUT",
    "Keegan Murray": "OUT",
    "Cade Cunningham": "OUT",
    "Jalen Johnson": "OUT",
    "Scottie Barnes": "OUT",
    "Draymond Green": "OUT",
    "Paolo Banchero": "OUT",
    "Jimmy Butler III": "OUT",
    "De'Aaron Fox": "OUT",
    "DeMar DeRozan": "OUT",
    "Pascal Siakam": "QUESTIONABLE",
    "Luka Dončić": "QUESTIONABLE",
    "Anthony Edwards": "OUT",
    "Victor Wembanyama": "QUESTIONABLE",
    "Goga Bitadze": "OUT",
    "Jaylin Williams": "OUT",
}


def _build_players(rows: str, id_prefix: str, slots: list[str] | None) -> list[Player]:
    players = []
    for i, row in enumerate(rows.strip().splitlines()):
        name, nba_team, positions, numbers = row.split("|")
        minutes, fga, fg_pct, threes, fta, ft_pct, reb, ast, stl, blk, tov = map(float, numbers.split())
        fgm, ftm = fga * fg_pct, fta * ft_pct
        players.append(Player(
            player_id=f"{id_prefix}-{i + 1}",
            name=name,
            nba_team=nba_team,
            positions=positions.split(","),
            injury_status=_INJURIES.get(name, "ACTIVE"),
            lineup_slot=slots[i] if slots else None,
            stats={
                "MIN": minutes, "FGM": round(fgm, 2), "FGA": fga, "FG%": fg_pct,
                "3PM": threes, "FTM": round(ftm, 2), "FTA": fta, "FT%": ft_pct,
                # Every made shot is worth 2, plus 1 extra for each three.
                "PTS": round(2 * fgm + threes + ftm, 1),
                "REB": reb, "AST": ast, "STL": stl, "BLK": blk, "TOV": tov,
            },
        ))
    return players


def _week_totals(team: Team) -> dict[str, float]:
    """Add up what a team's healthy starters have produced so far this week."""
    active = [p for p in team.starters if p.injury_status != "OUT"]
    counting = ["PTS", "REB", "AST", "STL", "BLK", "TOV", "3PM", "FGM", "FGA", "FTM", "FTA"]
    totals = {key: GAMES_PLAYED_THIS_WEEK * sum(p.stat(key) for p in active) for key in counting}
    # Team percentages come from total makes and attempts, not averaged percentages.
    totals["FG%"] = totals["FGM"] / totals["FGA"] if totals["FGA"] else 0.0
    totals["FT%"] = totals["FTM"] / totals["FTA"] if totals["FTA"] else 0.0
    return totals


def load_demo_league(scoring_kind: str = "points") -> LeagueContext:
    """Build the demo league. scoring_kind is "points" or "h2h_categories" (9-Cat).

    Anything else falls back to points, with a notice instead of a crash.
    """
    notices = [DEMO_NOTICE]
    if scoring_kind not in ("points", "h2h_categories"):
        notices.append("That scoring type isn't available in Demo Mode, so we're using Points.")
        scoring_kind = "points"

    teams = [
        Team(team_id=str(n), name=name, roster=_build_players(rows, f"demo-{n}", ROSTER_SLOTS))
        for n, (name, rows) in enumerate(_TEAMS.items(), start=1)
    ]
    my_team, opponent = teams[0], teams[1]
    mine, theirs = _week_totals(my_team), _week_totals(opponent)

    matchup = Matchup(week=10, opponent_team_id=opponent.team_id)
    if scoring_kind == "points":
        scoring = ScoringSettings(kind="points", point_weights=dict(POINT_WEIGHTS))
        matchup.my_score = round(sum(mine[k] * w for k, w in POINT_WEIGHTS.items()), 1)
        matchup.opponent_score = round(sum(theirs[k] * w for k, w in POINT_WEIGHTS.items()), 1)
    else:
        scoring = ScoringSettings(kind="h2h_categories", categories=list(NINE_CATEGORIES),
                                  lower_is_better={"TOV"})
        matchup.my_categories = {c: round(mine[c], 3) for c in NINE_CATEGORIES}
        matchup.opponent_categories = {c: round(theirs[c], 3) for c in NINE_CATEGORIES}

    return LeagueContext(
        platform="demo",
        league_id="demo",
        league_name="Demo League (Sample Data)",
        season="2026-27",
        scoring=scoring,
        roster_slots=list(ROSTER_SLOTS),
        waiver_type="faab",
        faab_remaining=63.0,
        adds_remaining_this_week=3,
        weekly_add_limit=4,
        my_team=my_team,
        all_teams=teams,
        current_matchup=matchup,
        waiver_pool=_build_players(_WAIVERS, "demo-fa", None),
        is_demo=True,
        notices=notices,
    )
