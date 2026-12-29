"""Say exactly what the advisor thinks your league's rules are, so you can check them."""

from __future__ import annotations

from collections import Counter

from src.adapters.base import LeagueContext
from src.advisor import horizon
from src.advisor.scoring_translator import Board

KIND_NAMES = {"points": "Points", "h2h_categories": "Head-to-head categories", "roto": "Roto"}
ORDER = ["PTS", "FGM", "FGA", "FGMI", "FTM", "FTA", "FTMI", "3PM", "3PA", "3PMI", "REB", "OREB",
         "DREB", "AST", "STL", "BLK", "TOV", "DD", "TD"]


def _rank(name: str) -> int:
    return ORDER.index(name) if name in ORDER else len(ORDER)


def formula(league: LeagueContext) -> str:
    scoring = league.scoring
    if scoring.kind == "points":
        names = sorted(scoring.point_weights, key=lambda n: (_rank(n), n))
        if not names:
            return "No point values were found."
        parts = []
        for name in names:
            weight = scoring.point_weights[name]
            sign = "−" if weight < 0 else "+"
            parts.append(f"{sign} {name}×{abs(weight):g}")
        return " ".join(parts).removeprefix("+ ")
    if not scoring.categories:
        return "No categories were found."
    return ", ".join(f"{c} (lower is better)" if c in scoring.lower_is_better else c
                     for c in scoring.categories)


def summarize(league: LeagueContext, board: Board | None) -> dict:
    slots = Counter(league.roster_slots)
    limit = league.weekly_add_limit
    out = {
        "platform": league.platform, "season": league.season,
        "scoring_type": KIND_NAMES.get(league.scoring.kind, league.scoring.kind),
        "formula": formula(league),
        "team_count": league.team_count,
        "roster_slots": ", ".join(f"{name}×{count}" if count > 1 else name
                                  for name, count in slots.items()),
        "active_spots": sum(n for s, n in slots.items() if s not in ("BE", "IR")),
        "bench_spots": slots.get("BE", 0), "ir_slots": slots.get("IR", 0),
        "weekly_add_limit": "none found" if limit is None else limit,
        "adds_left": league.adds_remaining_this_week,
        "waiver_type": league.waiver_type,
        "unsupported": [], "replacement": None, "playoff_weeks": None,
    }
    if board is None:
        return out
    unit = "fantasy points a game" if board.scorer.points else "category score a game"
    out["unsupported"] = board.scorer.unsupported
    out["replacement"] = {
        "value": round(board.ros_replacement, 2), "unit": unit,
        "rostered_spots": board.rostered_spots,
        "free_agent_level": round(board.replacement, 2),
        "depth_level": None if board.depth_level is None else round(board.depth_level, 2),
        "drop_floor": None if board.core_line is None else round(board.core_line, 2),
        "drop_floor_rank": board.core_cut if board.core_line is not None else None,
    }
    window = board.season.window
    if window:
        out["playoff_weeks"] = {"weeks": f"{horizon.PLAYOFF_WEEKS[0]}-{horizon.PLAYOFF_WEEKS[-1]}",
                                "start": window[0].isoformat(), "end": window[1].isoformat()}
    return out
