import pandas as pd
import isodate
from collections import defaultdict


def _parse_clock(d):
    return isodate.parse_duration(d).total_seconds()


def _total_game_time(clock_seconds, period):
    QUARTER = 12 * 60
    OT = 5 * 60
    if period <= 4:
        return (period - 1) * QUARTER + (QUARTER - clock_seconds)
    ot_period = period - 4
    return 4 * QUARTER + (ot_period - 1) * OT + (OT - clock_seconds)


def _player_swap(description):
    before, after = description.split(" FOR ")
    sub_in = before.replace("SUB: ", "").strip()
    sub_out = after.strip()
    return sub_in, sub_out


def track_lineups(pbp: pd.DataFrame, home_team: str, away_team: str) -> pd.DataFrame:
    pbp = pbp.copy()

    pbp["clock_seconds"] = pbp["clock"].apply(_parse_clock)
    pbp["game_time_seconds"] = pbp.apply(
        lambda r: _total_game_time(r["clock_seconds"], r["period"]), axis=1
    )

    # Sort chronologically so lineup state is always updated before the plays
    # that follow. Stable sort preserves API row order within the same timestamp.
    pbp = pbp.sort_values("game_time_seconds", kind="stable", na_position="last")
    pbp = pbp.reset_index(drop=True)

    # Pass 1: deduce starters
    # A player is a starter candidate if they appear as sub_out before ever
    # being seen as sub_in. When the API omits a substitution event the affected
    # player appears as sub_out without a prior sub_in, producing a false
    # candidate. Guard against this by recording the first sub_out time for each
    # candidate and, if a team ends up with more than 5, keeping only the 5 who
    # rotated off earliest (real starters rotate first; falsely-included bench
    # players appear much later in the game).
    first_seen_as_in = defaultdict(set)
    starter_first_time: dict[str, dict[str, float]] = defaultdict(dict)

    for _, row in pbp[pbp["actionType"] == "Substitution"].iterrows():
        team = row["teamTricode"]
        desc = row["description"]
        if desc.startswith("SUB: ") and " FOR " in desc:
            sub_in, sub_out = _player_swap(desc)
            first_seen_as_in[team].add(sub_in)
            if sub_out not in first_seen_as_in[team] and sub_out not in starter_first_time[team]:
                starter_first_time[team][sub_out] = float(row["game_time_seconds"])

    starters: dict[str, set] = defaultdict(set)
    for team, candidates in starter_first_time.items():
        ordered = sorted(candidates, key=lambda p: candidates[p])
        starters[team] = set(ordered[:5])

    # Pass 2: simulate lineup changes, tracking both teams simultaneously
    on_court_state = {team: set(players) for team, players in starters.items()}
    home_lineups = []
    away_lineups = []

    for _, row in pbp.iterrows():
        team = row["teamTricode"]
        desc = row["description"]

        if team not in on_court_state:
            on_court_state[team] = set()

        if row["actionType"] == "Substitution" and desc.startswith("SUB: ") and " FOR " in desc:
            sub_in, sub_out = _player_swap(desc)
            on_court_state[team].discard(sub_out)
            on_court_state[team].add(sub_in)

        home_lineups.append(set(on_court_state.get(home_team, set())))
        away_lineups.append(set(on_court_state.get(away_team, set())))

    pbp["home_on_court"] = home_lineups
    pbp["away_on_court"] = away_lineups

    # Backfill rows before each team's first sub with deduced starters
    first_sub_time = (
        pbp[pbp["actionType"] == "Substitution"]
        .groupby("teamTricode")["game_time_seconds"]
        .min()
        .to_dict()
    )

    def _backfill(row, team, col):
        if team in first_sub_time and row["game_time_seconds"] < first_sub_time[team]:
            return set(starters.get(team, set()))
        return row[col]

    pbp["home_on_court"] = pbp.apply(lambda r: _backfill(r, home_team, "home_on_court"), axis=1)
    pbp["away_on_court"] = pbp.apply(lambda r: _backfill(r, away_team, "away_on_court"), axis=1)

    return pbp
