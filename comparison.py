import pandas as pd

_STATS    = ["MIN", "PTS", "REB", "AST", "STL", "BLK", "TOV", "PF"]
_PER36    = ["PTS", "REB", "AST"]
_ADV_INT  = ["POSS", "TSA"]
_ADV      = ["FG%", "eFG%", "TS%", "3P%", "FT%", "USG%"]
_TM_STATS  = ["Tm_PTS", "Tm_AST", "Tm_TOV", "Opp_PTS", "+/-"]
_TM_SHOOT  = ["Tm_TSA", "Tm_FG%", "Tm_eFG%", "Tm_TS%", "Tm_3P%", "Tm_FT%"]
_PER100    = ["PTS/100", "REB/100", "AST/100", "Tm_PTS/100", "Opp_PTS/100", "Net Rtg"]


def _find_player(box_df: pd.DataFrame, name_token: str):
    if box_df is None or box_df.empty:
        return None
    tok = name_token.lower()
    for _, row in box_df.iterrows():
        player = str(row.get("Player", "")).lower()
        if player == tok or player.endswith(" " + tok) or player.endswith(tok):
            return row
    return None


def _team_totals(box_df: pd.DataFrame, team: str) -> dict:
    if box_df is None or box_df.empty or not team:
        return {}
    tm = box_df[box_df["Team"] == team]
    if tm.empty:
        return {}
    result = {col: int(tm[col].sum()) for col in ["AST", "TOV", "REB", "STL", "BLK"]
              if col in tm.columns}
    for col in ("POSS", "Tm_PTS", "Tm_TSA", "Tm_FG%", "Tm_3P%", "Tm_FT%", "Tm_eFG%", "Tm_TS%"):
        if col in tm.columns:
            val = tm[col].iloc[0]
            result[col] = val if pd.isna(val) else (int(val) if col in ("POSS", "Tm_PTS", "Tm_TSA") else round(float(val), 1))
    if "MIN" in tm.columns:
        result["MIN"] = round(float(tm["MIN"].sum()) / 5, 1)
    return result


def _per36(value, minutes):
    if not minutes:
        return None
    return round(value / minutes * 36, 1)


def _per100(value, poss):
    if not poss:
        return None
    return round(value / poss * 100, 1)


def _net_rtg(tm_r, opp_r):
    if tm_r is None or opp_r is None:
        return None
    return round(tm_r - opp_r, 1)


def _player_splits(player: str, box_scores: dict, scenarios: list[tuple[str, str]]) -> pd.DataFrame:
    # Pre-determine player's team from first box where they appear.
    player_team_default = ""
    for _, key in scenarios:
        r = _find_player(box_scores.get(key), player)
        if r is not None:
            player_team_default = str(r.get("Team", ""))
            break

    rows = []
    for label, key in scenarios:
        box = box_scores.get(key)
        row = _find_player(box, player)

        player_team = str(row.get("Team", "")) if row is not None else player_team_default
        opp_teams = (
            [t for t in box["Team"].unique() if t != player_team]
            if box is not None and not box.empty and player_team else []
        )
        opp_team = opp_teams[0] if opp_teams else ""

        tm   = _team_totals(box, player_team)
        opp  = _team_totals(box, opp_team)
        poss = tm.get("POSS", 0) or 0

        tm_pts  = tm.get("Tm_PTS", None)
        opp_pts = opp.get("Tm_PTS", None)
        pm      = (tm_pts - opp_pts) if (tm_pts is not None and opp_pts is not None) else None
        tm_r    = _per100(tm_pts or 0, poss)
        opp_r   = _per100(opp_pts or 0, poss)

        entry = {"Scenario": label}

        if row is None:
            # Player was off court: individual stats are 0, team context still available.
            for col in _STATS:
                entry[col] = 0
            entry["MIN"] = tm.get("MIN", 0)
            for col in _PER36:
                entry[f"{col}/36"] = None
            entry["POSS"] = poss or None
            entry["TSA"]  = None
            for col in _ADV:
                entry[col] = None
            entry["Tm_PTS"]      = tm_pts
            entry["Tm_AST"]      = tm.get("AST", None)
            entry["Tm_TOV"]      = tm.get("TOV", None)
            entry["Opp_PTS"]     = opp_pts
            entry["+/-"]         = pm
            for col in _TM_SHOOT:
                entry[col] = tm.get(col, None)
            entry["PTS/100"]     = None
            entry["REB/100"]     = None
            entry["AST/100"]     = None
            entry["Tm_PTS/100"]  = tm_r
            entry["Opp_PTS/100"] = opp_r
            entry["Net Rtg"]     = _net_rtg(tm_r, opp_r)
        else:
            mins = float(row.get("MIN", 0) or 0)

            for col in _STATS:
                val = row.get(col, 0)
                entry[col] = round(float(val), 1) if col == "MIN" else int(val or 0)
            if key == "full":
                entry["MIN"] = tm.get("MIN", entry["MIN"])
            for col in _PER36:
                entry[f"{col}/36"] = _per36(int(row.get(col, 0) or 0), mins)
            for col in _ADV_INT:
                val = row.get(col)
                entry[col] = int(val) if val is not None and not pd.isna(val) else None
            for col in _ADV:
                val = row.get(col)
                entry[col] = round(float(val), 1) if val is not None and not pd.isna(val) else None

            entry["Tm_PTS"]      = tm_pts
            entry["Tm_AST"]      = tm.get("AST", None)
            entry["Tm_TOV"]      = tm.get("TOV", None)
            entry["Opp_PTS"]     = opp_pts
            entry["+/-"]         = pm
            for col in _TM_SHOOT:
                entry[col] = tm.get(col, None)
            entry["PTS/100"]     = _per100(int(row.get("PTS", 0) or 0), poss)
            entry["REB/100"]     = _per100(int(row.get("REB", 0) or 0), poss)
            entry["AST/100"]     = _per100(int(row.get("AST", 0) or 0), poss)
            entry["Tm_PTS/100"]  = tm_r
            entry["Opp_PTS/100"] = opp_r
            entry["Net Rtg"]     = _net_rtg(tm_r, opp_r)

        rows.append(entry)

    return pd.DataFrame(rows).set_index("Scenario")


def build_comparison(
    box_scores: dict,
    player1: str,
    player2: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scenarios_p1 = [
        ("Full Game",                     "full"),
        (f"{player1} On",                 f"{player1}_on"),
        ("Both On",                       "both_on"),
        (f"{player1} On / {player2} Off", f"{player1}_on_{player2}_off"),
        (f"{player1} Off",                f"{player1}_off"),
    ]
    scenarios_p2 = [
        ("Full Game",                     "full"),
        (f"{player2} On",                 f"{player2}_on"),
        ("Both On",                       "both_on"),
        (f"{player2} On / {player1} Off", f"{player2}_on_{player1}_off"),
        (f"{player2} Off",                f"{player2}_off"),
    ]

    p1_df = _player_splits(player1, box_scores, scenarios_p1)
    p2_df = _player_splits(player2, box_scores, scenarios_p2)

    counting    = ["MIN", "PTS", "REB", "AST", "STL", "BLK", "TOV", "PF",
                   "PTS/36", "REB/36", "AST/36"]
    advanced    = ["POSS", "TSA", "FG%", "eFG%", "TS%", "3P%", "FT%", "USG%"]
    team_per100 = ["Tm_PTS", "Tm_AST", "Tm_TOV", "Opp_PTS", "+/-",
                   "Tm_TSA", "Tm_FG%", "Tm_eFG%", "Tm_TS%", "Tm_3P%", "Tm_FT%",
                   "PTS/100", "REB/100", "AST/100", "Tm_PTS/100", "Opp_PTS/100", "Net Rtg"]

    sep = "=" * 110
    for player, df in ((player1, p1_df), (player2, p2_df)):
        print(f"\n{sep}")
        print(f"  {player}")
        print(sep)
        print(df[counting].to_string(na_rep="-"))
        print()
        print(df[advanced].to_string(na_rep="-"))
        print()
        print(df[team_per100].to_string(na_rep="-"))

    return p1_df, p2_df
