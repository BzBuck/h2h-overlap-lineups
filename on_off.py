import ast
import re
import pandas as pd


def _parse_lineup(value) -> set:
    if pd.isna(value) or str(value).strip() in ("", "set()"):
        return set()
    try:
        result = ast.literal_eval(str(value))
        return set(result) if isinstance(result, (set, list)) else set()
    except (ValueError, SyntaxError):
        return set()


def _player_in_lineup(player: str, lineup: set) -> bool:
    player_lower = player.lower()
    return any(
        name.lower() == player_lower or name.lower().endswith(" " + player_lower)
        for name in lineup
    )


def _player_in_desc(player: str, desc: str) -> bool:
    """True if the player's name token appears in the description, indicating they
    made the play (e.g. assister, blocker, stealer). Used as a fallback when
    lineup tracking has drifted due to missing period-break substitution events."""
    if not desc:
        return False
    tok = player.lower()
    desc_lower = desc.lower()
    return tok in desc_lower and any(
        word == tok or word.endswith(tok)
        for word in re.split(r"[\s(),]", desc_lower)
        if word
    )


def filter_pbp(pbp: pd.DataFrame, player: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (on_court_df, off_court_df) based on home/away lineups."""
    df = pbp.copy()

    df["_home_set"] = df["home_on_court"].apply(_parse_lineup)
    df["_away_set"] = df["away_on_court"].apply(_parse_lineup)

    df["_player_on_court"] = df.apply(
        lambda row: _player_in_lineup(player, row["_home_set"])
                 or _player_in_lineup(player, row["_away_set"])
                 or _player_in_desc(player, str(row.get("description", "") or "")),
        axis=1
    )

    drop_cols = ["_home_set", "_away_set", "_player_on_court"]
    on_court_df = df[df["_player_on_court"]].drop(columns=drop_cols).copy()
    off_court_df = df[~df["_player_on_court"]].drop(columns=drop_cols).copy()

    return on_court_df, off_court_df
