import requests
import pandas as pd

_HEADERS = {
    'Accept': '*/*',
    'Accept-Encoding': 'gzip, deflate, br, zstd',
    'Accept-Language': 'en-US,en;q=0.9',
    'Connection': 'keep-alive',
    'Host': 'stats.nba.com',
    'Origin': 'https://www.nba.com',
    'Referer': 'https://www.nba.com/',
    'Sec-Fetch-Dest': 'empty',
    'Sec-Fetch-Mode': 'cors',
    'Sec-Fetch-Site': 'same-site',
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36',
    'sec-ch-ua': '"Chromium";v="143", "Not A(Brand";v="24"',
    'sec-ch-ua-mobile': '?0',
    'sec-ch-ua-platform': '"macOS"'
}

_V3_URL = "https://stats.nba.com/stats/playbyplayv3"


def get_pbp(gID: str) -> pd.DataFrame:
    r3 = requests.get(f"{_V3_URL}?StartPeriod=1&EndPeriod=10&GameID={gID}", headers=_HEADERS)
    r3.raise_for_status()
    return pd.DataFrame(r3.json()["game"]["actions"])


def infer_home_away(df: pd.DataFrame) -> tuple[str, str]:
    """Return (home_tricode, away_tricode) by matching each team's running
    score against the scoreHome column in the play-by-play data."""
    teams = [t for t in df["teamTricode"].dropna().unique()
             if t and str(t) not in ("nan", "")]
    if len(teams) < 2:
        raise ValueError(f"Expected 2 teams in PBP, found: {teams}")

    team_pts: dict[str, int] = {t: 0 for t in teams}

    for _, row in df.iterrows():
        action = str(row.get("actionType", "") or "")
        desc   = str(row.get("description", "") or "")
        team   = str(row.get("teamTricode", "") or "")
        if team not in team_pts:
            continue

        pts = 0
        if action == "Made Shot":
            pts = 3 if "3PT" in desc else 2
        elif action == "Free Throw" and not desc.upper().startswith("MISS"):
            pts = 1

        if pts == 0:
            continue

        team_pts[team] += pts
        try:
            score_home = int(str(row.get("scoreHome", "") or "").strip())
        except (ValueError, TypeError):
            continue

        if score_home == team_pts[team]:
            away = next(t for t in teams if t != team)
            return team, away

    # Fallback: whichever team has more scoreHome matches wins the vote
    raise ValueError("Could not determine home/away from PBP score columns")
