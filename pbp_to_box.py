import re
import ast
from collections import defaultdict

import pandas as pd


RE_REBOUND = re.compile(r"^(.+?)\s+REBOUND\s*\(Off:(\d+)\s+Def:(\d+)\)")
RE_ASSIST  = re.compile(r"\(([^()]+?)\s+(\d+)\s+AST\)")
RE_BLOCK   = re.compile(r"^(.+?)\s+BLOCK\s*\((\d+)\s+BLK\)")
RE_STEAL   = re.compile(r"^(.+?)\s+STEAL\s*\((\d+)\s+STL\)")
RE_FT_SUB  = re.compile(r"Free Throw (\d+) of (\d+)")


def _new_stat_row():
    return {
        "personId": None, "playerName": None, "playerNameI": None, "team": None,
        "PTS": 0,
        "FGM": 0, "FGA": 0, "3PM": 0, "3PA": 0, "FTM": 0, "FTA": 0,
        "OREB": 0, "DREB": 0,
        "AST": 0, "STL": 0, "BLK": 0, "TOV": 0, "PF": 0,
        "PLUS_MINUS": 0, "MIN_seconds": 0, "FT_TRIPS": 0,
    }


def _parse_lineup(cell) -> set:
    if pd.isna(cell) or str(cell).strip() in ("", "set()"):
        return set()
    try:
        return set(ast.literal_eval(str(cell)))
    except (ValueError, SyntaxError):
        return set()


def _is_team_row(row):
    pid = row.get("personId", 0) or 0
    tid = row.get("teamId", 0) or 0
    return pid == 0 or pid == tid


class _CumulativeTracker:
    def __init__(self):
        self.seen = {}

    def delta(self, key, current_total):
        prev = self.seen.get(key, 0)
        d = max(current_total - prev, 0)
        self.seen[key] = max(prev, current_total)
        return d


def _build_name_resolver(df):
    lookup = defaultdict(list)
    for _, r in df.iterrows():
        pid = r.get("personId")
        name = r.get("playerName")
        team = r.get("teamTricode")
        team_id = r.get("teamId", 0) or 0
        if pd.isna(pid) or pd.isna(name) or pid == 0:
            continue
        try:
            pid = int(pid)
        except (TypeError, ValueError):
            continue
        if pid == team_id:
            continue
        entry = (pid, str(name), str(team) if not pd.isna(team) else None)
        if entry not in lookup[str(name)]:
            lookup[str(name)].append(entry)
    return lookup


def _resolve(name_lookup, token, hint_team=None):
    cands = name_lookup.get(token, [])
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0][0]
    if hint_team:
        for pid, _, tm in cands:
            if tm == hint_team:
                return pid
    return cands[0][0]


def _accrue_minutes(df, stats, name_lookup, home_team, away_team, full_df=None):
    source = full_df if full_df is not None else df
    if "game_time_seconds" not in source.columns:
        return

    source = source.sort_values("game_time_seconds")
    filtered_indices = set(df.index)

    prev_t = None
    prev_home = set()
    prev_away = set()
    prev_in_filter = False

    for idx, row in source.iterrows():
        t = row.get("game_time_seconds")
        if pd.isna(t):
            continue
        home_on = _parse_lineup(row.get("home_on_court"))
        away_on = _parse_lineup(row.get("away_on_court"))
        in_filter = idx in filtered_indices

        if prev_t is not None and prev_in_filter:
            dt = max(0.0, float(t) - float(prev_t))
            if dt > 0:
                credited = set()
                for token in prev_home:
                    pid = _resolve_token(name_lookup, token, hint_team=home_team)
                    if pid is not None and pid in stats and pid not in credited:
                        stats[pid]["MIN_seconds"] += dt
                        credited.add(pid)
                for token in prev_away:
                    pid = _resolve_token(name_lookup, token, hint_team=away_team)
                    if pid is not None and pid in stats and pid not in credited:
                        stats[pid]["MIN_seconds"] += dt
                        credited.add(pid)

        prev_t = t
        prev_home = home_on
        prev_away = away_on
        prev_in_filter = in_filter


def _accrue_plus_minus(df, stats, name_lookup, home_team, away_team):
    for _, row in df.iterrows():
        action = str(row.get("actionType", "") or "").strip()
        desc = str(row.get("description", "") or "")
        team = row.get("teamTricode")
        team = str(team) if not pd.isna(team) else None
        if not team:
            continue

        if action == "Made Shot":
            points = 3 if "3PT" in desc else 2
        elif action == "Free Throw" and not desc.upper().startswith("MISS"):
            points = 1
        else:
            continue

        home_on = _parse_lineup(row.get("home_on_court"))
        away_on = _parse_lineup(row.get("away_on_court"))

        if team == home_team:
            scorers, opp_on, opp_team = home_on, away_on, away_team
        else:
            scorers, opp_on, opp_team = away_on, home_on, home_team

        for token in scorers:
            pid = _resolve_token(name_lookup, token, hint_team=team)
            if pid is not None and pid in stats:
                stats[pid]["PLUS_MINUS"] += points
        for token in opp_on:
            pid = _resolve_token(name_lookup, token, hint_team=opp_team)
            if pid is not None and pid in stats:
                stats[pid]["PLUS_MINUS"] -= points


def _resolve_token(name_lookup, token, hint_team=None):
    """Resolve a lineup name token with exact then suffix fallback."""
    pid = _resolve(name_lookup, token, hint_team=hint_team)
    if pid is not None:
        return pid
    tok_lower = token.lower()
    for key, entries in name_lookup.items():
        if key.lower() == tok_lower or key.lower().endswith(" " + tok_lower):
            for p, _, tm in entries:
                if tm == hint_team:
                    return p
            if entries:
                return entries[0][0]
    return None


def build_box_score(df: pd.DataFrame, home_team: str, away_team: str, full_df: pd.DataFrame = None) -> pd.DataFrame:
    df = df.copy()
    ref_df = full_df if full_df is not None else df

    for col in ["personId", "teamId", "shotValue", "isFieldGoal",
                "scoreHome", "scoreAway", "game_time_seconds", "period"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    stats = defaultdict(_new_stat_row)
    name_lookup = _build_name_resolver(ref_df)

    # pid → identity info sourced from the full game so we can populate
    # players who appear in lineups but have no action in the filtered rows.
    pid_info: dict = {}
    for _, r in ref_df.iterrows():
        pid_raw = r.get("personId")
        if pd.isna(pid_raw) or pid_raw == 0:
            continue
        try:
            pid_int = int(pid_raw)
        except (TypeError, ValueError):
            continue
        if pid_int == (r.get("teamId", 0) or 0):
            continue
        if pid_int not in pid_info:
            nm = r.get("playerName")
            nmi = r.get("playerNameI")
            tm = r.get("teamTricode")
            if not pd.isna(nm):
                pid_info[pid_int] = {
                    "name": str(nm),
                    "nameI": str(nmi) if not pd.isna(nmi) else None,
                    "team": str(tm) if not pd.isna(tm) else None,
                }

    oreb_tracker = _CumulativeTracker()
    dreb_tracker = _CumulativeTracker()

    def ensure_player(pid, name=None, name_i=None, team=None):
        try:
            pid = int(pid)
        except (TypeError, ValueError):
            return None
        s = stats[pid]
        if s["personId"] is None:
            s["personId"] = pid
        if name and not s["playerName"]:
            s["playerName"] = str(name)
        if name_i and not s["playerNameI"]:
            s["playerNameI"] = str(name_i)
        if team and not s["team"]:
            s["team"] = str(team)
        return pid

    def credit_name_token(name_token, prefer_team=None):
        pid = _resolve_token(name_lookup, name_token, hint_team=prefer_team)
        if pid is None:
            return None
        cands = name_lookup.get(name_token, [])
        if not cands:
            # Came from suffix match — look up info from pid_info
            info = pid_info.get(pid, {})
            return ensure_player(pid, name=info.get("name"), name_i=info.get("nameI"), team=info.get("team"))
        preferred = next((e for e in cands if e[2] == prefer_team), cands[0])
        _, nm, tm = preferred
        return ensure_player(pid, name=nm, team=tm)

    # Pre-populate stats for every player who appears in any lineup in df.
    # This guarantees 0-stat players still show up in the box score.
    for _, row in df.iterrows():
        for col, hint_team in (("home_on_court", home_team), ("away_on_court", away_team)):
            for token in _parse_lineup(row.get(col)):
                pid = _resolve_token(name_lookup, token, hint_team=hint_team)
                if pid is not None and pid in pid_info:
                    info = pid_info[pid]
                    ensure_player(pid, name=info["name"], name_i=info["nameI"], team=info["team"])

    # Track the most recent made-shot pid + timestamp for and-1 detection.
    _last_made_pid  = None
    _last_made_time = None

    for _, row in df.iterrows():
        action = str(row.get("actionType", "") or "").strip()
        sub = str(row.get("subType", "") or "").strip()
        desc = str(row.get("description", "") or "")
        team = row.get("teamTricode")
        team = str(team) if not pd.isna(team) else None
        player_name = row.get("playerName")
        player_name_i = row.get("playerNameI")
        pid_raw = row.get("personId")
        row_time = row.get("game_time_seconds")
        is_team_event = _is_team_row(row)

        if action in ("Made Shot", "Missed Shot") and not is_team_event:
            pid = ensure_player(pid_raw, name=player_name, name_i=player_name_i, team=team)
            if pid is not None:
                s = stats[pid]
                is_three = "3PT" in desc
                s["FGA"] += 1
                if is_three:
                    s["3PA"] += 1
                if action == "Made Shot":
                    s["FGM"] += 1
                    if is_three:
                        s["3PM"] += 1
                        s["PTS"] += 3
                    else:
                        s["PTS"] += 2
                    # Assist: parse from description "(AssisterName N AST)"
                    m = RE_ASSIST.search(desc)
                    if m:
                        ast_pid = credit_name_token(m.group(1).strip(), prefer_team=team)
                        if ast_pid is not None:
                            stats[ast_pid]["AST"] += 1
                    _last_made_pid  = pid
                    _last_made_time = row_time

        elif action == "Free Throw" and not is_team_event:
            pid = ensure_player(pid_raw, name=player_name, name_i=player_name_i, team=team)
            if pid is not None:
                s = stats[pid]
                s["FTA"] += 1
                if not desc.upper().startswith("MISS"):
                    s["FTM"] += 1
                    s["PTS"] += 1
                # Count this as a possession-ending FT trip if it's the last
                # FT of the set and NOT an and-1 (i.e. did not immediately follow
                # a made shot by the same player at the same timestamp).
                ft_m = RE_FT_SUB.search(sub)
                if ft_m and int(ft_m.group(1)) == int(ft_m.group(2)):
                    is_and1 = (pid == _last_made_pid and row_time == _last_made_time)
                    if not is_and1:
                        s["FT_TRIPS"] += 1

        elif action == "Rebound" and not is_team_event:
            pid = ensure_player(pid_raw, name=player_name, name_i=player_name_i, team=team) \
                  if not pd.isna(pid_raw) and pid_raw != 0 \
                  else None
            if pid is None:
                m = RE_REBOUND.match(desc)
                if m:
                    pid = credit_name_token(m.group(1).strip(), prefer_team=team)
            if pid is not None:
                sub_lower = sub.lower()
                if "off" in sub_lower:
                    stats[pid]["OREB"] += 1
                elif "def" in sub_lower:
                    stats[pid]["DREB"] += 1
                else:
                    m = RE_REBOUND.match(desc)
                    if m:
                        if oreb_tracker.delta(pid, int(m.group(2))) > 0:
                            stats[pid]["OREB"] += 1
                        else:
                            stats[pid]["DREB"] += 1

        elif action == "Turnover" and not is_team_event:
            pid = ensure_player(pid_raw, name=player_name, name_i=player_name_i, team=team)
            if pid is not None:
                stats[pid]["TOV"] += 1

        elif action == "Foul" and not is_team_event:
            pid = ensure_player(pid_raw, name=player_name, name_i=player_name_i, team=team)
            if pid is not None:
                if "technical" not in sub.lower() and "technical" not in desc.lower():
                    stats[pid]["PF"] += 1

        # v3 block/steal events: separate rows where personId IS the blocker/stealer
        elif action == "" and not is_team_event and not pd.isna(pid_raw) and pid_raw != 0:
            m_blk = RE_BLOCK.match(desc)
            m_stl = RE_STEAL.match(desc)
            if m_blk:
                pid = ensure_player(pid_raw, name=player_name, name_i=player_name_i, team=team)
                if pid is not None:
                    stats[pid]["BLK"] += 1
            elif m_stl:
                pid = ensure_player(pid_raw, name=player_name, name_i=player_name_i, team=team)
                if pid is not None:
                    stats[pid]["STL"] += 1

    _accrue_minutes(df, stats, name_lookup, home_team, away_team, full_df=full_df)
    _accrue_plus_minus(df, stats, name_lookup, home_team, away_team)

    # Raw team POSS counts: separate pass over df counting every FGA, FT trip,
    # TOV (including team turnovers), and OREB (including team rebounds) so that
    # the possession formula isn't limited to lineup-tracked players.
    raw_poss: dict[str, dict] = defaultdict(lambda: {
        "FGA": 0, "FGM": 0, "3PA": 0, "3PM": 0,
        "FTA": 0, "FTM": 0, "FT_TRIPS": 0,
        "TOV": 0, "OREB": 0, "PTS": 0,
    })
    _rp_last_pid  = None
    _rp_last_time = None
    for _, row in df.iterrows():
        _action = str(row.get("actionType", "") or "").strip()
        _sub    = str(row.get("subType", "") or "").strip()
        _desc   = str(row.get("description", "") or "")
        _team   = row.get("teamTricode")
        _team   = str(_team) if not pd.isna(_team) else None
        _pid    = row.get("personId")
        _rtime  = row.get("game_time_seconds")
        if not _team:
            continue
        if _action in ("Made Shot", "Missed Shot") and not _is_team_row(row):
            _is_three = "3PT" in _desc
            raw_poss[_team]["FGA"] += 1
            if _is_three:
                raw_poss[_team]["3PA"] += 1
            if _action == "Made Shot":
                raw_poss[_team]["FGM"] += 1
                raw_poss[_team]["PTS"] += 3 if _is_three else 2
                if _is_three:
                    raw_poss[_team]["3PM"] += 1
                _rp_last_pid  = _pid
                _rp_last_time = _rtime
        elif _action == "Free Throw" and not _is_team_row(row):
            raw_poss[_team]["FTA"] += 1
            if not _desc.upper().startswith("MISS"):
                raw_poss[_team]["FTM"] += 1
                raw_poss[_team]["PTS"] += 1
            ft_m = RE_FT_SUB.search(_sub)
            if ft_m and int(ft_m.group(1)) == int(ft_m.group(2)):
                is_and1 = (_pid == _rp_last_pid and _rtime == _rp_last_time)
                if not is_and1:
                    raw_poss[_team]["FT_TRIPS"] += 1
        elif _action == "Turnover":
            raw_poss[_team]["TOV"] += 1
        elif _action == "Rebound":
            if "off" in _sub.lower():
                raw_poss[_team]["OREB"] += 1

    # Build the set of personIds who appear in any lineup in the filtered df.
    lineup_pids = set()
    for _, row in df.iterrows():
        for col, hint_team in (("home_on_court", home_team), ("away_on_court", away_team)):
            for token in _parse_lineup(row.get(col)):
                pid = _resolve_token(name_lookup, token, hint_team=hint_team)
                if pid is not None:
                    lineup_pids.add(pid)

    # Team totals restricted to lineup_pids — used only for USG% denominator.
    team_totals: dict[str, dict] = defaultdict(
        lambda: {"FGA": 0, "FT_TRIPS": 0, "TOV": 0, "MIN_seconds": 0.0}
    )
    for pid, s in stats.items():
        if s["personId"] is None or s["playerName"] is None or pid not in lineup_pids:
            continue
        tm = s["team"] or ""
        team_totals[tm]["FGA"]         += s["FGA"]
        team_totals[tm]["FT_TRIPS"]    += s["FT_TRIPS"]
        team_totals[tm]["TOV"]         += s["TOV"]
        team_totals[tm]["MIN_seconds"] += s["MIN_seconds"]

    def _pct(num, den):
        return round(num / den * 100, 1) if den > 0 else None

    rows = []
    for pid, s in stats.items():
        if s["personId"] is None or s["playerName"] is None:
            continue
        if pid not in lineup_pids:
            continue

        fga, fta, fgm  = s["FGA"], s["FTA"], s["FGM"]
        pm3, pa3, ftm  = s["3PM"], s["3PA"], s["FTM"]
        pts, tov       = s["PTS"], s["TOV"]
        mins_s         = s["MIN_seconds"]
        team           = s["team"] or ""
        tm             = team_totals[team]
        rp             = raw_poss[team]

        fg_pct    = _pct(fgm, fga)
        three_pct = _pct(pm3, pa3)
        ft_pct    = _pct(ftm, fta)
        efg       = _pct(fgm + 0.5 * pm3, fga)

        ft_trips = s["FT_TRIPS"]
        tsa      = fga + ft_trips
        ts_pct   = _pct(pts, 2 * tsa)

        # Team possessions from raw PBP (all players + team events included).
        team_poss  = rp["FGA"] + rp["FT_TRIPS"] + rp["TOV"] - rp["OREB"]
        team_min_s = tm["MIN_seconds"]

        # Team shooting (use 0.44 * FTA as standard NBA TS% denominator approximation)
        tm_tsa   = rp["FGA"] + 0.44 * rp["FTA"]
        tm_fg    = _pct(rp["FGM"], rp["FGA"])
        tm_3p    = _pct(rp["3PM"], rp["3PA"])
        tm_ft    = _pct(rp["FTM"], rp["FTA"])
        tm_efg   = _pct(rp["FGM"] + 0.5 * rp["3PM"], rp["FGA"])
        tm_ts    = _pct(rp["PTS"], 2 * tm_tsa)


        # USG% denominator uses lineup-tracked totals only (consistent with MIN).
        player_poss_used = fga + ft_trips + tov
        usg_denom        = tm["FGA"] + tm["FT_TRIPS"] + tm["TOV"]
        if mins_s > 0 and usg_denom > 0:
            usg = round(player_poss_used * (team_min_s / 5) / (mins_s * usg_denom) * 100, 1)
        else:
            usg = None

        rows.append({
            "Player":  s["playerName"],
            "PlayerI": s["playerNameI"] or "",
            "Team":    team,
            "MIN":     round(mins_s / 60, 1),
            "PTS":     pts,
            "FGM":     fgm,  "FGA":  fga,  "FG%":  fg_pct,
            "3PM":     pm3,  "3PA":  pa3,  "3P%":  three_pct,
            "FTM":     ftm,  "FTA":  fta,  "FT%":  ft_pct,
            "OREB":    s["OREB"], "DREB": s["DREB"],
            "REB":     s["OREB"] + s["DREB"],
            "AST":     s["AST"],  "STL":  s["STL"], "BLK": s["BLK"],
            "TOV":     tov,       "PF":   s["PF"],
            "+/-":     s["PLUS_MINUS"],
            "TSA":     tsa,
            "eFG%":    efg,
            "TS%":     ts_pct,
            "USG%":    usg,
            "POSS":    round(team_poss),
            "Tm_PTS":  rp["PTS"],
            "Tm_TSA":  tm_tsa,
            "Tm_FG%":  tm_fg,
            "Tm_3P%":  tm_3p,
            "Tm_FT%":  tm_ft,
            "Tm_eFG%": tm_efg,
            "Tm_TS%":  tm_ts,
        })

    box = pd.DataFrame(rows)
    if not box.empty:
        box = box.sort_values(["Team", "PTS"], ascending=[True, False])
    return box
