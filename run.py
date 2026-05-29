import os
import on_off
import pbp
import track_lineups
import pbp_to_box
import comparison

player1 = 'Wembanyama'
player2 = 'Gilgeous-Alexander'
game_id = '0042500313'

play_by_play = pbp.get_pbp(game_id)
home_team, away_team = pbp.infer_home_away(play_by_play)
print(f"Home: {home_team}  Away: {away_team}")
df = track_lineups.track_lineups(play_by_play, home_team, away_team)

# --- output directory ---
out_dir = os.path.join("output", game_id)
box_dir = os.path.join(out_dir, "box_scores")
os.makedirs(box_dir, exist_ok=True)
df.to_csv(os.path.join(out_dir, "pbp.csv"), index=False)

# --- filter all scenarios ---
p1_on,  p1_off  = on_off.filter_pbp(df,    player1)
p2_on,  p2_off  = on_off.filter_pbp(df,    player2)
both_on, p1_on_p2_off = on_off.filter_pbp(p1_on, player2)
_,       p2_on_p1_off = on_off.filter_pbp(p2_on, player1)
_,       both_off     = on_off.filter_pbp(p1_off, player2)

# --- build all box scores ---
scenarios = [
    ('full',                        df),
    (f'{player1}_on',               p1_on),
    (f'{player2}_on',               p2_on),
    ('both_on',                     both_on),
    (f'{player1}_on_{player2}_off', p1_on_p2_off),
    (f'{player2}_on_{player1}_off', p2_on_p1_off),
    (f'{player1}_off',              p1_off),
    (f'{player2}_off',              p2_off),
]

box_scores = {}
for label, subset in scenarios:
    box = pbp_to_box.build_box_score(subset, home_team, away_team, full_df=df)
    box.to_csv(os.path.join(box_dir, f"{label}.csv"), index=False)
    box_scores[label] = box

# --- player comparison ---
p1_splits, p2_splits = comparison.build_comparison(box_scores, player1, player2)
p1_splits.to_csv(os.path.join(out_dir, f"splits_{player1}.csv"))
p2_splits.to_csv(os.path.join(out_dir, f"splits_{player2}.csv"))
