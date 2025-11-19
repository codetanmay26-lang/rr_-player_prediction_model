import os
import argparse
import pandas as pd
from shutil import copy2

def find_file_recursive(root, target_names):
    """Return dict mapping target_name -> fullpath for first exact filename match (case-insensitive)."""
    found = {}
    try:
        for dirpath, _, files in os.walk(root):
            for f in files:
                fname = f.lower()
                for target in target_names:
                    if fname == target.lower() and target not in found:
                        found[target] = os.path.join(dirpath, f)
    except Exception as e:
        print(f"Warning during file search: {e}")
    return found

def _find_and_normalize_player_col(df, df_label="players"):
    """Find a sensible player name column in df, normalize to 'player'."""
    if df.empty:
        raise ValueError(f"{df_label} is empty")
    cols = list(df.columns)
    cols_lc = [c.lower() for c in cols]
    name_candidates = ['player', 'name', 'player_name', 'full_name', 'fullname', 'playerfullname', 'player full name']
    first_last_pairs = [('first_name','last_name'), ('firstname','lastname'), ('first','last')]

    for cand in name_candidates:
        if cand in cols_lc:
            orig = cols[cols_lc.index(cand)]
            df.rename(columns={orig: 'player'}, inplace=True)
            return df

    for a, b in first_last_pairs:
        if a in cols_lc and b in cols_lc:
            orig_a = cols[cols_lc.index(a)]
            orig_b = cols[cols_lc.index(b)]
            df['player'] = (df[orig_a].astype(str).str.strip() + ' ' + df[orig_b].astype(str).str.strip()).str.strip()
            return df

    raise ValueError(f"{df_label} must contain a player name column. Available: {cols}")

def _ensure_base_price(df):
    """Normalize base_price column."""
    cols_lc = [c.lower() for c in df.columns]
    bp_candidates = ['base_price', 'baseprice', 'base price', 'auction_price', 'reserve_price', 'price']
    for cand in bp_candidates:
        if cand in cols_lc:
            orig = df.columns[cols_lc.index(cand)]
            df.rename(columns={orig: 'base_price'}, inplace=True)
            df['base_price'] = pd.to_numeric(df['base_price'], errors='coerce').fillna(0)
            return df
    df['base_price'] = 0.0
    return df

def main(data_dir, out_dir):
    try:
        os.makedirs(out_dir, exist_ok=True)
        print(f"Searching for files in {data_dir}...")
        expected = ["players.csv", "player_match_stats.csv", "bid_details.csv", "auction_summary.csv",
                    "player_competition_team_mapping.csv", "matches.csv", "competitions.csv", "instructions.csv"]
        found = find_file_recursive(data_dir, expected)
        
        if 'players.csv' not in found or 'player_match_stats.csv' not in found:
            raise SystemExit(f"Missing required files. Found: {list(found.keys())}")

        print(f"Loading players from {found['players.csv']}")
        players = pd.read_csv(found['players.csv'], on_bad_lines='skip')
        print(f"Loading performance from {found['player_match_stats.csv']}")
        perf = pd.read_csv(found['player_match_stats.csv'], on_bad_lines='skip')
        instructions = pd.read_csv(found['instructions.csv'], on_bad_lines='skip') if 'instructions.csv' in found else pd.DataFrame()

        # Clean columns
        players.columns = players.columns.str.strip()
        perf.columns = perf.columns.str.strip()
        if not instructions.empty:
            instructions.columns = instructions.columns.str.strip()

        # Normalize player columns
        try:
            players = _find_and_normalize_player_col(players, df_label="players")
        except ValueError as e:
            print(f"Error in players: {e}")
            raise SystemExit(str(e))

        try:
            perf = _find_and_normalize_player_col(perf, df_label="player_match_stats")
        except ValueError as e:
            print(f"Error in performance: {e}")
            raise SystemExit(str(e))

        # Lowercase columns (preserve 'player')
        players.columns = [c.lower() if c != 'player' else 'player' for c in players.columns]
        perf.columns = [c.lower() if c != 'player' else 'player' for c in perf.columns]
        if not instructions.empty:
            instructions.columns = [c.lower() for c in instructions.columns]

        # Ensure base_price
        players = _ensure_base_price(players)

        # Save cleaned files
        players.to_csv(os.path.join(out_dir, 'players_clean.csv'), index=False)
        print(f"Saved players_clean.csv ({len(players)} rows)")
        perf.to_csv(os.path.join(out_dir, 'performance_clean.csv'), index=False)
        print(f"Saved performance_clean.csv ({len(perf)} rows)")
        instructions.to_csv(os.path.join(out_dir, 'instructions_clean.csv'), index=False)

        # Copy optional files
        optional_map = {'bid_details.csv': 'bid_details.csv', 'auction_summary.csv': 'auction_summary.csv',
                        'player_competition_team_mapping.csv': 'player_competition_team_mapping.csv',
                        'matches.csv': 'matches.csv', 'competitions.csv': 'competitions.csv'}
        for src_name, out_name in optional_map.items():
            if src_name in found:
                try:
                    copy2(found[src_name], os.path.join(out_dir, out_name))
                    print(f"Copied {out_name}")
                except Exception as e:
                    print(f"Warning: could not copy {src_name}: {e}")

        print("Data loading complete!")
    except Exception as e:
        print(f"Fatal error in data_loading: {e}")
        raise

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    main(args.data_dir, args.out_dir)
