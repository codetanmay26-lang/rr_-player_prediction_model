import os
import argparse
import joblib
import pandas as pd

from features import compute_basic_features
from data_loading import find_file_recursive


def score_official_players(data_dir: str, model_dir: str, out_csv: str):
    """
    Load trained model and score ONLY the official RR Hackathon player list.
    Ensures base_price comes from the official Player-List.xlsx.
    """
    # Find and load Player-List.xlsx
    files = find_file_recursive(data_dir, ["Player-List.xlsx"])
    if "Player-List.xlsx" not in files:
        raise FileNotFoundError("Player-List.xlsx not found in data_dir")

    player_list_fp = files["Player-List.xlsx"]
    official_df = pd.read_excel(player_list_fp)

    # Normalize player name column
    if "Player Name" in official_df.columns:
        official_df.rename(columns={"Player Name": "player"}, inplace=True)
    elif "player" not in official_df.columns:
        raise ValueError("Could not find player name column in Player-List.xlsx")

    # Normalize/ensure base price column from the official sheet ONLY
    base_cols = ["Base Price", "base_price", "baseprice"]
    found_bp = None
    for c in base_cols:
        if c in official_df.columns:
            found_bp = c
            break
    if found_bp is None:
        raise ValueError("Could not find base price column in Player-List.xlsx")

    # Convert official base price to crore units (0.3, 0.5, 1.0, etc.)
    bp = pd.to_numeric(official_df[found_bp], errors="coerce").fillna(0.0)
    # Heuristic: if values are like 30/50/100, convert to crore
    if bp.max() > 10:
        bp = bp / 100.0
    official_df["base_price"] = bp

    # Make a lowercase key for matching
    official_df["player_lc"] = official_df["player"].astype(str).str.strip().str.lower()

    # Load players_clean / performance_clean
    players = pd.read_csv(os.path.join(data_dir, "players_clean.csv"))
    perf = pd.read_csv(os.path.join(data_dir, "performance_clean.csv"))

    players["player_lc"] = players["player"].astype(str).str.strip().str.lower()

    # Merge official list with players_clean
    merged = official_df.merge(
        players,
        on="player_lc",
        how="left",
        suffixes=("_official", ""),
    )

    # Ensure main 'player' column is the official name
    merged["player"] = merged["player_official"]

    # Mark all rows as in RR list
    merged["is_in_rr_list"] = 1

    # Load bid_details / auction_summary for feature building
    bid_details = None
    auction_summary = None

    bid_fp = os.path.join(data_dir, "bid_details.csv")
    if os.path.exists(bid_fp):
        bid_details = pd.read_csv(bid_fp)

    auc_fp = os.path.join(data_dir, "auction_summary.csv")
    if os.path.exists(auc_fp):
        auction_summary = pd.read_csv(auc_fp)

    # Build features (this will keep base_price from merged and add tactical_role)
    feat_df = compute_basic_features(merged, perf, bid_details, auction_summary)

    # Load trained model ensemble
    bundle = joblib.load(os.path.join(model_dir, "lgb_ensemble.joblib"))
    models = bundle["models"]
    feature_names = bundle["feature_names"]

    X = feat_df[feature_names].values

    # Average predictions across folds
    preds = sum(m.predict(X) for m in models) / len(models)
    feat_df["predicted_price"] = preds  # still in crore units

    # Keep key columns for optimization and submission
    out_cols = ["player", "base_price", "predicted_price", "is_overseas", "tactical_role"]
    for c in out_cols:
        if c not in feat_df.columns:
            feat_df[c] = None

    feat_df[out_cols].to_csv(out_csv, index=False)
    print(f"Saved official players with scores to {out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="Folder with cleaned data + Player-List.xlsx")
    parser.add_argument("--model_dir", type=str, required=True, help="Folder with lgb_ensemble.joblib")
    parser.add_argument("--out_csv", type=str, default="./official_players_with_scores.csv")
    args = parser.parse_args()

    score_official_players(args.data_dir, args.model_dir, args.out_csv)
