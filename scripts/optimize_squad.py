import os
import argparse

import pandas as pd
import pulp


def optimize(
    players_fp,
    purse=16.05,
    max_players=9,
    min_players=2,
    max_overseas=1,
    out_dir="./",
):
    """
    Optimize squad selection using ONLY official players with model scores.
    players_fp is expected to be official_players_with_scores.csv
    """
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.exists(players_fp):
        raise FileNotFoundError(f"File not found: {players_fp}")

    print("\n" + "=" * 60)
    print("RAJASTHAN ROYALS SQUAD OPTIMIZATION (OFFICIAL LIST)")
    print("=" * 60 + "\n")

    df = pd.read_csv(players_fp)
    if df.empty:
        raise ValueError("Players dataframe is empty")

    # Basic cleaning
    df["player"] = df["player"].astype(str)
    df["is_overseas"] = df["is_overseas"].fillna(False).astype(bool)
    df["base_price"] = pd.to_numeric(df["base_price"], errors="coerce").fillna(0.0)
    df["predicted_price"] = pd.to_numeric(df["predicted_price"], errors="coerce").fillna(0.0)

    # Linear optimization model
    model = pulp.LpProblem("RR_Squad_Optimization", pulp.LpMaximize)

    # Binary variables for each player
    x = {i: pulp.LpVariable(f"select_{i}", cat="Binary") for i in df.index}

    # Objective: maximize sum of predicted_price (in crore units)
    model += pulp.lpSum(df.loc[i, "predicted_price"] * x[i] for i in df.index)

    # Constraint: number of players between min_players and max_players
    model += pulp.lpSum(x[i] for i in df.index) >= min_players
    model += pulp.lpSum(x[i] for i in df.index) <= max_players

    # Constraint: at most max_overseas overseas players
    model += pulp.lpSum(x[i] for i in df.index if df.loc[i, "is_overseas"]) <= max_overseas

    print("Solving optimization problem (max 30 seconds)...")
    solver = pulp.PULP_CBC_CMD(msg=0, timeLimit=30)
    model.solve(solver)
    print(f"Solver status: {pulp.LpStatus[model.status]}")

    chosen_idx = [i for i in df.index if x[i].value() == 1]
    squad = df.loc[chosen_idx].copy()

    if squad.empty:
        raise ValueError("No players selected. Check constraints.")

    # Allocate bids proportional to predicted_price, but respect base_price and purse cap
    total_score = squad["predicted_price"].sum()
    if total_score <= 0:
        equal_bid = min(purse / len(squad), 16.05)
        squad["suggested_bid"] = equal_bid
    else:
        raw_bids = purse * (squad["predicted_price"] / total_score)
        squad["suggested_bid"] = raw_bids.clip(lower=squad["base_price"])

        total_after_floor = squad["suggested_bid"].sum()
        if total_after_floor > purse:
            factor = purse / total_after_floor
            squad["suggested_bid"] = squad["suggested_bid"] * factor

    squad["suggested_bid"] = squad["suggested_bid"].round(2)

    # Last safety: if rounding causes a tiny overflow, fix by reducing the max bid slightly
    total_bid = squad["suggested_bid"].sum()
    if total_bid > purse:
        diff = total_bid - purse
        idx_max = squad["suggested_bid"].idxmax()
        squad.loc[idx_max, "suggested_bid"] = round(
            squad.loc[idx_max, "suggested_bid"] - diff - 0.001, 2
        )

    # Save
    out_fp = os.path.join(out_dir, "rr_squad_submission.csv")
    squad[
        ["player", "tactical_role", "is_overseas", "base_price", "predicted_price", "suggested_bid"]
    ].to_csv(out_fp, index=False)

    print(f"\nOptimized squad saved to: {out_fp}")
    print("\nSelected players:")
    print(
        squad[
            ["player", "tactical_role", "is_overseas", "base_price", "predicted_price", "suggested_bid"]
        ]
    )

    return out_fp


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--players_fp", type=str, required=True, help="CSV with official players and predicted_price"
    )
    parser.add_argument("--purse", type=float, default=16.05)
    parser.add_argument("--max_players", type=int, default=9)
    parser.add_argument("--min_players", type=int, default=2)
    parser.add_argument("--max_overseas", type=int, default=1)
    parser.add_argument("--out_dir", type=str, default="./")
    args = parser.parse_args()

    optimize(
        players_fp=args.players_fp,
        purse=args.purse,
        max_players=args.max_players,
        min_players=args.min_players,
        max_overseas=args.max_overseas,
        out_dir=args.out_dir,
    )
