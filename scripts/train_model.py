import os
import argparse
import joblib

import pandas as pd
import numpy as np
import lightgbm as lgb

from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

from features import compute_basic_features, make_training_target


def train(data_dir: str, out_dir: str):
    # Ensure output directory exists
    os.makedirs(out_dir, exist_ok=True)

    # ---------------------------
    # Load cleaned data
    # ---------------------------
    players_fp = os.path.join(data_dir, "players_clean.csv")
    perf_fp = os.path.join(data_dir, "performance_clean.csv")

    if not os.path.exists(players_fp):
        raise FileNotFoundError(f"Missing players_clean.csv in {data_dir}")
    if not os.path.exists(perf_fp):
        raise FileNotFoundError(f"Missing performance_clean.csv in {data_dir}")

    players = pd.read_csv(players_fp)
    perf = pd.read_csv(perf_fp)

    # Optional auction label sources
    bid_details = None
    auction_summary = None

    bid_fp = os.path.join(data_dir, "bid_details.csv")
    if os.path.exists(bid_fp):
        bid_details = pd.read_csv(bid_fp)

    auc_fp = os.path.join(data_dir, "auction_summary.csv")
    if os.path.exists(auc_fp):
        auction_summary = pd.read_csv(auc_fp)

    # ---------------------------
    # Feature engineering
    # ---------------------------
    df = compute_basic_features(players, perf, bid_details, auction_summary)

    # Assign auction labels
    if "avg_bid_amount" in df.columns:
        df["true_price"] = df["avg_bid_amount"]
    else:
        df["true_price"] = 0.0

    # Train only on players with an auction history
    train_mask = df["true_price"] > 0
    train_df = df[train_mask].reset_index(drop=True)

    if train_df.empty:
        raise ValueError("No training data with non-zero true_price found")

    # Build training target
    y = make_training_target(train_df, label_col="true_price")

    # ---------------------------
    # Build feature matrix
    # ---------------------------
    drop_cols = ["true_price", "player_lc", "player", "playerid"]
    feat_df = train_df.drop(columns=[c for c in drop_cols if c in train_df.columns], errors="ignore")

    # Keep numeric features only (LightGBM cannot take raw strings)
    X_num = feat_df.select_dtypes(include=[np.number])
    feature_names = X_num.columns.tolist()
    X = X_num.values

    print(f"Training on {len(train_df)} players, {len(feature_names)} features")

    # ---------------------------
    # LightGBM CV training
    # ---------------------------
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(train_df))
    models = []

    for fold, (trn_idx, val_idx) in enumerate(kf.split(X), 1):
        print(f"\n===== FOLD {fold} =====")
        X_train, X_val = X[trn_idx], X[val_idx]
        y_train, y_val = y.iloc[trn_idx], y.iloc[val_idx]

        lgb_train = lgb.Dataset(X_train, label=y_train)
        lgb_val = lgb.Dataset(X_val, label=y_val, reference=lgb_train)

        params = {
            "objective": "regression",
            "metric": "rmse",
            "learning_rate": 0.03,
            "num_leaves": 64,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 3,
            "seed": 42,
            "verbosity": -1,
        }

        model = lgb.train(
            params,
            lgb_train,
            valid_sets=[lgb_train, lgb_val],
            valid_names=["train", "valid"],
            num_boost_round=800,
        )

        pred_val = model.predict(X_val)
        oof[val_idx] = pred_val
        models.append(model)

        # Older sklearn: no 'squared' argument, so compute RMSE manually
        mse_fold = mean_squared_error(y_val, pred_val)
        rmse = np.sqrt(mse_fold)
        print(f"Fold {fold} RMSE: {rmse:.4f}")

    # ---------------------------
    # Eval & save
    # ---------------------------
    mse_overall = mean_squared_error(y, oof)
    overall_rmse = np.sqrt(mse_overall)
    print(f"\nOverall OOF RMSE: {overall_rmse:.4f}")

    joblib.dump(
        {"models": models, "feature_names": feature_names},
        os.path.join(out_dir, "lgb_ensemble.joblib"),
    )

    # Save training set with predictions for inspection
    train_df["predicted_price_oof"] = oof
    train_df.to_csv(os.path.join(out_dir, "training_players_with_features.csv"), index=False)

    print(f"\nSaved model and training features to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="Directory with cleaned CSVs")
    parser.add_argument("--out_dir", type=str, default="./models", help="Directory to save model")

    args = parser.parse_args()
    train(args.data_dir, args.out_dir)
