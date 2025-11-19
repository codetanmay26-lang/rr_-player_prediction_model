import pandas as pd
import numpy as np


def compute_basic_features(
    players: pd.DataFrame,
    perf: pd.DataFrame,
    bid_details: pd.DataFrame | None = None,
    auction_summary: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Compute features from players, performance, and optional bid/auction data.
    Returns one row per player with rich features.
    """
    df = players.copy()
    if df.empty:
        raise ValueError("Players dataframe is empty")

    # ---------- ROLE DETECTION ----------
    if "role" in df.columns:
        df["role"] = df["role"].astype(str).fillna("unknown").str.lower()
    elif "primary_role" in df.columns:
        df["role"] = df["primary_role"].astype(str).fillna("unknown").str.lower()
    else:
        df["role"] = "unknown"

    # ---------- OVERSEAS DETECTION ----------
    country_col = None
    for cand in ("country", "nationality", "nationality_name", "nation"):
        if cand in df.columns:
            country_col = cand
            break

    if country_col:
        df["is_overseas"] = df[country_col].astype(str).str.strip().str.lower().ne("india")
    else:
        df["is_overseas"] = False

    # ---------- RR ELIGIBILITY FLAG ----------
    # If this dataframe already contains only official RR players (e.g. merged with Player-List.xlsx),
    # mark them as eligible; otherwise keep 0 and it can be set by the caller.
    if "player_lc" in df.columns:
        df["is_in_rr_list"] = 1
    else:
        df["is_in_rr_list"] = 0

    # ---------- BASE PRICE (IN CRORE) ----------
    df = _ensure_base_price(df)  # this keeps values in crore units

    # ---------- AGE ----------
    if "age" in df.columns:
        df["age"] = pd.to_numeric(df["age"], errors="coerce")
    else:
        df["age"] = np.nan

    # ---------- MERGE PERFORMANCE ----------
    perf_agg = _aggregate_performance(perf)
    df = df.merge(perf_agg, on="player", how="left")

    # Fill NaNs for stats
    stat_cols = [
        "matches",
        "total_runs",
        "total_wickets",
        "avg_sr",
        "avg_eco",
        "recent_runs",
        "recent_wickets",
    ]
    for c in stat_cols:
        if c not in df.columns:
            df[c] = 0.0
    df[stat_cols] = df[stat_cols].fillna(0.0)

    # ---------- BID HISTORY FEATURES ----------
    df = _add_bid_features(df, bid_details, auction_summary)

    # ---------- DERIVED FEATURES ----------
    df["runs_wickets_ratio"] = df["total_runs"] / (df["total_wickets"] + 1)
    df["matches_x_sr"] = df["matches"] * df["avg_sr"]
    df["market_value_proxy"] = (
        df["total_runs"] * 0.2
        + df["total_wickets"] * 2.0
        + df["avg_sr"] * 0.1
        - df["avg_eco"] * 0.5
        + df["bid_success_rate"] * 10.0
    )

    # ---------- TACTICAL ROLE (for PDF & submission) ----------
    df["tactical_role"] = df.apply(_infer_tactical_role, axis=1)

    return df


def make_training_target(df: pd.DataFrame, label_col: str = "true_price") -> pd.Series:
    """
    Build training target from real auction labels.
    Expects df[label_col] to exist (e.g., from bid_details/auction_summary).
    Monetary values are assumed to be in crore units already.
    """
    if label_col not in df.columns:
        raise ValueError(f"Training label column '{label_col}' not found in dataframe")

    y = pd.to_numeric(df[label_col], errors="coerce").fillna(0.0)
    return y


def make_composite_target_for_scoring(df: pd.DataFrame) -> pd.Series:
    """
    Composite score for players WITHOUT real auction labels.
    Used only as a fallback scoring function, not for training.
    """
    total_runs = df.get("total_runs", 0).fillna(0).astype(float)
    total_wickets = df.get("total_wickets", 0).fillna(0).astype(float)
    recent_runs = df.get("recent_runs", 0).fillna(0).astype(float)
    recent_wickets = df.get("recent_wickets", 0).fillna(0).astype(float)
    avg_sr = df.get("avg_sr", 0).fillna(0).astype(float)
    avg_eco = df.get("avg_eco", 0).fillna(0).astype(float)
    matches = df.get("matches", 0).fillna(0).astype(float)
    age = df.get("age", 27).fillna(27).astype(float)
    mv_proxy = df.get("market_value_proxy", 0).fillna(0).astype(float)

    base_score = (
        0.4 * total_runs
        + 8.0 * total_wickets
        + 0.3 * recent_runs
        + 4.0 * recent_wickets
        + 0.15 * avg_sr
        - 1.0 * avg_eco
        + 1.5 * matches
        - 0.3 * (age - 27)
        + 0.2 * mv_proxy
    )

    mean = base_score.mean()
    std = base_score.std()
    if std > 0:
        score = (base_score - mean) / std
    else:
        score = base_score * 0.0

    return score


# ---------- HELPER FUNCTIONS ----------


def _ensure_base_price(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure a 'base_price' column in crore units (0.3, 0.5, 1.0, etc.).
    """
    base_cols = ["base_price", "Base Price", "baseprice"]
    found = None
    for c in base_cols:
        if c in df.columns:
            found = c
            break

    if found is None:
        df["base_price"] = 0.0
        return df

    bp = pd.to_numeric(df[found], errors="coerce").fillna(0.0)
    # If values look like lakhs (e.g. 30, 50, 100), convert to crore
    # Simple heuristic: if max > 10, divide by 100
    if bp.max() > 10:
        bp = bp / 100.0

    df["base_price"] = bp
    if found != "base_price":
        df.drop(columns=[found], inplace=True, errors="ignore")
    return df


def _aggregate_performance(perf: pd.DataFrame) -> pd.DataFrame:
    """
    Turn match/innings level performance into player-level aggregate features.
    Adds simple recency weighting across seasons.
    """
    if perf is None or perf.empty:
        return pd.DataFrame(
            {
                "player": [],
                "matches": [],
                "total_runs": [],
                "total_wickets": [],
                "avg_sr": [],
                "avg_eco": [],
                "recent_runs": [],
                "recent_wickets": [],
            }
        )

    dfp = perf.copy()

    def _col(name: str, fallback: str | None = None):
        if name in dfp.columns:
            return dfp[name]
        if fallback and fallback in dfp.columns:
            return dfp[fallback]
        return pd.Series(0, index=dfp.index)

    runs_raw = _col("runs")
    wickets_raw = _col("wickets")
    balls_faced_raw = _col("balls_faced")
    balls_bowled_raw = _col("balls_bowled")

    dfp["runs"] = pd.to_numeric(runs_raw, errors="coerce").fillna(0)
    dfp["wickets"] = pd.to_numeric(wickets_raw, errors="coerce").fillna(0)
    dfp["balls_faced"] = pd.to_numeric(balls_faced_raw, errors="coerce").fillna(0)
    dfp["balls_bowled"] = pd.to_numeric(balls_bowled_raw, errors="coerce").fillna(0)

    season_raw = _col("season", fallback="year")
    dfp["season"] = pd.to_numeric(season_raw, errors="coerce").fillna(0).astype(int)

    # Recency weights: latest 2 seasons heavier
    latest_season = int(dfp["season"].max())
    def _season_weight(s):
        if s >= latest_season - 1:
            return 0.6
        elif s >= latest_season - 3:
            return 0.3
        else:
            return 0.1

    dfp["season_weight"] = dfp["season"].apply(_season_weight)

    grp = dfp.groupby("player", as_index=False).agg(
        matches=("match_id", "nunique") if "match_id" in dfp.columns else ("runs", "size"),
        total_runs=("runs", "sum"),
        total_wickets=("wickets", "sum"),
        balls_faced=("balls_faced", "sum"),
        balls_bowled=("balls_bowled", "sum"),
    )

    # Weighted recent stats for batting/bowling impact
    weighted = dfp.groupby("player", as_index=False).agg(
        recent_runs=("runs", lambda x: np.sum(x * dfp.loc[x.index, "season_weight"])),
        recent_wickets=("wickets", lambda x: np.sum(x * dfp.loc[x.index, "season_weight"])),
    )

    grp = grp.merge(weighted, on="player", how="left")

    grp["avg_sr"] = np.where(
        grp["balls_faced"] > 0,
        grp["total_runs"] * 100.0 / grp["balls_faced"],
        0.0,
    )

    grp["avg_eco"] = np.where(
        grp["balls_bowled"] > 0,
        grp["total_runs"] * 6.0 / grp["balls_bowled"],
        0.0,
    )

    grp[["recent_runs", "recent_wickets"]] = grp[["recent_runs", "recent_wickets"]].fillna(0.0)
    return grp


def _add_bid_features(
    df: pd.DataFrame,
    bid_details: pd.DataFrame | None,
    auction_summary: pd.DataFrame | None,
) -> pd.DataFrame:
    if bid_details is not None and not bid_details.empty:
        b = bid_details.copy()
        b["player_name_lc"] = b["player_name"].astype(str).str.strip().str.lower()
        agg = b.groupby("player_name_lc").agg(
            avg_bid_amount=("bid_amount", "mean"),
            max_bid_amount=("bid_amount", "max"),
            bid_count=("bid_amount", "size"),
        ).reset_index()

        df["player_lc"] = df["player"].astype(str).str.strip().str.lower()
        df = df.merge(agg, left_on="player_lc", right_on="player_name_lc", how="left")
        df.drop(columns=["player_name_lc"], inplace=True, errors="ignore")
    else:
        df["avg_bid_amount"] = np.nan
        df["max_bid_amount"] = np.nan
        df["bid_count"] = 0

    # Normalize monetary bid features to crore units
    for col in ["avg_bid_amount", "max_bid_amount"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0) / 1.0e7  # if values are in INR, adjust as needed

    if auction_summary is not None and not auction_summary.empty:
        a = auction_summary.copy()
        name_col = None
        for cand in ["name", "player", "player_name"]:
            if cand in a.columns:
                name_col = cand
                break

        status_col = None
        for cand in ["auctionstatus", "status", "Auction Status", "Status"]:
            if cand in a.columns:
                status_col = cand
                break

        if name_col is not None and status_col is not None:
            a["player_lc"] = a[name_col].astype(str).str.strip().str.lower()
            a["sold_flag"] = a[status_col].astype(str).str.upper().eq("SOLD").astype(int)
            sold_agg = a.groupby("player_lc")["sold_flag"].mean().reset_index(name="sold_rate")
            df = df.merge(sold_agg, on="player_lc", how="left")
        else:
            df["sold_rate"] = 0.0
    else:
        df["sold_rate"] = np.nan

    df["bid_success_rate"] = df["sold_rate"].fillna(0.0)
    df[["avg_bid_amount", "max_bid_amount"]] = df[["avg_bid_amount", "max_bid_amount"]].fillna(0.0)
    df["bid_count"] = df["bid_count"].fillna(0).astype(int)
    return df


def _infer_tactical_role(row: pd.Series) -> str:
    role = str(row.get("role", "unknown")).lower()
    avg_sr = float(row.get("avg_sr", 0))
    avg_eco = float(row.get("avg_eco", 0))
    total_wickets = float(row.get("total_wickets", 0))

    if "wk" in role or "keeper" in role:
        return "wicket-keeper batter"
    if "allrounder" in role:
        if total_wickets >= 20:
            return "bowling all-rounder"
        else:
            return "batting all-rounder"
    if "bat" in role or "batter" in role:
        if avg_sr >= 145:
            return "finisher"
        else:
            return "top/middle-order batter"
    if "spin" in role or "spinner" in role:
        return "spin bowler"
    if "fast" in role or "pace" in role or "seamer" in role:
        if avg_eco <= 8:
            return "death bowler"
        else:
            return "pace bowler"
    return "multi-role player"
