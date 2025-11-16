"""
Merge game logs and advanced stats, and engineer additional features.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def calculate_usage_rate(player_fga: float, player_fta: float, player_to: float,
                         team_fga: float, team_fta: float, team_to: float,
                         team_minutes: float, player_minutes: float) -> float:
    """
    Calculate usage rate using the formula:
    Usage Rate = 100 * ((FGA + 0.44 * FTA + TO) * (Team Minutes / 5)) / 
                 ((Team FGA + 0.44 * Team FTA + Team TO) * Player Minutes)
    """
    if player_minutes == 0 or team_minutes == 0:
        return 0.0
    
    player_usage = player_fga + 0.44 * player_fta + player_to
    team_usage = team_fga + 0.44 * team_fta + team_to
    
    if team_usage == 0:
        return 0.0
    
    usage_rate = 100 * ((player_usage * (team_minutes / 5.0)) / 
                       (team_usage * player_minutes))
    return max(0.0, min(100.0, usage_rate))


def calculate_efficiency_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate efficiency metrics for players."""
    df = df.copy()
    
    # Field goal percentage
    df["fg_pct"] = df["FGM"] / df["FGA"].replace(0, np.nan)
    df["fg_pct"] = df["fg_pct"].fillna(0.0)
    
    # 3-point percentage
    df["fg3_pct"] = df["3PM"] / df["3PA"].replace(0, np.nan)
    df["fg3_pct"] = df["fg3_pct"].fillna(0.0)
    
    # Free throw percentage (FTM = FTA - (FTA - FTM), need FTM field)
    # Estimate FTM from points if not available
    if "FTM" not in df.columns:
        # Estimate: FTM ≈ (Points - 2*FGM - 3*3PM) / 1, but FGM already includes 3PM
        # Better: use FGM - 3PM for 2PM, then FTM = (Points - 2*(FGM-3PM) - 3*3PM)
        df["FTM"] = (df["points"] - 2 * (df["FGM"] - df["3PM"]) - 3 * df["3PM"]).clip(lower=0)
    df["ft_pct"] = df["FTM"] / df["FTA"].replace(0, np.nan)
    df["ft_pct"] = df["ft_pct"].fillna(0.0)
    
    # True shooting percentage (TS%)
    df["ts_pct"] = df["points"] / (2 * (df["FGA"] + 0.44 * df["FTA"])).replace(0, np.nan)
    df["ts_pct"] = df["ts_pct"].fillna(0.0)
    
    # Points per 36 minutes
    df["pts_per_36"] = (df["points"] / df["minutes"].replace(0, np.nan)) * 36
    df["pts_per_36"] = df["pts_per_36"].fillna(0.0)
    
    # Assists per 36 minutes
    df["ast_per_36"] = (df["assists"] / df["minutes"].replace(0, np.nan)) * 36
    df["ast_per_36"] = df["ast_per_36"].fillna(0.0)
    
    # Rebounds per 36 minutes
    df["reb_per_36"] = (df["rebounds"] / df["minutes"].replace(0, np.nan)) * 36
    df["reb_per_36"] = df["reb_per_36"].fillna(0.0)
    
    return df


def calculate_opponent_defense_ranking(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate opponent defense ranking (points allowed per game vs that opponent)."""
    df = df.copy()
    
    # Group by opponent and calculate average points allowed
    opponent_stats = df.groupby("opponent_id").agg({
        "points": "mean"
    }).reset_index()
    opponent_stats.columns = ["opponent_id", "opp_avg_points_allowed"]
    
    # Rank opponents by points allowed (lower is better defense)
    opponent_stats["opp_defense_rank"] = opponent_stats["opp_avg_points_allowed"].rank(ascending=True)
    
    # Merge back to main dataframe
    df = df.merge(opponent_stats, on="opponent_id", how="left")
    df["opp_defense_rank"] = df["opp_defense_rank"].fillna(df["opp_defense_rank"].median())
    
    # Normalize to 0-100 scale (lower rank = better defense)
    max_rank = df["opp_defense_rank"].max()
    if max_rank > 0:
        df["opp_defense_rank_normalized"] = (max_rank - df["opp_defense_rank"]) / max_rank * 100
    else:
        df["opp_defense_rank_normalized"] = 50.0
    
    return df


def calculate_rolling_z_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate rolling z-scores for points."""
    df = df.copy()
    df = df.sort_values(["player_id", "date"]).reset_index(drop=True)
    
    # Group by player and calculate rolling z-scores
    df["points_z_score_5"] = 0.0
    df["points_z_score_10"] = 0.0
    df["points_z_score_20"] = 0.0
    
    for player_id in df["player_id"].unique():
        player_mask = df["player_id"] == player_id
        player_indices = df[player_mask].index
        
        for idx in player_indices:
            player_data = df.loc[player_indices[:idx+1]]
            
            if len(player_data) >= 5:
                window_5 = player_data["points"].tail(5)
                mean_5 = window_5.mean()
                std_5 = window_5.std()
                if std_5 > 0:
                    df.loc[idx, "points_z_score_5"] = (df.loc[idx, "points"] - mean_5) / std_5
            
            if len(player_data) >= 10:
                window_10 = player_data["points"].tail(10)
                mean_10 = window_10.mean()
                std_10 = window_10.std()
                if std_10 > 0:
                    df.loc[idx, "points_z_score_10"] = (df.loc[idx, "points"] - mean_10) / std_10
            
            if len(player_data) >= 20:
                window_20 = player_data["points"].tail(20)
                mean_20 = window_20.mean()
                std_20 = window_20.std()
                if std_20 > 0:
                    df.loc[idx, "points_z_score_20"] = (df.loc[idx, "points"] - mean_20) / std_20
    
    return df


def calculate_trend_score(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate player trend score (last 7 games vs season average)."""
    df = df.copy()
    df = df.sort_values(["player_id", "date"]).reset_index(drop=True)
    
    df["trend_score"] = 0.0
    
    for player_id in df["player_id"].unique():
        player_mask = df["player_id"] == player_id
        player_data = df[player_mask].copy()
        
        if len(player_data) < 8:
            continue
        
        # Calculate season average (up to current game)
        for idx in range(7, len(player_data)):
            current_game_idx = player_data.index[idx]
            season_data = player_data.iloc[:idx]
            last_7 = player_data.iloc[idx-7:idx]
            
            if len(season_data) > 0 and len(last_7) > 0:
                season_avg = season_data["points"].mean()
                last_7_avg = last_7["points"].mean()
                
                if season_avg > 0:
                    trend = ((last_7_avg - season_avg) / season_avg) * 100
                    df.loc[current_game_idx, "trend_score"] = trend
    
    return df


def estimate_team_stats_for_usage(df: pd.DataFrame) -> pd.DataFrame:
    """Estimate team stats needed for usage rate calculation."""
    df = df.copy()
    
    # Group by team and date to estimate team totals
    team_stats = df.groupby(["team", "date"]).agg({
        "FGA": "sum",
        "FTA": "sum",
        "turnovers": "sum",
        "minutes": "sum"
    }).reset_index()
    team_stats.columns = ["team", "date", "team_fga", "team_fta", "team_to", "team_minutes"]
    
    # Merge back
    df = df.merge(team_stats, on=["team", "date"], how="left")
    
    # Fill missing values with estimates
    df["team_fga"] = df["team_fga"].fillna(df["FGA"] * 10)  # Rough estimate
    df["team_fta"] = df["team_fta"].fillna(df["FTA"] * 10)
    df["team_to"] = df["team_to"].fillna(df["turnovers"] * 10)
    df["team_minutes"] = df["team_minutes"].fillna(240.0)  # 5 players * 48 minutes
    
    # Calculate usage rate
    df["usage_rate"] = df.apply(
        lambda row: calculate_usage_rate(
            row["FGA"], row["FTA"], row["turnovers"],
            row["team_fga"], row["team_fta"], row["team_to"],
            row["team_minutes"], row["minutes"]
        ), axis=1
    )
    
    return df


def main():
    """Main function to merge game logs and advanced stats, and engineer features."""
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    # Load game logs
    logger.info("Loading game logs...")
    gamelogs_file = processed_dir / "gamelogs.csv"
    if not gamelogs_file.exists():
        logger.error(f"Game logs file not found: {gamelogs_file}")
        logger.error("Please run fetch_game_logs.py first")
        return
    
    df_logs = pd.read_csv(gamelogs_file)
    df_logs["date"] = pd.to_datetime(df_logs["date"])
    logger.info(f"Loaded {len(df_logs)} game log records")
    
    # Load advanced stats
    logger.info("Loading advanced stats...")
    advanced_stats_file = processed_dir / "advanced_stats.csv"
    if not advanced_stats_file.exists():
        logger.warning(f"Advanced stats file not found: {advanced_stats_file}")
        logger.warning("Creating placeholder advanced stats...")
        df_advanced = pd.DataFrame()
    else:
        df_advanced = pd.read_csv(advanced_stats_file)
        df_advanced["date"] = pd.to_datetime(df_advanced["date"])
        logger.info(f"Loaded {len(df_advanced)} advanced stat records")
    
    # Merge with advanced stats
    logger.info("Merging game logs with advanced stats...")
    if not df_advanced.empty:
        # Merge on team, date (and optionally game_id if available)
        merge_cols = ["team", "date"]
        if "game_id" in df_logs.columns and "game_id" in df_advanced.columns:
            merge_cols = ["game_id"]
        elif "opponent_id" in df_logs.columns and "opponent_id" in df_advanced.columns:
            merge_cols = ["team", "date"]
        
        df_merged = df_logs.merge(
            df_advanced[["team", "date", "possessions", "pace"]],
            on=["team", "date"],
            how="left"
        )
    else:
        df_merged = df_logs.copy()
        df_merged["possessions"] = 100.0  # Default
        df_merged["pace"] = 100.0  # Default
    
    # Fill missing advanced stats with defaults
    df_merged["possessions"] = df_merged["possessions"].fillna(100.0)
    df_merged["pace"] = df_merged["pace"].fillna(100.0)
    
    # Engineer features
    logger.info("Calculating efficiency metrics...")
    df_merged = calculate_efficiency_metrics(df_merged)
    
    logger.info("Estimating team stats for usage rate...")
    df_merged = estimate_team_stats_for_usage(df_merged)
    
    logger.info("Calculating opponent defense rankings...")
    df_merged = calculate_opponent_defense_ranking(df_merged)
    
    logger.info("Calculating rolling z-scores...")
    df_merged = calculate_rolling_z_scores(df_merged)
    
    logger.info("Calculating trend scores...")
    df_merged = calculate_trend_score(df_merged)
    
    # Sort by player and date
    df_merged = df_merged.sort_values(["player_id", "date"]).reset_index(drop=True)
    
    # Save merged and engineered features
    output_file = processed_dir / "merged_features.csv"
    df_merged.to_csv(output_file, index=False)
    logger.info(f"\nSaved merged features to {output_file}")
    logger.info(f"Total records: {len(df_merged)}")
    logger.info(f"Total columns: {len(df_merged.columns)}")
    logger.info(f"\nColumns: {', '.join(df_merged.columns.tolist())}")
    
    # Display sample statistics
    logger.info(f"\nSample statistics:")
    logger.info(f"Usage rate range: {df_merged['usage_rate'].min():.2f} - {df_merged['usage_rate'].max():.2f}")
    logger.info(f"TS% range: {df_merged['ts_pct'].min():.3f} - {df_merged['ts_pct'].max():.3f}")
    logger.info(f"Trend score range: {df_merged['trend_score'].min():.2f} - {df_merged['trend_score'].max():.2f}")


if __name__ == "__main__":
    main()

