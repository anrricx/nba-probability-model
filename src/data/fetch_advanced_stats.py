"""
Fetch advanced box score statistics (pace, possessions) from balldontlie API.
Calculates pace and possessions from available game data.
"""
import requests
import time
import json
import pandas as pd
from pathlib import Path
import logging
from typing import Dict, Optional
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

BASE_URL = "https://www.balldontlie.io/api/v1"
SEASONS = [2023, 2022, 2021, 2020, 2019]
RATE_LIMIT_DELAY = 1.5
MAX_RETRIES = 5
RETRY_DELAY = 5


class BallDontLieAPI:
    """Wrapper for balldontlie API with rate limiting."""
    
    def __init__(self):
        self.session = requests.Session()
        self.last_request_time = 0
    
    def _rate_limit(self):
        """Enforce rate limiting."""
        elapsed = time.time() - self.last_request_time
        if elapsed < RATE_LIMIT_DELAY:
            time.sleep(RATE_LIMIT_DELAY - elapsed)
        self.last_request_time = time.time()
    
    def _make_request(self, endpoint: str, params: Dict = None, retry_count: int = 0) -> Optional[Dict]:
        """Make API request with retry logic."""
        self._rate_limit()
        
        try:
            url = f"{BASE_URL}/{endpoint}"
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            if retry_count < MAX_RETRIES:
                logger.warning(f"Request failed (attempt {retry_count + 1}/{MAX_RETRIES}): {e}")
                time.sleep(RETRY_DELAY * (retry_count + 1))
                return self._make_request(endpoint, params, retry_count + 1)
            else:
                logger.error(f"Max retries reached for {endpoint}: {e}")
                return None
    
    def get_all_teams(self) -> list:
        """Fetch all teams."""
        logger.info("Fetching all teams...")
        data = self._make_request("teams", params={"per_page": 100})
        if data and data.get("data"):
            logger.info(f"Fetched {len(data['data'])} teams")
            return data["data"]
        return []
    
    def get_game_stats(self, game_id: int) -> Optional[Dict]:
        """Fetch stats for a specific game."""
        return self._make_request("stats", params={"game_ids[]": game_id, "per_page": 100})


def calculate_possessions(team_stats: list, opponent_stats: list) -> float:
    """
    Estimate possessions using the formula:
    Possessions = FGA - OReb + TO + (0.44 * FTA)
    Average possessions for both teams.
    """
    if not team_stats or not opponent_stats:
        return 100.0  # Default pace estimate
    
    team_fga = sum(s.get("fga", 0) or 0 for s in team_stats)
    team_oreb = sum(s.get("oreb", 0) or 0 for s in team_stats)
    team_to = sum(s.get("turnover", 0) or 0 for s in team_stats)
    team_fta = sum(s.get("fta", 0) or 0 for s in team_stats)
    
    opp_fga = sum(s.get("fga", 0) or 0 for s in opponent_stats)
    opp_oreb = sum(s.get("oreb", 0) or 0 for s in opponent_stats)
    opp_to = sum(s.get("turnover", 0) or 0 for s in opponent_stats)
    opp_fta = sum(s.get("fta", 0) or 0 for s in opponent_stats)
    
    team_poss = team_fga - team_oreb + team_to + (0.44 * team_fta)
    opp_poss = opp_fga - opp_oreb + opp_to + (0.44 * opp_fta)
    
    # Average of both estimates for accuracy
    avg_poss = (team_poss + opp_poss) / 2.0
    return max(60.0, avg_poss)  # Minimum reasonable value


def calculate_pace(possessions: float, minutes: float = 48.0) -> float:
    """Calculate pace (possessions per 48 minutes)."""
    if minutes == 0:
        return 100.0
    return (possessions / minutes) * 48.0


def calculate_advanced_stats_from_logs(season: int) -> pd.DataFrame:
    """Calculate advanced stats from game logs for a season."""
    logger.info(f"Calculating advanced stats for season {season}...")
    
    # Load game logs if they exist
    raw_dir = Path("data/raw")
    log_file = raw_dir / f"games_{season}.json"
    
    if not log_file.exists():
        logger.warning(f"Game logs not found for season {season}: {log_file}")
        logger.warning("Run fetch_game_logs.py first to calculate advanced stats")
        return pd.DataFrame()
    
    with open(log_file, "r") as f:
        season_data = json.load(f)
    
    # Aggregate stats by game and team
    game_team_stats = {}
    
    for player_id, games in season_data.items():
        for game in games:
            game_info = game.get("game", {})
            team_info = game.get("team", {})
            
            game_id = game_info.get("id")
            game_date = game_info.get("date", "")
            team_id = team_info.get("id")
            opponent_id = game_info.get("visitor_team_id") if game_info.get("home_team_id") == team_id else game_info.get("home_team_id")
            
            if not game_id or not team_id:
                continue
            
            key = (game_id, team_id)
            if key not in game_team_stats:
                game_team_stats[key] = {
                    "game_id": game_id,
                    "date": game_date,
                    "season": season,
                    "team_id": team_id,
                    "team": team_info.get("abbreviation", ""),
                    "opponent_id": opponent_id,
                    "FGA": 0,
                    "FTA": 0,
                    "TO": 0,
                    "OReb": 0,
                }
            
            game_team_stats[key]["FGA"] += game.get("fga", 0) or 0
            game_team_stats[key]["FTA"] += game.get("fta", 0) or 0
            game_team_stats[key]["TO"] += game.get("turnover", 0) or 0
            game_team_stats[key]["OReb"] += game.get("oreb", 0) or 0
    
    # Calculate possessions for each game
    advanced_stats = []
    game_groups = {}
    
    for key, stats in game_team_stats.items():
        game_id = stats["game_id"]
        if game_id not in game_groups:
            game_groups[game_id] = []
        game_groups[game_id].append(stats)
    
    for game_id, teams in game_groups.items():
        if len(teams) != 2:
            continue
        
        team1, team2 = teams
        
        # Calculate possessions using team stats
        team1_poss = team1["FGA"] - team1["OReb"] + team1["TO"] + (0.44 * team1["FTA"])
        team2_poss = team2["FGA"] - team2["OReb"] + team2["TO"] + (0.44 * team2["FTA"])
        avg_poss = (team1_poss + team2_poss) / 2.0
        avg_poss = max(60.0, avg_poss)
        pace = calculate_pace(avg_poss)
        
        # Create entries for both teams
        for team in [team1, team2]:
            advanced_stats.append({
                "game_id": game_id,
                "date": team["date"],
                "season": season,
                "team_id": team["team_id"],
                "team": team["team"],
                "opponent_id": team["opponent_id"],
                "opponent": "",
                "possessions": round(avg_poss, 2),
                "pace": round(pace, 2),
            })
    
    return pd.DataFrame(advanced_stats)


def main():
    """Main function to fetch advanced stats for all seasons."""
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    all_advanced_stats = []
    
    for season in SEASONS:
        logger.info(f"\n{'='*50}")
        logger.info(f"Processing season {season}")
        logger.info(f"{'='*50}")
        
        season_df = calculate_advanced_stats_from_logs(season)
        if not season_df.empty:
            all_advanced_stats.append(season_df)
            logger.info(f"Collected {len(season_df)} records for season {season}")
    
    if all_advanced_stats:
        combined_df = pd.concat(all_advanced_stats, ignore_index=True)
        combined_df["date"] = pd.to_datetime(combined_df["date"])
        combined_df = combined_df.sort_values(["date", "team_id"]).reset_index(drop=True)
        
        output_file = processed_dir / "advanced_stats.csv"
        combined_df.to_csv(output_file, index=False)
        logger.info(f"\nSaved advanced stats to {output_file}")
        logger.info(f"Total records: {len(combined_df)}")
        logger.info(f"Columns: {', '.join(combined_df.columns)}")
    else:
        logger.error("No advanced stats data collected!")


if __name__ == "__main__":
    main()

