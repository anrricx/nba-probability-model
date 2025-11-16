"""
Fetch player game logs from balldontlie API for past 5 seasons.
Handles rate limiting, retries, and normalizes data to CSV.
"""
import requests
import time
import json
import pandas as pd
from datetime import datetime
from pathlib import Path
import logging
from typing import List, Dict, Optional
from collections import defaultdict

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

BASE_URL = "https://www.balldontlie.io/api/v1"
SEASONS = [2023, 2022, 2021, 2020, 2019]  # Past 5 seasons
RATE_LIMIT_DELAY = 1.5  # seconds between requests
MAX_RETRIES = 5
RETRY_DELAY = 5  # seconds before retry


class BallDontLieAPI:
    """Wrapper for balldontlie API with rate limiting and retry logic."""
    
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
    
    def get_all_players(self) -> List[Dict]:
        """Fetch all players from the API."""
        logger.info("Fetching all players...")
        all_players = []
        page = 1
        per_page = 100
        
        while True:
            data = self._make_request("players", params={"page": page, "per_page": per_page})
            if not data or not data.get("data"):
                break
            
            all_players.extend(data["data"])
            
            if len(all_players) >= data.get("meta", {}).get("total_count", 0):
                break
            
            page += 1
            if page > data.get("meta", {}).get("total_pages", 1):
                break
        
        logger.info(f"Fetched {len(all_players)} players")
        return all_players
    
    def get_player_stats(self, player_id: int, season: int) -> List[Dict]:
        """Fetch game logs for a specific player and season."""
        stats = []
        page = 1
        per_page = 100
        
        while True:
            params = {
                "player_ids[]": player_id,
                "seasons[]": season,
                "page": page,
                "per_page": per_page
            }
            data = self._make_request("stats", params=params)
            
            if not data or not data.get("data"):
                break
            
            stats.extend(data["data"])
            
            meta = data.get("meta", {})
            if page >= meta.get("total_pages", 1):
                break
            
            page += 1
        
        return stats


def calculate_rest_days(games: List[Dict]) -> List[int]:
    """Calculate rest days between games."""
    rest_days = [0]  # First game has no rest days
    
    for i in range(1, len(games)):
        current_date = datetime.strptime(games[i]["game"]["date"], "%Y-%m-%dT%H:%M:%S.000Z")
        prev_date = datetime.strptime(games[i-1]["game"]["date"], "%Y-%m-%dT%H:%M:%S.000Z")
        rest = (current_date - prev_date).days - 1
        rest_days.append(max(0, rest))
    
    return rest_days


def calculate_rolling_stats(values: List[float], window: int) -> List[float]:
    """Calculate rolling averages for a list of values."""
    rolling = []
    for i in range(len(values)):
        start_idx = max(0, i - window + 1)
        window_values = values[start_idx:i+1]
        if window_values:
            rolling.append(sum(window_values) / len(window_values))
        else:
            rolling.append(0.0)
    return rolling


def calculate_rolling_std(values: List[float], window: int) -> List[float]:
    """Calculate rolling standard deviation."""
    import statistics
    rolling_std = []
    for i in range(len(values)):
        start_idx = max(0, i - window + 1)
        window_values = values[start_idx:i+1]
        if len(window_values) > 1:
            rolling_std.append(statistics.stdev(window_values))
        else:
            rolling_std.append(0.0)
    return rolling_std


def normalize_game_logs(season_data: Dict[int, List[Dict]]) -> pd.DataFrame:
    """Normalize game log data into a DataFrame with all required columns."""
    rows = []
    
    for player_id, games in season_data.items():
        if not games:
            continue
        
        # Sort games by date
        games = sorted(games, key=lambda x: x["game"]["date"])
        
        # Calculate rest days
        rest_days = calculate_rest_days(games)
        
        # Extract values for rolling calculations
        points_list = [g.get("pts", 0) or 0 for g in games]
        rebounds_list = [g.get("reb", 0) or 0 for g in games]
        assists_list = [g.get("ast", 0) or 0 for g in games]
        minutes_list = [g.get("min", "0:00") for g in games]
        
        # Convert minutes to float
        def minutes_to_float(min_str: str) -> float:
            if not min_str or min_str == "":
                return 0.0
            try:
                parts = str(min_str).split(":")
                return float(parts[0]) + float(parts[1]) / 60.0 if len(parts) == 2 else float(parts[0])
            except:
                return 0.0
        
        minutes_float = [minutes_to_float(m) for m in minutes_list]
        
        # Calculate rolling averages and std
        rolling_avg_5 = calculate_rolling_stats(points_list, 5)
        rolling_avg_10 = calculate_rolling_stats(points_list, 10)
        rolling_avg_20 = calculate_rolling_stats(points_list, 20)
        rolling_std_5 = calculate_rolling_std(points_list, 5)
        rolling_std_10 = calculate_rolling_std(points_list, 10)
        rolling_std_20 = calculate_rolling_std(points_list, 20)
        
        for idx, game in enumerate(games):
            game_info = game.get("game", {})
            team_info = game.get("team", {})
            
            # Determine game location
            is_home = game_info.get("home_team_id") == team_info.get("id")
            location = "home" if is_home else "away"
            
            row = {
                "player_id": player_id,
                "player_name": f"{game.get('player', {}).get('first_name', '')} {game.get('player', {}).get('last_name', '')}".strip(),
                "game_id": game_info.get("id", 0),
                "date": game_info.get("date", ""),
                "season": game_info.get("season", ""),
                "team": team_info.get("abbreviation", ""),
                "opponent_id": game_info.get("visitor_team_id") if is_home else game_info.get("home_team_id"),
                "opponent": "",  # Will be filled later if needed
                "points": game.get("pts", 0) or 0,
                "rebounds": game.get("reb", 0) or 0,
                "assists": game.get("ast", 0) or 0,
                "minutes": minutes_float[idx],
                "FGA": game.get("fga", 0) or 0,
                "FGM": game.get("fgm", 0) or 0,
                "FTA": game.get("fta", 0) or 0,
                "3PA": game.get("fg3a", 0) or 0,
                "3PM": game.get("fg3m", 0) or 0,
                "turnovers": game.get("turnover", 0) or 0,
                "game_location": location,
                "rest_days": rest_days[idx],
                "rolling_avg_5": rolling_avg_5[idx],
                "rolling_avg_10": rolling_avg_10[idx],
                "rolling_avg_20": rolling_avg_20[idx],
                "rolling_std_5": rolling_std_5[idx],
                "rolling_std_10": rolling_std_10[idx],
                "rolling_std_20": rolling_std_20[idx],
            }
            rows.append(row)
    
    df = pd.DataFrame(rows)
    return df


def fetch_season_data(api: BallDontLieAPI, season: int, players: List[Dict]) -> Dict[int, List[Dict]]:
    """Fetch all game logs for a specific season."""
    logger.info(f"Fetching game logs for season {season}...")
    season_data = defaultdict(list)
    
    total_players = len(players)
    for idx, player in enumerate(players, 1):
        player_id = player["id"]
        player_name = f"{player.get('first_name', '')} {player.get('last_name', '')}"
        
        if idx % 50 == 0:
            logger.info(f"Processing player {idx}/{total_players} ({player_name})")
        
        stats = api.get_player_stats(player_id, season)
        if stats:
            season_data[player_id].extend(stats)
    
    logger.info(f"Fetched {sum(len(v) for v in season_data.values())} game logs for season {season}")
    return season_data


def main():
    """Main function to fetch and process all game logs."""
    # Create output directories
    raw_dir = Path("data/raw")
    processed_dir = Path("data/processed")
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    api = BallDontLieAPI()
    
    # Fetch all players once
    players = api.get_all_players()
    
    # Fetch data for each season
    all_seasons_data = {}
    for season in SEASONS:
        season_data = fetch_season_data(api, season, players)
        all_seasons_data[season] = season_data
        
        # Save raw JSON
        raw_file = raw_dir / f"games_{season}.json"
        with open(raw_file, "w") as f:
            json.dump(season_data, f, indent=2)
        logger.info(f"Saved raw data to {raw_file}")
    
    # Normalize all seasons into single DataFrame
    logger.info("Normalizing game logs...")
    all_dfs = []
    
    for season in SEASONS:
        if season in all_seasons_data:
            df = normalize_game_logs(all_seasons_data[season])
            all_dfs.append(df)
    
    if all_dfs:
        combined_df = pd.concat(all_dfs, ignore_index=True)
        
        # Sort by date and player
        combined_df["date"] = pd.to_datetime(combined_df["date"])
        combined_df = combined_df.sort_values(["player_id", "date"]).reset_index(drop=True)
        
        # Save to CSV
        output_file = processed_dir / "gamelogs.csv"
        combined_df.to_csv(output_file, index=False)
        logger.info(f"Saved normalized data to {output_file}")
        logger.info(f"Total records: {len(combined_df)}")
        logger.info(f"Columns: {', '.join(combined_df.columns)}")
    else:
        logger.error("No data to process!")


if __name__ == "__main__":
    main()

