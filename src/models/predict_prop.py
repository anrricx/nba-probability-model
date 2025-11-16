"""
CLI script for predicting NBA player season points and analyzing betting props.

This script loads a trained model, finds a specific player/season, and provides
betting recommendations based on model predictions.
"""
import pandas as pd
import numpy as np
import pickle
import argparse
import joblib
from pathlib import Path
from scipy import stats
from difflib import get_close_matches
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Setup paths - handle running from root or from src/models/
# Get the project root (assuming we're in src/models/ or src/)
script_dir = Path(__file__).parent
project_root = script_dir.parent.parent  # Go up two levels from src/models/

# Try to find project root by looking for common directories
if not (project_root / "data").exists():
    project_root = script_dir.parent  # Maybe we're in src/ already
if not (project_root / "data").exists():
    project_root = Path.cwd()  # Fall back to current working directory

MODELS_DIR = project_root / "models"
PROCESSED_DIR = project_root / "data" / "processed"


def safe_float(value, default=0.0, name="value"):
    """
    Safely convert a value to float with logging.
    
    Args:
        value: Value to convert
        default: Default value if conversion fails
        name: Name of the value for logging
        
    Returns:
        Float value or default
    """
    if value is None:
        logger.warning(f"{name} is None, using default {default}")
        return default
    
    try:
        result = float(value)
        if not isinstance(result, (int, float)) or (isinstance(result, float) and (result != result)):  # Check for NaN
            logger.warning(f"{name} is invalid ({value}), using default {default}")
            return default
        return result
    except (ValueError, TypeError) as e:
        logger.warning(f"Failed to convert {name} ({value}) to float: {e}, using default {default}")
        return default


def load_model_and_features():
    """
    Load the trained model and feature names.
    
    Returns:
        Tuple of (model, feature_names, metadata)
    """
    model_path = MODELS_DIR / "best_points_model.pkl"
    features_path = MODELS_DIR / "features_points.pkl"
    metadata_path = MODELS_DIR / "model_metadata.pkl"
    
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "Please run train_model.py first."
        )
    
    if not features_path.exists():
        raise FileNotFoundError(
            f"Feature names file not found: {features_path}\n"
            "Please run train_model.py first."
        )
    
    model = joblib.load(model_path)
    
    with open(features_path, 'rb') as f:
        feature_names = pickle.load(f)
    
    metadata = None
    if metadata_path.exists():
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
    
    return model, feature_names, metadata


def load_training_data() -> pd.DataFrame:
    """
    Load the processed training data CSV used in model training.
    Tries processed_data.csv first, then falls back to train.csv + test.csv.
    
    Returns:
        DataFrame with processed training data
    """
    # Try processed_data.csv first (full dataset)
    processed_path = PROCESSED_DIR / "processed_data.csv"
    
    if processed_path.exists():
        print(f"Loading data from {processed_path}...")
        df = pd.read_csv(processed_path)
        return df
    
    # Fallback to train.csv + test.csv
    train_path = PROCESSED_DIR / "train.csv"
    test_path = PROCESSED_DIR / "test.csv"
    
    if train_path.exists() and test_path.exists():
        print(f"Loading data from {train_path} and {test_path}...")
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        df = pd.concat([train_df, test_df], ignore_index=True)
        return df
    
    # If neither exists, raise error
    raise FileNotFoundError(
        f"Training data not found in {PROCESSED_DIR}\n"
        "Please run data_prep.py first to create processed data files.\n"
        "Expected one of: processed_data.csv, or train.csv + test.csv"
    )


def find_player_season(df: pd.DataFrame, player_name: str, season: int):
    """
    Find a specific player-season row in the dataset.
    
    Args:
        df: DataFrame with player data
        player_name: Name of the player
        season: Season year (e.g., 2018)
        
    Returns:
        Row as Series if found
        
    Raises:
        ValueError: If player/season not found
    """
    # Try exact match first on player_name
    mask = df['player_name'].str.lower() == player_name.lower()
    player_matches = df[mask]
    
    if len(player_matches) == 0:
        # Try fuzzy matching on player name
        all_players = df['player_name'].unique()
        close_matches = get_close_matches(player_name, all_players, n=3, cutoff=0.6)
        
        if close_matches:
            # Get available seasons for the first close match
            close_match_data = df[df['player_name'].str.lower() == close_matches[0].lower()]
            if 'season_year' in close_match_data.columns:
                available_seasons = sorted(close_match_data['season_year'].unique().tolist())
            else:
                available_seasons = sorted(close_match_data['season'].unique().tolist())
            
            raise ValueError(
                f"Player '{player_name}' not found.\n"
                f"Did you mean one of these?\n" + 
                "\n".join(f"  - {name}" for name in close_matches) + "\n" +
                f"Available seasons for '{close_matches[0]}': {available_seasons}"
            )
        else:
            raise ValueError(
                f"Player '{player_name}' not found.\n"
                "Please check the player name."
            )
    
    # Filter by season
    if 'season_year' in df.columns:
        season_mask = player_matches['season_year'] == season
        matches = player_matches[season_mask]
        
        if len(matches) > 0:
            return matches.iloc[0]
    else:
        # Fallback to season string match
        season_str = f"{season}-{str(season+1)[2:]}"
        season_mask = player_matches['season'].str.contains(str(season), na=False)
        matches = player_matches[season_mask]
        
        if len(matches) > 0:
            return matches.iloc[0]
    
    # Player found but season not found
    available_seasons = sorted(player_matches['season_year'].unique().tolist()) if 'season_year' in player_matches.columns else sorted(player_matches['season'].unique().tolist())
    raise ValueError(
        f"Player '{player_name}' found, but season {season} not found.\n"
        f"Available seasons for {player_name}: {available_seasons}"
    )


def prepare_features(row: pd.Series, feature_names: list) -> np.ndarray:
    """
    Prepare feature vector from a player-season row using the same
    feature_names the model was trained with.
    
    Args:
        row: Player-season row from DataFrame
        feature_names: List of feature names expected by model
        
    Returns:
        Feature vector as numpy array (1, n_features)
    """
    feature_vector = []
    
    for feature in feature_names:
        if feature in row.index:
            value = row[feature]
            # Handle NaN - fill with 0 (same as training)
            if pd.isna(value):
                value = 0.0
            feature_vector.append(float(value))
        else:
            # Feature missing, use 0 (for one-hot encoded features not present)
            feature_vector.append(0.0)
    
    return np.array(feature_vector).reshape(1, -1)


def american_to_decimal(american_odds: int) -> float:
    """
    Convert American odds to decimal odds.
    
    Args:
        american_odds: American odds (e.g., -110)
        
    Returns:
        Decimal odds
    """
    # Defensive guard: handle None
    if american_odds is None:
        logger.warning("American odds is None, using default -110")
        american_odds = -110
    
    try:
        american_odds = int(american_odds)
    except (ValueError, TypeError):
        logger.warning(f"Invalid American odds: {american_odds}, using default -110")
        american_odds = -110
    
    if american_odds > 0:
        return (american_odds / 100) + 1
    else:
        return (100 / abs(american_odds)) + 1


def calculate_probabilities(prediction: float, residual_std: float, line: float) -> dict:
    """
    Calculate win probabilities using normal distribution.
    
    Args:
        prediction: Model prediction
        residual_std: Standard deviation of residuals from training
        line: Betting line
        
    Returns:
        Dictionary with probabilities
    """
    # Defensive guards: ensure all values are valid floats
    prediction = safe_float(prediction, default=0.0, name="prediction")
    residual_std = safe_float(residual_std, default=1.0, name="residual_std")
    line = safe_float(line, default=0.0, name="line")
    
    # Defensive guard: std cannot be 0 or None
    if residual_std is None or residual_std <= 0:
        residual_std = 1.0
        logger.warning(f"Residual std was invalid ({residual_std}), set to 1.0")
    
    try:
        # Use normal distribution with prediction as mean and residual std as scale
        prob_over = 1 - stats.norm.cdf(line, loc=prediction, scale=residual_std)
        prob_under = stats.norm.cdf(line, loc=prediction, scale=residual_std)
        
        # Ensure probabilities are valid
        prob_over = safe_float(prob_over, default=0.5, name="prob_over")
        prob_under = safe_float(prob_under, default=0.5, name="prob_under")
        
        # Clamp to [0, 1]
        prob_over = max(0.0, min(1.0, prob_over))
        prob_under = max(0.0, min(1.0, prob_under))
        
    except Exception as e:
        logger.error(f"Probability calculation failed: {e}")
        prob_over = 0.5
        prob_under = 0.5
    
    return {
        'prob_over': prob_over,
        'prob_under': prob_under
    }


def calculate_ev(win_prob: float, decimal_odds: float) -> float:
    """
    Calculate expected value (EV).
    
    Args:
        win_prob: Probability of winning
        decimal_odds: Decimal odds
        
    Returns:
        Expected value as percentage
    """
    # Defensive guards: ensure all values are valid floats
    win_prob = safe_float(win_prob, default=0.5, name="win_prob")
    decimal_odds = safe_float(decimal_odds, default=1.909, name="decimal_odds")
    
    # Clamp win_prob to [0, 1] - ensure it's a float first
    win_prob_float = float(win_prob) if win_prob is not None and isinstance(win_prob, (int, float)) else 0.5
    win_prob = max(0.0, min(1.0, win_prob_float))
    
    # Ensure decimal_odds is positive - check None first
    if decimal_odds is None or not isinstance(decimal_odds, (int, float)):
        logger.warning(f"Decimal odds was None or invalid type, using default 1.909")
        decimal_odds = 1.909
    else:
        decimal_odds = float(decimal_odds)
        if decimal_odds <= 0:
            logger.warning(f"Decimal odds was <= 0 ({decimal_odds}), using default 1.909")
            decimal_odds = 1.909
    
    try:
        # EV = (win_prob * decimal_odds - 1) * 100
        ev = (win_prob * decimal_odds - 1) * 100
        return safe_float(ev, default=0.0, name="ev")
    except Exception as e:
        logger.error(f"EV calculation failed: {e}")
        return 0.0


def calculate_kelly_fraction(win_prob: float, decimal_odds: float) -> float:
    """
    Calculate Kelly fraction (optimal bet sizing).
    
    Args:
        win_prob: Probability of winning
        decimal_odds: Decimal odds
        
    Returns:
        Kelly fraction (fraction of bankroll to bet)
    """
    # Defensive guards: ensure all values are valid floats
    win_prob = safe_float(win_prob, default=0.5, name="win_prob")
    decimal_odds = safe_float(decimal_odds, default=1.909, name="decimal_odds")
    
    # Clamp win_prob to [0, 1] - ensure it's a float first
    win_prob_float = float(win_prob) if win_prob is not None and isinstance(win_prob, (int, float)) else 0.5
    win_prob = max(0.0, min(1.0, win_prob_float))
    
    # Ensure decimal_odds is positive - check None first
    if decimal_odds is None or not isinstance(decimal_odds, (int, float)):
        logger.warning(f"Decimal odds was None or invalid type, using default 1.909")
        decimal_odds = 1.909
    else:
        decimal_odds = float(decimal_odds)
        if decimal_odds <= 0:
            logger.warning(f"Decimal odds was <= 0 ({decimal_odds}), using default 1.909")
            decimal_odds = 1.909
    
    try:
        # Kelly Criterion: f = (bp - q) / b
        # where b = odds - 1, p = win_prob, q = 1 - win_prob
        b = decimal_odds - 1
        p = win_prob
        q = 1 - win_prob
        
        if b * p <= q:
            # Not a positive EV bet
            return 0.0
        
        kelly = (b * p - q) / b
        # Cap Kelly at 0.25 (25% of bankroll) for safety
        kelly = safe_float(kelly, default=0.0, name="kelly")
        return max(0.0, min(kelly, 0.25))
    except Exception as e:
        logger.error(f"Kelly calculation failed: {e}")
        return 0.0


def get_recommendation(edge: float, ev: float) -> str:
    """
    Get betting recommendation based on edge and EV.
    
    Args:
        edge: Difference between prediction and line
        ev: Expected value percentage
        
    Returns:
        Recommendation string
    """
    # Defensive guards: ensure all values are valid floats
    edge = safe_float(edge, default=0.0, name="edge")
    ev = safe_float(ev, default=0.0, name="ev")
    
    try:
        if abs(edge) < 0.5 or ev < 1.0:
            return "PASS"
        elif edge > 0:
            return "BET OVER"
        else:
            return "BET UNDER"
    except Exception as e:
        logger.error(f"Recommendation calculation failed: {e}")
        return "PASS"


def predict_prop(player_name: str, season: int, line: float, odds: int = -110):
    """
    Main prediction function.
    
    Args:
        player_name: Name of the player
        season: Season year
        line: Betting line
        odds: American odds (default -110)
    """
    print("\n" + "="*60)
    print("NBA SEASON POINTS PROP PREDICTION")
    print("="*60)
    
    # Load model and feature names
    print("Loading model...")
    model, feature_names, metadata = load_model_and_features()
    print(f"  Model loaded with {len(feature_names)} features")
    
    # Load training data
    print("Loading training data...")
    df = load_training_data()
    print(f"  Loaded {len(df)} records")
    
    # Find player-season
    print(f"\nSearching for {player_name} ({season})...")
    row = find_player_season(df, player_name, season)
    
    player_display_name = row['player_name']
    season_display = season
    
    print(f"Found: {player_display_name} ({season_display})")
    
    # Prepare features using the same feature_names from training
    print("Preparing feature vector...")
    X = prepare_features(row, feature_names)
    
    # Make prediction with defensive guards
    try:
        prediction_raw = model.predict(X)[0]
        prediction = safe_float(prediction_raw, default=0.0, name="prediction")
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        prediction = 0.0
    
    # Ensure prediction is a valid float
    if prediction is None or not isinstance(prediction, (int, float)):
        prediction = 0.0
    
    prediction = float(prediction)
    
    # Calculate edge with defensive guards
    line_float = safe_float(line, default=0.0, name="line")
    edge = prediction - line_float
    edge = safe_float(edge, default=0.0, name="edge")
    edge = float(edge) if edge is not None else 0.0
    
    # Get residual std from metadata or calculate default with defensive guards
    residual_std = 1.0  # Default fallback
    if metadata and 'residual_std' in metadata:
        residual_std_raw = metadata['residual_std']
        residual_std = safe_float(residual_std_raw, default=prediction * 0.15 if prediction > 0 else 1.0, name="residual_std")
    else:
        # Default estimate: 15% of prediction, but at least 1.0
        residual_std = max(safe_float(prediction * 0.15, default=1.0, name="residual_std"), 1.0)
    
    # Defensive guard: std cannot be None or 0
    residual_std = safe_float(residual_std, default=1.0, name="residual_std_final")
    if residual_std is None or residual_std == 0:
        residual_std = 1.0
    
    residual_std = float(residual_std)
    
    # Calculate probabilities
    probs = calculate_probabilities(prediction, residual_std, line_float)
    
    # Determine win probability based on edge direction with defensive guards
    edge_float = float(edge) if edge is not None and isinstance(edge, (int, float)) else 0.0
    if edge_float > 0:
        win_prob_raw = probs.get('prob_over', 0.5)
        direction = "over"
    else:
        win_prob_raw = probs.get('prob_under', 0.5)
        direction = "under"
    
    win_prob = safe_float(win_prob_raw, default=0.5, name="win_probability")
    if win_prob is None:
        win_prob = 0.5
    
    win_prob_float = float(win_prob) if win_prob is not None and isinstance(win_prob, (int, float)) else 0.5
    win_prob = max(0.0, min(1.0, win_prob_float))
    
    # Calculate decimal odds
    decimal_odds = american_to_decimal(odds)
    decimal_odds = safe_float(decimal_odds, default=1.909, name="decimal_odds")
    decimal_odds = float(decimal_odds) if decimal_odds is not None else 1.909
    
    # Calculate EV and Kelly
    ev = calculate_ev(win_prob, decimal_odds)
    ev = safe_float(ev, default=0.0, name="ev")
    ev = float(ev) if ev is not None else 0.0
    
    kelly_fraction = calculate_kelly_fraction(win_prob, decimal_odds)
    kelly_fraction = safe_float(kelly_fraction, default=0.0, name="kelly")
    kelly_fraction = float(kelly_fraction) if kelly_fraction is not None else 0.0
    kelly_fraction = max(0.0, min(kelly_fraction, 0.25))
    
    # Get recommendation
    recommendation = get_recommendation(edge_float, ev)
    
    # Print results
    print("\n" + "-"*60)
    print(f"PLAYER: {player_display_name} ({season_display})")
    print(f"LINE: {line}")
    print(f"MODEL PREDICTION: {prediction:.2f}")
    print(f"EDGE: {edge:+.2f} (leans {direction})")
    print(f"WIN PROBABILITY: {win_prob*100:.1f}%")
    print(f"EXPECTED VALUE: {ev:+.1f}%")
    print(f"KELLY STAKE: {kelly_fraction:.3f} (fraction of bankroll)")
    print(f"RECOMMENDATION: {recommendation}")
    print("-"*60)
    
    # Additional stats
    if 'pts' in row.index:
        actual_pts = row['pts']
        print(f"\nActual Season Average: {actual_pts:.2f}")
    
    print("="*60 + "\n")


def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description='Predict NBA player season points prop bet',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/models/predict_prop.py --player "LeBron James" --season 2018 --line 27.5
  python src/models/predict_prop.py --player "LeBron James" --season 2018 --line 27.5 --odds -110
        """
    )
    
    parser.add_argument(
        '--player',
        type=str,
        required=True,
        help='Player name (e.g., "LeBron James")'
    )
    
    parser.add_argument(
        '--season',
        type=int,
        required=True,
        help='Season year (e.g., 2018 for 2018-19 season)'
    )
    
    parser.add_argument(
        '--line',
        type=float,
        required=True,
        help='Betting line (e.g., 27.5)'
    )
    
    parser.add_argument(
        '--odds',
        type=int,
        default=-110,
        help='American odds (default: -110)'
    )
    
    # Accept --stat for backward compatibility but ignore it (we only predict points)
    parser.add_argument(
        '--stat',
        type=str,
        default='POINTS',
        help='Stat to predict (default: POINTS, currently only points is supported)'
    )
    
    args = parser.parse_args()
    
    # Warn if stat is not POINTS (for now we only support points)
    if args.stat.upper() != 'POINTS':
        print(f"Warning: Currently only POINTS prediction is supported. Ignoring --stat {args.stat}")
    
    try:
        predict_prop(
            player_name=args.player,
            season=args.season,
            line=args.line,
            odds=args.odds
        )
    except Exception as e:
        print(f"\nError: {e}\n")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
