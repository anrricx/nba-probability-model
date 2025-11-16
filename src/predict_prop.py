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

# Setup paths
MODELS_DIR = Path("models")
PROCESSED_DIR = Path("data/processed")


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
    # Use normal distribution with prediction as mean and residual std as scale
    prob_over = 1 - stats.norm.cdf(line, loc=prediction, scale=residual_std)
    prob_under = stats.norm.cdf(line, loc=prediction, scale=residual_std)
    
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
    # EV = (win_prob * decimal_odds - 1) * 100
    ev = (win_prob * decimal_odds - 1) * 100
    return ev


def calculate_kelly_fraction(win_prob: float, decimal_odds: float) -> float:
    """
    Calculate Kelly fraction (optimal bet sizing).
    
    Args:
        win_prob: Probability of winning
        decimal_odds: Decimal odds
        
    Returns:
        Kelly fraction (fraction of bankroll to bet)
    """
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
    return min(kelly, 0.25)


def get_recommendation(edge: float, ev: float) -> str:
    """
    Get betting recommendation based on edge and EV.
    
    Args:
        edge: Difference between prediction and line
        ev: Expected value percentage
        
    Returns:
        Recommendation string
    """
    if abs(edge) < 0.5 or ev < 1.0:
        return "PASS"
    elif edge > 0:
        return "BET OVER"
    else:
        return "BET UNDER"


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
    
    # Make prediction
    prediction = model.predict(X)[0]
    
    # Calculate edge
    edge = prediction - line
    
    # Get residual std from metadata or calculate default
    if metadata and 'residual_std' in metadata:
        residual_std = metadata['residual_std']
    else:
        # Default estimate: 15% of prediction
        residual_std = prediction * 0.15
    
    # Calculate probabilities
    probs = calculate_probabilities(prediction, residual_std, line)
    
    # Determine win probability based on edge direction
    if edge > 0:
        win_prob = probs['prob_over']
        direction = "over"
    else:
        win_prob = probs['prob_under']
        direction = "under"
    
    # Calculate decimal odds
    decimal_odds = american_to_decimal(odds)
    
    # Calculate EV and Kelly
    ev = calculate_ev(win_prob, decimal_odds)
    kelly_fraction = calculate_kelly_fraction(win_prob, decimal_odds)
    
    # Get recommendation
    recommendation = get_recommendation(edge, ev)
    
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
  python src/predict_prop.py --player "LeBron James" --season 2018 --line 27.5
  python src/predict_prop.py --player "LeBron James" --season 2018 --line 27.5 --odds -110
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
    
    args = parser.parse_args()
    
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
