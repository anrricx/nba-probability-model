"""
Predict prop bet for a single player and stat line.
"""
import pandas as pd
import numpy as np
import pickle
import argparse
import logging
from pathlib import Path
from scipy import stats
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_model_and_features():
    """Load trained model and feature names."""
    models_dir = Path("models")
    
    model_file = models_dir / "model.pkl"
    feature_names_file = models_dir / "feature_names.pkl"
    
    if not model_file.exists():
        raise FileNotFoundError(f"Model file not found: {model_file}. Please train the model first.")
    if not feature_names_file.exists():
        raise FileNotFoundError(f"Feature names file not found: {feature_names_file}. Please train the model first.")
    
    with open(model_file, 'rb') as f:
        model = pickle.load(f)
    
    with open(feature_names_file, 'rb') as f:
        feature_names = pickle.load(f)
    
    logger.info(f"Loaded model with {len(feature_names)} features")
    return model, feature_names


def load_player_data(player_name: str) -> pd.DataFrame:
    """Load player's recent game data."""
    processed_dir = Path("data/processed")
    features_file = processed_dir / "merged_features.csv"
    
    if not features_file.exists():
        raise FileNotFoundError(f"Features file not found: {features_file}. Please run the data pipeline first.")
    
    df = pd.read_csv(features_file)
    df["date"] = pd.to_datetime(df["date"])
    
    # Find player (case-insensitive)
    player_mask = df["player_name"].str.lower() == player_name.lower()
    player_data = df[player_mask].copy()
    
    if len(player_data) == 0:
        # Try fuzzy match on first/last name
        name_parts = player_name.lower().split()
        if len(name_parts) >= 2:
            first = name_parts[0]
            last = " ".join(name_parts[1:])
            player_mask = (
                df["player_name"].str.lower().str.contains(first, na=False) &
                df["player_name"].str.lower().str.contains(last, na=False)
            )
            player_data = df[player_mask].copy()
    
    if len(player_data) == 0:
        raise ValueError(f"Player '{player_name}' not found in dataset.")
    
    # Sort by date and get last 20 games
    player_data = player_data.sort_values("date").reset_index(drop=True)
    player_data = player_data.tail(20)
    
    logger.info(f"Found {len(player_data)} games for {player_data['player_name'].iloc[0]}")
    return player_data


def prepare_features_for_prediction(player_data: pd.DataFrame, feature_names: list) -> np.ndarray:
    """Prepare features for prediction (same as training)."""
    # Get the most recent game
    latest_game = player_data.iloc[-1].copy()
    
    # Create feature vector
    feature_vector = []
    for feature in feature_names:
        if feature in latest_game.index:
            value = latest_game[feature]
            # Handle NaN and inf
            if pd.isna(value) or np.isinf(value):
                # Use median of player's historical data if available
                if feature in player_data.columns:
                    value = player_data[feature].median()
                else:
                    value = 0.0
            feature_vector.append(float(value))
        else:
            # Feature missing, use 0 or median
            if feature in player_data.columns:
                value = player_data[feature].median()
            else:
                value = 0.0
            feature_vector.append(float(value))
    
    return np.array(feature_vector).reshape(1, -1)


def calculate_probabilities(prediction: float, rolling_std: float, line: float) -> dict:
    """Calculate over/under probabilities using normal distribution."""
    if rolling_std <= 0:
        rolling_std = prediction * 0.15  # Default to 15% of prediction if std is 0
    
    # Use normal distribution with predicted mean and rolling std
    mean = prediction
    std = rolling_std
    
    # Calculate probabilities
    prob_over = 1 - stats.norm.cdf(line, loc=mean, scale=std)
    prob_under = stats.norm.cdf(line, loc=mean, scale=std)
    
    return {
        'prob_over': prob_over,
        'prob_under': prob_under,
        'mean': mean,
        'std': std
    }


def calculate_expected_value(prob_over: float, prob_under: float, line: float, prediction: float) -> dict:
    """Calculate expected value for the bet."""
    # Assuming -110 odds (typical for prop bets)
    american_odds = -110
    decimal_odds = 100 / abs(american_odds) + 1
    
    # Calculate edge
    edge = prediction - line
    
    # Calculate EV
    # EV = (prob_win * decimal_odds - 1) * 100
    if edge > 0:  # Bet over
        ev_pct = (prob_over * decimal_odds - 1) * 100
        win_prob = prob_over
    else:  # Bet under
        ev_pct = (prob_under * decimal_odds - 1) * 100
        win_prob = prob_under
    
    return {
        'ev_pct': ev_pct,
        'edge': edge,
        'win_probability': win_prob * 100,
        'decimal_odds': decimal_odds
    }


def get_recommendation(edge: float, win_prob: float, ev_pct: float) -> tuple:
    """Get bet recommendation and confidence level."""
    # Determine recommendation
    if abs(edge) < 1.0 or win_prob < 0.52 or ev_pct < 2.0:
        recommendation = "PASS"
    elif edge > 0:
        recommendation = "OVER"
    else:
        recommendation = "UNDER"
    
    # Determine confidence
    abs_edge = abs(edge)
    abs_ev = abs(ev_pct)
    
    if abs_edge >= 3.0 and win_prob >= 0.60 and abs_ev >= 5.0:
        confidence = "Strong"
    elif abs_edge >= 1.5 and win_prob >= 0.55 and abs_ev >= 3.0:
        confidence = "Moderate"
    else:
        confidence = "Weak"
    
    # If passing, confidence doesn't matter
    if recommendation == "PASS":
        confidence = "N/A"
    
    return recommendation, confidence


def get_stat_column(stat: str) -> str:
    """Map stat name to DataFrame column."""
    stat_map = {
        'POINTS': 'points',
        'REBOUNDS': 'rebounds',
        'ASSISTS': 'assists',
    }
    return stat_map.get(stat.upper(), stat.lower())


def predict_prop(player_name: str, stat: str, line: float):
    """Main prediction function."""
    # Load model and features
    model, feature_names = load_model_and_features()
    
    # Load player data
    player_data = load_player_data(player_name)
    player_display_name = player_data['player_name'].iloc[-1]
    
    # Get stat column
    stat_col = get_stat_column(stat)
    if stat_col not in player_data.columns:
        raise ValueError(f"Stat '{stat}' not found. Available stats: points, rebounds, assists")
    
    # Prepare features
    X = prepare_features_for_prediction(player_data, feature_names)
    
    # Make prediction
    prediction = model.predict(X)[0]
    
    # Get rolling std for distribution
    latest_game = player_data.iloc[-1]
    rolling_std = latest_game.get('rolling_std_10', 0)
    if rolling_std <= 0:
        rolling_std = latest_game.get('rolling_std_5', 0)
    if rolling_std <= 0:
        rolling_std = latest_game.get('rolling_std_20', 0)
    
    # If still no std, use historical std of the player
    if rolling_std <= 0:
        rolling_std = player_data[stat_col].std()
    if rolling_std <= 0 or np.isnan(rolling_std):
        rolling_std = prediction * 0.15  # Default 15%
    
    # Calculate probabilities
    probs = calculate_probabilities(prediction, rolling_std, line)
    
    # Calculate expected value
    ev_data = calculate_expected_value(
        probs['prob_over'],
        probs['prob_under'],
        line,
        prediction
    )
    
    # Get recommendation
    recommendation, confidence = get_recommendation(
        ev_data['edge'],
        ev_data['win_probability'] / 100,
        ev_data['ev_pct']
    )
    
    # Format output
    print("\n" + "="*60)
    print("NBA PROP PREDICTION")
    print("="*60)
    print(f"PLAYER: {player_display_name}")
    print(f"STAT: {stat.upper()}")
    print(f"PREDICTED {stat.upper()}: {prediction:.1f}")
    print(f"LINE: {line:.1f}")
    print(f"EDGE: {ev_data['edge']:+.1f}")
    print(f"WIN PROBABILITY: {ev_data['win_probability']:.1f}%")
    print(f"EV: {ev_data['ev_pct']:+.1f}%")
    print(f"\nRECOMMENDATION: BET {recommendation} ({confidence})")
    print("="*60)
    
    # Additional stats
    print(f"\nRecent Average ({stat}): {player_data[stat_col].tail(10).mean():.1f}")
    print(f"Recent Std Dev: {player_data[stat_col].tail(10).std():.1f}")
    print(f"Games Analyzed: {len(player_data)}")
    
    return {
        'player': player_display_name,
        'stat': stat,
        'prediction': prediction,
        'line': line,
        'edge': ev_data['edge'],
        'win_probability': ev_data['win_probability'],
        'ev_pct': ev_data['ev_pct'],
        'recommendation': recommendation,
        'confidence': confidence,
        'prob_over': probs['prob_over'] * 100,
        'prob_under': probs['prob_under'] * 100,
    }


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Predict NBA prop bet')
    parser.add_argument('--player', type=str, required=True, help='Player name (e.g., "LeBron James")')
    parser.add_argument('--stat', type=str, required=True, choices=['POINTS', 'REBOUNDS', 'ASSISTS'],
                        help='Stat to predict')
    parser.add_argument('--line', type=float, required=True, help='Betting line (e.g., 25.5)')
    
    args = parser.parse_args()
    
    try:
        predict_prop(args.player, args.stat, args.line)
    except Exception as e:
        logger.error(f"Error: {e}")
        raise


if __name__ == "__main__":
    main()

