"""
API wrapper for predict_prop function.
Returns prediction results as a dictionary instead of printing.
"""
import sys
import logging
from pathlib import Path

# Add current directory to path to import predict_prop
script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir))

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import all necessary functions from predict_prop
try:
    from predict_prop import (
        load_model_and_features,
        load_training_data,
        find_player_season,
        prepare_features,
        american_to_decimal,
        calculate_probabilities,
        calculate_ev,
        calculate_kelly_fraction,
        get_recommendation
    )
except ImportError:
    # Fallback: import from parent directory
    sys.path.insert(0, str(script_dir.parent.parent))
    from predict_prop import (
        load_model_and_features,
        load_training_data,
        find_player_season,
        prepare_features,
        american_to_decimal,
        calculate_probabilities,
        calculate_ev,
        calculate_kelly_fraction,
        get_recommendation
    )

# Get the project root (script_dir already defined above)
project_root = script_dir.parent.parent
if not (project_root / "data").exists():
    project_root = script_dir.parent
if not (project_root / "data").exists():
    project_root = Path.cwd()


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


def predict_prop_api(player_name: str, season: int, line: float, stat: str = "POINTS", odds: int = -110):
    """
    API version of predict_prop that returns results as a dictionary.
    
    Args:
        player_name: Name of the player
        season: Season year
        line: Betting line
        stat: Stat to predict (POINTS, REBOUNDS, ASSISTS) - currently only POINTS supported
        odds: American odds (default -110)
        
    Returns:
        Dictionary with prediction results (always valid, never throws)
    """
    # Initialize all return values with safe defaults
    result = {
        "success": False,
        "player_name": str(player_name) if player_name else "Unknown",
        "season": int(season) if season is not None else 0,
        "stat": str(stat).upper() if stat else "POINTS",
        "line": 0.0,
        "prediction": 0.0,
        "edge": 0.0,
        "direction": "over",
        "win_probability": 50.0,
        "expected_value": 0.0,
        "kelly_stake": 0.0,
        "recommendation": "PASS",
        "actual_season_average": None,
        "error": None
    }
    
    try:
        # Validate and convert inputs
        logger.info(f"Prediction request: player={player_name}, season={season}, line={line}, stat={stat}, odds={odds}")
        
        # Safe conversion of inputs
        line = safe_float(line, default=0.0, name="line")
        odds = int(odds) if odds is not None else -110
        
        # Defensive guard: line cannot be None
        if line is None:
            line = 0.0
            logger.warning("Line was None, set to 0.0")
        
        # Load model and feature names
        model, feature_names, metadata = load_model_and_features()
        
        # Load training data
        df = load_training_data()
        
        # Find player-season
        row = find_player_season(df, player_name, season)
        
        player_display_name = str(row['player_name']) if 'player_name' in row.index else str(player_name)
        result["player_name"] = player_display_name
        
        # Prepare features using the same feature_names from training
        X = prepare_features(row, feature_names)
        
        # Make prediction with defensive guards
        try:
            prediction_raw = model.predict(X)[0]
            logger.info(f"Raw prediction value: {prediction_raw}, type: {type(prediction_raw)}")
            prediction = safe_float(prediction_raw, default=0.0, name="prediction")
            logger.info(f"Converted prediction: {prediction}, type: {type(prediction)}")
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            prediction = 0.0
        
        # Defensive guard: prediction cannot be None - ensure it's a valid float
        if prediction is None or not isinstance(prediction, (int, float)):
            prediction = 0.0
            logger.warning(f"Prediction was invalid, set to 0.0")
        
        # Force conversion to float
        try:
            prediction = float(prediction)
        except (ValueError, TypeError):
            prediction = 0.0
            logger.warning(f"Failed to convert prediction to float, set to 0.0")
        
        result["prediction"] = round(prediction, 2)
        
        # Calculate edge with defensive guards - MUST convert to float BEFORE any comparisons
        # Ensure both prediction and line are valid floats before subtraction
        prediction_float = float(prediction) if prediction is not None and isinstance(prediction, (int, float)) else 0.0
        line_float = float(line) if line is not None and isinstance(line, (int, float)) else 0.0
        edge_raw = prediction_float - line_float
        edge = safe_float(edge_raw, default=0.0, name="edge")
        logger.info(f"Edge calculation: prediction={prediction}, line={line}, edge_raw={edge_raw}, edge={edge}")
        
        # Defensive guard: edge cannot be None - ensure it's a valid float
        if edge is None or not isinstance(edge, (int, float)):
            edge = 0.0
            logger.warning(f"Edge was invalid ({edge_raw}), set to 0.0")
        
        # Ensure edge is a float (not int or None)
        edge = float(edge)
        
        result["edge"] = round(edge, 2)
        
        # Get residual std from metadata or calculate default with defensive guards
        residual_std = 1.0  # Default fallback
        # Ensure prediction is valid before using in calculation
        prediction_safe = safe_float(prediction, default=0.0, name="prediction_for_std")
        prediction_safe = float(prediction_safe) if prediction_safe is not None else 0.0
        
        if metadata and 'residual_std' in metadata:
            residual_std_raw = metadata['residual_std']
            # Safe comparison - ensure prediction_safe is valid float
            default_std = prediction_safe * 0.15 if prediction_safe > 0.0 else 1.0
            residual_std = safe_float(residual_std_raw, default=default_std, name="residual_std")
        else:
            # Default estimate: 15% of prediction, but at least 1.0
            calculated_std = safe_float(prediction_safe * 0.15, default=1.0, name="residual_std")
            calculated_std_float = float(calculated_std) if calculated_std is not None and isinstance(calculated_std, (int, float)) else 1.0
            residual_std = max(calculated_std_float, 1.0)
        
        # Defensive guard: std cannot be None or 0
        residual_std = safe_float(residual_std, default=1.0, name="residual_std_final")
        if residual_std is None or residual_std == 0 or not isinstance(residual_std, (int, float)):
            residual_std = 1.0
            logger.warning(f"Residual std was invalid, set to 1.0")
        
        residual_std = float(residual_std)
        
        logger.info(f"Residual std: {residual_std}")
        
        # Calculate probabilities with defensive guards
        try:
            probs = calculate_probabilities(prediction, residual_std, line)
            logger.info(f"Probabilities: {probs}")
        except Exception as e:
            logger.error(f"Probability calculation failed: {e}")
            probs = {'prob_over': 0.5, 'prob_under': 0.5}
        
        # Determine win probability based on edge direction with defensive guards
        # CRITICAL: edge must be a valid float before comparison
        try:
            edge_float = float(edge) if edge is not None and isinstance(edge, (int, float)) else 0.0
        except (ValueError, TypeError):
            edge_float = 0.0
            logger.warning(f"Failed to convert edge to float: {edge}")
        
        if edge_float > 0:
            win_prob_raw = probs.get('prob_over', 0.5)
            direction = "over"
        else:
            win_prob_raw = probs.get('prob_under', 0.5)
            direction = "under"
        
        win_prob = safe_float(win_prob_raw, default=0.5, name="win_probability")
        
        # Defensive guard: win_prob cannot be None
        if win_prob is None:
            win_prob = 0.5
            logger.warning("Win probability was None, set to 0.5")
        
        # Ensure win_prob is between 0 and 1 - safe conversion first
        win_prob_float = float(win_prob) if win_prob is not None and isinstance(win_prob, (int, float)) else 0.5
        win_prob = max(0.0, min(1.0, win_prob_float))
        
        result["direction"] = direction
        result["win_probability"] = round(win_prob * 100, 1)
        
        # Calculate decimal odds with defensive guards
        try:
            decimal_odds = american_to_decimal(odds)
            decimal_odds = safe_float(decimal_odds, default=1.909, name="decimal_odds")  # Default for -110
            logger.info(f"Decimal odds: {decimal_odds}")
        except Exception as e:
            logger.error(f"Decimal odds calculation failed: {e}")
            decimal_odds = 1.909  # Default for -110
        
        # Defensive guard: decimal_odds cannot be None - ensure it's a valid float
        decimal_odds = safe_float(decimal_odds, default=1.909, name="decimal_odds_final")
        
        # Check if None or invalid type first
        if decimal_odds is None or not isinstance(decimal_odds, (int, float)):
            decimal_odds = 1.909
            logger.warning(f"Decimal odds was None or invalid type, set to 1.909")
        else:
            # Now safe to convert and compare
            decimal_odds = float(decimal_odds)
            if decimal_odds <= 0:
                decimal_odds = 1.909
                logger.warning(f"Decimal odds was <= 0, set to 1.909")
        
        # Calculate EV with defensive guards
        try:
            ev_raw = calculate_ev(win_prob, decimal_odds)
            ev = safe_float(ev_raw, default=0.0, name="expected_value")
            logger.info(f"EV calculation: win_prob={win_prob}, decimal_odds={decimal_odds}, ev_raw={ev_raw}, ev={ev}")
        except Exception as e:
            logger.error(f"EV calculation failed: {e}")
            ev = 0.0
        
        # Defensive guard: ev cannot be None - ensure it's a valid float
        if ev is None or not isinstance(ev, (int, float)):
            ev = 0.0
            logger.warning(f"Expected value was invalid, set to 0.0")
        
        # Force conversion to float
        try:
            ev = float(ev)
        except (ValueError, TypeError):
            ev = 0.0
            logger.warning(f"Failed to convert EV to float, set to 0.0")
        
        result["expected_value"] = round(ev, 1)
        
        # Calculate Kelly with defensive guards
        try:
            kelly_raw = calculate_kelly_fraction(win_prob, decimal_odds)
            kelly_fraction = safe_float(kelly_raw, default=0.0, name="kelly_stake")
            logger.info(f"Kelly calculation: win_prob={win_prob}, decimal_odds={decimal_odds}, kelly_raw={kelly_raw}, kelly={kelly_fraction}")
        except Exception as e:
            logger.error(f"Kelly calculation failed: {e}")
            kelly_fraction = 0.0
        
        # Defensive guard: kelly_fraction cannot be None - ensure it's a valid float
        if kelly_fraction is None or not isinstance(kelly_fraction, (int, float)):
            kelly_fraction = 0.0
            logger.warning(f"Kelly stake was invalid, set to 0.0")
        
        # Force conversion to float
        try:
            kelly_fraction = float(kelly_fraction)
        except (ValueError, TypeError):
            kelly_fraction = 0.0
            logger.warning(f"Failed to convert Kelly to float, set to 0.0")
        
        # Ensure kelly_fraction is non-negative and capped - safe conversion first
        kelly_float = float(kelly_fraction) if kelly_fraction is not None and isinstance(kelly_fraction, (int, float)) else 0.0
        kelly_fraction = max(0.0, min(kelly_float, 0.25))
        
        result["kelly_stake"] = round(kelly_fraction, 3)
        
        # Get recommendation with defensive guards
        # CRITICAL: Ensure edge and ev are valid floats before passing to get_recommendation
        try:
            edge_for_rec = float(edge) if edge is not None and isinstance(edge, (int, float)) else 0.0
            ev_for_rec = float(ev) if ev is not None and isinstance(ev, (int, float)) else 0.0
            recommendation = get_recommendation(edge_for_rec, ev_for_rec)
            if not recommendation:
                recommendation = "PASS"
            logger.info(f"Recommendation: edge={edge_for_rec}, ev={ev_for_rec}, recommendation={recommendation}")
        except Exception as e:
            logger.error(f"Recommendation calculation failed: {e}")
            recommendation = "PASS"
        
        result["recommendation"] = recommendation
        
        # Get actual stats if available with defensive guards
        actual_pts = None
        if 'pts' in row.index and row['pts'] is not None:
            try:
                actual_pts_raw = row['pts']
                actual_pts = safe_float(actual_pts_raw, default=None, name="actual_season_average")
                if actual_pts is not None:
                    result["actual_season_average"] = round(actual_pts, 2)
            except Exception as e:
                logger.warning(f"Failed to get actual season average: {e}")
                actual_pts = None
        
        result["success"] = True
        result["line"] = line
        result["season"] = int(season) if season is not None else 0
        
        logger.info(f"Prediction successful: {result}")
        return result
        
    except Exception as e:
        error_msg = str(e)
        logger.error(f"Prediction error: {error_msg}", exc_info=True)
        result["success"] = False
        result["error"] = error_msg
        # Still return valid structure with defaults
        return result
