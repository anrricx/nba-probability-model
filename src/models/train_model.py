"""
Train XGBoost/LightGBM regression model for NBA prop predictions.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import pickle
import logging
from sklearn.model_selection import train_test_split, cross_val_score, KFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def get_feature_columns(df: pd.DataFrame, target: str = "points") -> list:
    """Get list of feature columns for training (exclude non-feature columns)."""
    exclude_cols = [
        "player_id", "player_name", "date", "season", "game_id",
        "team", "opponent", "opponent_id",
        target,  # Exclude target variable
        "rolling_avg_5", "rolling_avg_10", "rolling_avg_20",  # Exclude to avoid leakage
        "rolling_std_5", "rolling_std_10", "rolling_std_20",  # Keep these as they're useful
    ]
    
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    # Remove any columns with too many missing values
    missing_pct = df[feature_cols].isnull().sum() / len(df)
    feature_cols = [col for col in feature_cols if missing_pct[col] < 0.5]
    
    # Ensure we have numeric columns only
    feature_cols = [col for col in feature_cols if df[col].dtype in ['int64', 'float64']]
    
    return feature_cols


def prepare_features(df: pd.DataFrame, feature_cols: list, target: str = "points") -> tuple:
    """Prepare features and target for training."""
    # Fill missing values
    df = df.copy()
    df[feature_cols] = df[feature_cols].fillna(df[feature_cols].median())
    
    # Replace inf with nan and fill
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    df[feature_cols] = df[feature_cols].fillna(df[feature_cols].median())
    
    X = df[feature_cols].values
    y = df[target].values
    
    return X, y, feature_cols


def train_xgboost(X_train: np.ndarray, y_train: np.ndarray, 
                  X_val: np.ndarray, y_val: np.ndarray,
                  feature_names: list) -> tuple:
    """Train XGBoost model with hyperparameter tuning."""
    logger.info("Training XGBoost model...")
    
    # Base parameters
    base_params = {
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse',
        'random_state': 42,
        'n_jobs': -1,
    }
    
    # Hyperparameter grid for tuning
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1, 0.2],
        'subsample': [0.8, 0.9, 1.0],
        'colsample_bytree': [0.8, 0.9, 1.0],
    }
    
    # Create base model
    base_model = xgb.XGBRegressor(**base_params)
    
    # Grid search with 3-fold CV (faster)
    logger.info("Performing hyperparameter tuning...")
    grid_search = GridSearchCV(
        base_model,
        param_grid,
        cv=3,
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    best_params = grid_search.best_params_
    logger.info(f"Best parameters: {best_params}")
    
    # Train final model with best parameters
    model = xgb.XGBRegressor(**base_params, **best_params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    
    return model, best_params


def train_lightgbm(X_train: np.ndarray, y_train: np.ndarray,
                   X_val: np.ndarray, y_val: np.ndarray,
                   feature_names: list) -> tuple:
    """Train LightGBM model with hyperparameter tuning."""
    logger.info("Training LightGBM model...")
    
    # Base parameters
    base_params = {
        'objective': 'regression',
        'metric': 'rmse',
        'random_state': 42,
        'n_jobs': -1,
        'verbosity': -1,
    }
    
    # Hyperparameter grid
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1, 0.2],
        'subsample': [0.8, 0.9, 1.0],
        'colsample_bytree': [0.8, 0.9, 1.0],
    }
    
    # Create base model
    base_model = lgb.LGBMRegressor(**base_params)
    
    # Grid search
    logger.info("Performing hyperparameter tuning...")
    grid_search = GridSearchCV(
        base_model,
        param_grid,
        cv=3,
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    best_params = grid_search.best_params_
    logger.info(f"Best parameters: {best_params}")
    
    # Train final model
    model = lgb.LGBMRegressor(**base_params, **best_params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(0)]
    )
    
    return model, best_params


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Evaluate model performance."""
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    # Mean absolute percentage error
    mape = np.mean(np.abs((y_test - y_pred) / (y_test + 1e-8))) * 100
    
    return {
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'mape': mape
    }


def get_feature_importance(model, feature_names: list, top_n: int = 20) -> pd.DataFrame:
    """Get feature importance from model."""
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
    elif hasattr(model, 'get_booster'):
        importance = model.get_booster().get_score(importance_type='gain')
        # Convert to list if needed
        if isinstance(importance, dict):
            importance = [importance.get(f'f{i}', 0) for i in range(len(feature_names))]
    else:
        importance = [0] * len(feature_names)
    
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False)
    
    return feature_importance.head(top_n)


def main():
    """Main training function."""
    # Paths
    processed_dir = Path("data/processed")
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    
    # Load merged features
    logger.info("Loading merged features...")
    features_file = processed_dir / "merged_features.csv"
    if not features_file.exists():
        logger.error(f"Features file not found: {features_file}")
        logger.error("Please run merge_features.py first")
        return
    
    df = pd.read_csv(features_file)
    df["date"] = pd.to_datetime(df["date"])
    logger.info(f"Loaded {len(df)} records")
    
    # Sort by date to ensure proper train/test split
    df = df.sort_values("date").reset_index(drop=True)
    
    # Remove rows with missing target
    target = "points"
    df = df.dropna(subset=[target])
    logger.info(f"Records after removing missing target: {len(df)}")
    
    # Get feature columns
    feature_cols = get_feature_columns(df, target)
    logger.info(f"Using {len(feature_cols)} features")
    logger.info(f"Features: {', '.join(feature_cols[:20])}...")  # Show first 20
    
    # Prepare features
    X, y, feature_cols = prepare_features(df, feature_cols, target)
    logger.info(f"Feature matrix shape: {X.shape}")
    logger.info(f"Target statistics: mean={y.mean():.2f}, std={y.std():.2f}")
    
    # Train/test split (80/20) - use date-based split
    split_idx = int(len(df) * 0.8)
    train_indices = list(range(split_idx))
    test_indices = list(range(split_idx, len(df)))
    
    X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]
    
    # Further split training into train/val
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42
    )
    
    logger.info(f"Training set: {len(X_train)} samples")
    logger.info(f"Validation set: {len(X_val)} samples")
    logger.info(f"Test set: {len(X_test)} samples")
    
    # Try XGBoost first
    model = None
    model_name = None
    
    try:
        model, best_params = train_xgboost(X_train, y_train, X_val, y_val, feature_cols)
        model_name = "XGBoost"
        logger.info("XGBoost training completed successfully")
    except Exception as e:
        logger.warning(f"XGBoost training failed: {e}")
        logger.info("Falling back to LightGBM...")
        try:
            model, best_params = train_lightgbm(X_train, y_train, X_val, y_val, feature_cols)
            model_name = "LightGBM"
            logger.info("LightGBM training completed successfully")
        except Exception as e2:
            logger.error(f"Both models failed. XGBoost: {e}, LightGBM: {e2}")
            return
    
    if model is None:
        logger.error("Failed to train any model")
        return
    
    # Evaluate on validation set
    logger.info("\nValidation Set Evaluation:")
    val_metrics = evaluate_model(model, X_val, y_val)
    for metric, value in val_metrics.items():
        logger.info(f"  {metric.upper()}: {value:.4f}")
    
    # Evaluate on test set
    logger.info("\nTest Set Evaluation:")
    test_metrics = evaluate_model(model, X_test, y_test)
    for metric, value in test_metrics.items():
        logger.info(f"  {metric.upper()}: {value:.4f}")
    
    # 5-fold cross-validation
    logger.info("\nPerforming 5-fold cross-validation...")
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train, cv=kfold, scoring='neg_mean_squared_error')
    cv_rmse = np.sqrt(-cv_scores)
    logger.info(f"CV RMSE: {cv_rmse.mean():.4f} (+/- {cv_rmse.std() * 2:.4f})")
    
    # Feature importance
    logger.info("\nTop 20 Feature Importance:")
    feature_importance = get_feature_importance(model, feature_cols, top_n=20)
    for idx, row in feature_importance.iterrows():
        logger.info(f"  {row['feature']}: {row['importance']:.4f}")
    
    # Save model
    model_file = models_dir / "model.pkl"
    with open(model_file, 'wb') as f:
        pickle.dump(model, f)
    logger.info(f"\nSaved model to {model_file}")
    
    # Save feature names
    feature_names_file = models_dir / "feature_names.pkl"
    with open(feature_names_file, 'wb') as f:
        pickle.dump(feature_cols, f)
    logger.info(f"Saved feature names to {feature_names_file}")
    
    # Save model metadata
    metadata = {
        'model_name': model_name,
        'best_params': best_params,
        'train_size': len(X_train),
        'test_size': len(X_test),
        'validation_metrics': val_metrics,
        'test_metrics': test_metrics,
        'cv_rmse_mean': float(cv_rmse.mean()),
        'cv_rmse_std': float(cv_rmse.std()),
        'feature_count': len(feature_cols),
        'target': target,
    }
    
    metadata_file = models_dir / "model_metadata.pkl"
    with open(metadata_file, 'wb') as f:
        pickle.dump(metadata, f)
    logger.info(f"Saved model metadata to {metadata_file}")
    
    logger.info("\nTraining completed successfully!")


if __name__ == "__main__":
    main()

