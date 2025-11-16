"""
Model training script for NBA player season points prediction.

This script trains multiple regression models (LinearRegression, RandomForest, XGBoost),
evaluates them, and saves the best performing model.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import pickle
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# Setup paths
PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def load_processed_data():
    """
    Load the processed training and test data.
    Handles NaN values by filling with 0 before returning data.
    
    Returns:
        Tuple of (X_train, X_test, y_train, y_test, feature_names)
    """
    print("Loading processed data...")
    
    train_path = PROCESSED_DIR / "train.csv"
    test_path = PROCESSED_DIR / "test.csv"
    features_path = PROCESSED_DIR / "feature_names.pkl"
    
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Processed data files not found. Please run data_prep.py first."
        )
    
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    # Load feature names
    with open(features_path, 'rb') as f:
        feature_names = pickle.load(f)
    
    # Split features and target
    X_train = train_df[feature_names].copy()
    y_train = train_df['pts'].copy()
    
    X_test = test_df[feature_names].copy()
    y_test = test_df['pts'].copy()
    
    # Handle NaN values before training
    print("\nHandling NaN values...")
    nans_train_before = X_train.isna().sum().sum()
    nans_test_before = X_test.isna().sum().sum()
    
    X_train = X_train.fillna(0)
    X_test = X_test.fillna(0)
    
    nans_train_after = X_train.isna().sum().sum()
    nans_test_after = X_test.isna().sum().sum()
    
    print(f"  Training set NaNs replaced: {nans_train_before}")
    print(f"  Test set NaNs replaced: {nans_test_before}")
    print(f"  Total NaNs replaced: {nans_train_before + nans_test_before}")
    
    # Verify no NaNs remain
    if nans_train_after > 0 or nans_test_after > 0:
        print(f"  Warning: {nans_train_after + nans_test_after} NaNs still present after filling!")
    
    print(f"\n  Training set: {len(X_train)} samples")
    print(f"  Test set: {len(X_test)} samples")
    print(f"  Features: {len(feature_names)} columns")
    
    return X_train, X_test, y_train, y_test, feature_names


def evaluate_model(model, X_test, y_test, model_name: str) -> dict:
    """
    Evaluate a model on the test set.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test target
        model_name: Name of the model
        
    Returns:
        Dictionary of evaluation metrics
    """
    y_pred = model.predict(X_test)
    
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    # Mean Absolute Percentage Error
    mape = np.mean(np.abs((y_test - y_pred) / (y_test + 1e-8))) * 100
    
    return {
        'model_name': model_name,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'mape': mape
    }


def train_linear_regression(X_train, y_train, X_test, y_test):
    """
    Train a Linear Regression model.
    
    Args:
        X_train: Training features
        y_train: Training target
        X_test: Test features
        y_test: Test target
        
    Returns:
        Tuple of (model, metrics)
    """
    print("\nTraining Linear Regression model...")
    
    # Verify no NaNs before training
    if X_train.isna().sum().sum() > 0 or X_test.isna().sum().sum() > 0:
        raise ValueError("NaN values detected in data. Cannot train LinearRegression.")
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    metrics = evaluate_model(model, X_test, y_test, "LinearRegression")
    
    print(f"  RMSE: {metrics['rmse']:.4f}")
    print(f"  MAE: {metrics['mae']:.4f}")
    print(f"  R²: {metrics['r2']:.4f}")
    print(f"  MAPE: {metrics['mape']:.2f}%")
    
    return model, metrics


def train_random_forest(X_train, y_train, X_test, y_test):
    """
    Train a Random Forest Regressor model.
    
    Args:
        X_train: Training features
        y_train: Training target
        X_test: Test features
        y_test: Test target
        
    Returns:
        Tuple of (model, metrics)
    """
    print("\nTraining Random Forest Regressor model...")
    
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    metrics = evaluate_model(model, X_test, y_test, "RandomForest")
    
    print(f"  RMSE: {metrics['rmse']:.4f}")
    print(f"  MAE: {metrics['mae']:.4f}")
    print(f"  R²: {metrics['r2']:.4f}")
    print(f"  MAPE: {metrics['mape']:.2f}%")
    
    return model, metrics


def train_xgboost(X_train, y_train, X_test, y_test):
    """
    Train an XGBoost Regressor model.
    XGBoost can handle NaN values natively, but we'll use clean data for consistency.
    
    Args:
        X_train: Training features
        y_train: Training target
        X_test: Test features
        y_test: Test target
        
    Returns:
        Tuple of (model, metrics)
    """
    print("\nTraining XGBoost Regressor model...")
    
    model = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    metrics = evaluate_model(model, X_test, y_test, "XGBoost")
    
    print(f"  RMSE: {metrics['rmse']:.4f}")
    print(f"  MAE: {metrics['mae']:.4f}")
    print(f"  R²: {metrics['r2']:.4f}")
    print(f"  MAPE: {metrics['mape']:.2f}%")
    
    return model, metrics


def select_best_model(results: list) -> tuple:
    """
    Select the best model based on RMSE (lower is better).
    
    Args:
        results: List of tuples (model, metrics)
        
    Returns:
        Tuple of (best_model, best_metrics, best_model_name)
    """
    print("\n" + "="*60)
    print("Model Comparison:")
    print("="*60)
    
    best_model = None
    best_metrics = None
    best_model_name = None
    best_rmse = float('inf')
    
    for model, metrics in results:
        model_name = metrics['model_name']
        rmse = metrics['rmse']
        
        print(f"\n{model_name}:")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  MAE: {metrics['mae']:.4f}")
        print(f"  R²: {metrics['r2']:.4f}")
        print(f"  MAPE: {metrics['mape']:.2f}%")
        
        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model
            best_metrics = metrics
            best_model_name = model_name
    
    print("\n" + "="*60)
    print(f"Best Model: {best_model_name} (RMSE: {best_rmse:.4f})")
    print("="*60)
    
    return best_model, best_metrics, best_model_name


def calculate_residual_std(model, X_train, y_train) -> float:
    """
    Calculate the standard deviation of residuals on training set.
    Used for probability calculations in predictions.
    
    Args:
        model: Trained model
        X_train: Training features
        y_train: Training target
        
    Returns:
        Standard deviation of residuals
    """
    y_pred_train = model.predict(X_train)
    residuals = y_train - y_pred_train
    return residuals.std()


def main():
    """Main training pipeline."""
    print("="*60)
    print("NBA Player Season Points Prediction - Model Training")
    print("="*60)
    
    try:
        # Load data (NaN handling happens inside load_processed_data)
        X_train, X_test, y_train, y_test, feature_names = load_processed_data()
        
        # Train all models
        results = []
        
        # Try Linear Regression first
        try:
            model_lr, metrics_lr = train_linear_regression(X_train, y_train, X_test, y_test)
            results.append((model_lr, metrics_lr))
        except Exception as e:
            print(f"\nWarning: Linear Regression failed: {e}")
            print("Continuing with other models...")
        
        # Try Random Forest
        try:
            model_rf, metrics_rf = train_random_forest(X_train, y_train, X_test, y_test)
            results.append((model_rf, metrics_rf))
        except Exception as e:
            print(f"\nWarning: Random Forest failed: {e}")
            print("Continuing with other models...")
        
        # Try XGBoost (handles NaNs better, so use as fallback)
        try:
            model_xgb, metrics_xgb = train_xgboost(X_train, y_train, X_test, y_test)
            results.append((model_xgb, metrics_xgb))
        except Exception as e:
            print(f"\nWarning: XGBoost failed: {e}")
        
        # Check if we have at least one successful model
        if len(results) == 0:
            raise RuntimeError("All models failed to train. Please check your data.")
        
        # Select best model
        best_model, best_metrics, best_model_name = select_best_model(results)
        
        # Calculate residual standard deviation for probability calculations
        residual_std = calculate_residual_std(best_model, X_train, y_train)
        print(f"\nResidual Standard Deviation: {residual_std:.4f}")
        
        # Save best model
        model_path = MODELS_DIR / "best_points_model.pkl"
        joblib.dump(best_model, model_path)
        print(f"\nSaved best model to {model_path}")
        
        # Save feature names
        features_path = MODELS_DIR / "features_points.pkl"
        with open(features_path, 'wb') as f:
            pickle.dump(feature_names, f)
        print(f"Saved feature names to {features_path}")
        
        # Save model metadata (including residual std)
        metadata = {
            'model_name': best_model_name,
            'metrics': best_metrics,
            'residual_std': residual_std,
            'n_features': len(feature_names),
            'train_size': len(X_train),
            'test_size': len(X_test)
        }
        
        metadata_path = MODELS_DIR / "model_metadata.pkl"
        with open(metadata_path, 'wb') as f:
            pickle.dump(metadata, f)
        print(f"Saved model metadata to {metadata_path}")
        
        print("\n" + "="*60)
        print("Model training completed successfully!")
        print("="*60)
        
    except Exception as e:
        print(f"\nError during model training: {e}")
        raise


if __name__ == "__main__":
    main()
