"""
Data preparation script for NBA player season prediction model.

This script loads the raw CSV data, cleans it, encodes categorical variables,
and splits it into train/test sets.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
import pickle

# Setup paths
RAW_DATA_PATH = Path("data/raw/all_seasons.csv")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def load_and_clean_data(file_path: Path) -> pd.DataFrame:
    """
    Load the raw CSV file and perform initial cleaning.
    
    Args:
        file_path: Path to the raw CSV file
        
    Returns:
        Cleaned DataFrame
    """
    print(f"Loading data from {file_path}...")
    
    if not file_path.exists():
        raise FileNotFoundError(
            f"Data file not found: {file_path}\n"
            f"Please ensure all_seasons.csv is in data/raw/ directory."
        )
    
    df = pd.read_csv(file_path)
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns")
    
    # Drop the index column if it exists (from CSV export)
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
    
    # Basic data info
    print(f"\nColumns: {', '.join(df.columns)}")
    print(f"\nData shape: {df.shape}")
    print(f"\nMissing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
    
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values in the dataset.
    
    Strategy:
    - Numeric columns: Fill with median
    - Categorical columns: Fill with 'Unknown'
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with missing values handled
    """
    print("\nHandling missing values...")
    df = df.copy()
    
    # Identify numeric and categorical columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    categorical_cols = df.select_dtypes(include=['object']).columns
    
    # Fill numeric columns with median
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            print(f"  Filled {col} missing values with median: {median_val:.2f}")
    
    # Fill categorical columns with 'Unknown'
    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna('Unknown', inplace=True)
            print(f"  Filled {col} missing values with 'Unknown'")
    
    return df


def convert_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert columns to appropriate data types.
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with converted types
    """
    print("\nConverting data types...")
    df = df.copy()
    
    # Convert draft_year to numeric (handle 'Undrafted' or similar)
    if 'draft_year' in df.columns:
        df['draft_year'] = pd.to_numeric(df['draft_year'], errors='coerce')
        df['draft_year'].fillna(0, inplace=True)  # 0 for undrafted
    
    # Ensure numeric columns are numeric
    numeric_cols = ['age', 'player_height', 'player_weight', 'draft_year', 
                   'draft_round', 'draft_number', 'gp', 'pts', 'reb', 'ast',
                   'net_rating', 'oreb_pct', 'dreb_pct', 'usg_pct', 'ts_pct', 'ast_pct']
    
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Extract numeric season (e.g., '2018-19' -> 2018)
    if 'season' in df.columns:
        def extract_season_year(season_str):
            if pd.isna(season_str):
                return None
            try:
                # Handle formats like '2018-19' or '2018'
                year_str = str(season_str).split('-')[0]
                return int(year_str)
            except:
                return None
        
        df['season_year'] = df['season'].apply(extract_season_year)
        df['season_year'].fillna(df['season_year'].median(), inplace=True)
    
    print("  Type conversion complete")
    return df


def encode_categorical_variables(df: pd.DataFrame) -> tuple:
    """
    Encode categorical variables using one-hot encoding.
    
    Args:
        df: Input DataFrame
        
    Returns:
        Tuple of (encoded DataFrame, encoder mappings)
    """
    print("\nEncoding categorical variables...")
    df = df.copy()
    
    categorical_cols = ['team_abbreviation', 'college', 'country']
    encoder_mappings = {}
    
    # One-hot encode categorical variables
    for col in categorical_cols:
        if col in df.columns:
            # Create dummy variables
            dummies = pd.get_dummies(df[col], prefix=col, drop_first=False)
            df = pd.concat([df, dummies], axis=1)
            
            # Store mapping for later use
            encoder_mappings[col] = {
                'columns': dummies.columns.tolist(),
                'values': df[col].unique().tolist()
            }
            
            # Drop original categorical column
            df = df.drop(columns=[col])
            print(f"  Encoded {col}: {len(dummies.columns)} dummy variables created")
    
    return df, encoder_mappings


def split_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42) -> tuple:
    """
    Split data into train and test sets.
    
    Args:
        df: Input DataFrame
        test_size: Proportion of data to use for testing
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    print(f"\nSplitting data (train: {1-test_size:.0%}, test: {test_size:.0%})...")
    
    # Remove target and identifier columns for features
    feature_cols = [col for col in df.columns 
                   if col not in ['pts', 'player_name', 'season']]
    target_col = 'pts'
    
    X = df[feature_cols]
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    print(f"  Training set: {len(X_train)} samples")
    print(f"  Test set: {len(X_test)} samples")
    print(f"  Features: {len(feature_cols)} columns")
    
    return X_train, X_test, y_train, y_test, feature_cols


def main():
    """Main data preparation pipeline."""
    print("="*60)
    print("NBA Player Season Data Preparation")
    print("="*60)
    
    try:
        # Load data
        df = load_and_clean_data(RAW_DATA_PATH)
        
        # Clean data
        df = handle_missing_values(df)
        df = convert_types(df)
        
        # Encode categoricals
        df_encoded, encoder_mappings = encode_categorical_variables(df)
        
        # Split data
        X_train, X_test, y_train, y_test, feature_cols = split_data(df_encoded)
        
        # Combine X and y for saving
        train_df = pd.concat([X_train, y_train], axis=1)
        test_df = pd.concat([X_test, y_test], axis=1)
        
        # Save processed data
        train_path = PROCESSED_DIR / "train.csv"
        test_path = PROCESSED_DIR / "test.csv"
        full_path = PROCESSED_DIR / "processed_data.csv"
        
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
        df_encoded.to_csv(full_path, index=False)
        
        print(f"\nSaved training data to {train_path}")
        print(f"Saved test data to {test_path}")
        print(f"Saved full processed data to {full_path}")
        
        # Save encoder mappings and feature names
        mappings_path = PROCESSED_DIR / "encoder_mappings.pkl"
        features_path = PROCESSED_DIR / "feature_names.pkl"
        
        with open(mappings_path, 'wb') as f:
            pickle.dump(encoder_mappings, f)
        print(f"Saved encoder mappings to {mappings_path}")
        
        with open(features_path, 'wb') as f:
            pickle.dump(feature_cols, f)
        print(f"Saved feature names to {features_path}")
        
        print("\n" + "="*60)
        print("Data preparation completed successfully!")
        print("="*60)
        
    except Exception as e:
        print(f"\nError during data preparation: {e}")
        raise


if __name__ == "__main__":
    main()

