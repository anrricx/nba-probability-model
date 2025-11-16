# NBA Prop Prediction System

A machine learning-based NBA player prop bet prediction system. Predicts player season averages (points, rebounds, assists) and provides betting analysis including edge, win probability, expected value (EV), and Kelly fraction.

## Features

- **Machine Learning Predictions**: Predicts player season averages using trained models
- **Betting Analysis**: Calculates edge, win probability, expected value (EV), and Kelly fraction
- **CLI Interface**: Simple command-line tool for predictions
- **Offline Processing**: Works entirely with local CSV data - no APIs required

## Project Structure

```
.
├── src/
│   ├── data_prep.py      # Data preparation script
│   ├── train_model.py    # Model training script
│   └── models/
│       ├── predict_prop.py      # CLI prediction script
│       └── predict_prop_api.py  # API wrapper (optional, for future use)
├── data/                  # Data files
│   ├── raw/              # Raw CSV data
│   └── processed/        # Processed training data
└── models/               # Trained model files
```

## Prerequisites

- Python 3.8+ with pip
- Trained model files in `models/` directory (run training scripts first)

## Setup Instructions

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Data

```bash
python src/data_prep.py
```

This will:
- Load and clean the raw CSV data
- Handle missing values
- Encode categorical variables
- Split data into train/test sets
- Save processed data to `data/processed/`

### 3. Train Model

```bash
python src/train_model.py
```

This will:
- Train LinearRegression, RandomForest, and XGBoost models
- Evaluate all models on the test set
- Select the best model based on RMSE
- Save the best model to `models/best_points_model.pkl`

## Usage

### Make Predictions

Use the CLI tool to make predictions:

```bash
python src/models/predict_prop.py --player "LeBron James" --season 2021 --line 25.5 --odds -110
```

**Arguments:**
- `--player`: Player name (e.g., "LeBron James")
- `--season`: Season year (e.g., 2021 for 2021-22 season)
- `--line`: Betting line (e.g., 25.5)
- `--odds`: American odds (optional, default: -110)
- `--stat`: Stat to predict (optional, default: POINTS - currently only points is supported)

**Output Example:**
```
============================================================
NBA SEASON POINTS PROP PREDICTION
============================================================
Loading model...
  Model loaded with 491 features
Loading training data...
  Loaded 12846 records

Searching for LeBron James (2021)...
Found: LeBron James (2021)
Preparing feature vector...

------------------------------------------------------------
PLAYER: LeBron James (2021)
LINE: 25.5
MODEL PREDICTION: 27.3
EDGE: +1.8 (leans over)
WIN PROBABILITY: 63.5%
EXPECTED VALUE: +6.1%
KELLY STAKE: 0.084 (fraction of bankroll)
RECOMMENDATION: BET OVER
------------------------------------------------------------

Actual Season Average: 27.1
============================================================
```

## Prediction Metrics Explained

- **Model Prediction**: The ML model's predicted season average for the player
- **Edge**: Difference between prediction and betting line (positive = leans over, negative = leans under)
- **Win Probability**: Probability of hitting over/under based on normal distribution
- **Expected Value (EV)**: Expected return percentage on the bet
- **Kelly Stake**: Optimal bet sizing as fraction of bankroll (capped at 25%)

## Recommendations

- **BET OVER**: Model prediction is above the line with positive EV
- **BET UNDER**: Model prediction is below the line with positive EV
- **PASS**: Edge is too small or EV is negative

## Troubleshooting

### Model not found error
- Run `python src/data_prep.py` to prepare data
- Run `python src/train_model.py` to train models
- Ensure `models/best_points_model.pkl` exists

### Player not found
- Check the player name spelling
- The script will suggest similar player names if available
- Check available seasons for the player

### Import errors
- Make sure you're running from the project root
- Check that all dependencies are installed: `pip install -r requirements.txt`

## License

This project is for educational purposes only. Sports betting involves risk, and this tool does not guarantee profits.

## Disclaimer

This prediction system is for educational and learning purposes only. Past performance does not guarantee future results. Sports betting involves risk, and this tool does not provide financial advice.
