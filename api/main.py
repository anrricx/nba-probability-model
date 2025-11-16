"""
FastAPI backend for NBA player prop prediction model.
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import sys
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add src/models to path to import predict_prop_api
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src" / "models"))

from predict_prop_api import predict_prop_api

app = FastAPI(title="NBA Prop Prediction API", version="1.0.0")

# Configure CORS to allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "http://127.0.0.1:5173", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    player: str
    stat: str = "POINTS"
    line: float
    season: int
    odds: Optional[int] = -110


class PredictionResponse(BaseModel):
    success: bool
    player_name: Optional[str] = None
    season: Optional[int] = None
    stat: Optional[str] = None
    line: Optional[float] = None
    prediction: Optional[float] = None
    edge: Optional[float] = None
    direction: Optional[str] = None
    win_probability: Optional[float] = None
    expected_value: Optional[float] = None
    kelly_stake: Optional[float] = None
    recommendation: Optional[str] = None
    actual_season_average: Optional[float] = None
    error: Optional[str] = None


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "NBA Prop Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "POST /predict": "Make a prediction",
            "GET /health": "Health check"
        }
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Predict NBA player prop bet.
    
    Args:
        request: PredictionRequest with player, stat, line, season, and optional odds
        
    Returns:
        PredictionResponse with prediction results (always valid JSON, never 500 error)
    """
    # Always return valid JSON, even on errors
    default_response = PredictionResponse(
        success=False,
        player_name=request.player if request.player else "Unknown",
        season=request.season if request.season else 0,
        stat=request.stat if request.stat else "POINTS",
        line=float(request.line) if request.line is not None else 0.0,
        prediction=0.0,
        edge=0.0,
        direction="over",
        win_probability=50.0,
        expected_value=0.0,
        kelly_stake=0.0,
        recommendation="PASS",
        actual_season_average=None,
        error=None
    )
    
    try:
        logger.info(f"Prediction request received: player={request.player}, season={request.season}, line={request.line}, stat={request.stat}, odds={request.odds}")
        
        result = predict_prop_api(
            player_name=request.player,
            season=request.season,
            line=request.line,
            stat=request.stat,
            odds=request.odds
        )
        
        # Ensure result has all required fields with safe defaults
        if not isinstance(result, dict):
            logger.error(f"Invalid result type: {type(result)}")
            default_response.error = "Invalid response from prediction function"
            return default_response
        
        # Validate and set all fields with defensive defaults
        response = PredictionResponse(
            success=result.get("success", False),
            player_name=result.get("player_name") or request.player or "Unknown",
            season=result.get("season") or request.season or 0,
            stat=result.get("stat") or request.stat or "POINTS",
            line=float(result.get("line", request.line)) if result.get("line") is not None else float(request.line) if request.line is not None else 0.0,
            prediction=float(result.get("prediction", 0.0)) if result.get("prediction") is not None else 0.0,
            edge=float(result.get("edge", 0.0)) if result.get("edge") is not None else 0.0,
            direction=result.get("direction") or "over",
            win_probability=float(result.get("win_probability", 50.0)) if result.get("win_probability") is not None else 50.0,
            expected_value=float(result.get("expected_value", 0.0)) if result.get("expected_value") is not None else 0.0,
            kelly_stake=float(result.get("kelly_stake", 0.0)) if result.get("kelly_stake") is not None else 0.0,
            recommendation=result.get("recommendation") or "PASS",
            actual_season_average=float(result.get("actual_season_average")) if result.get("actual_season_average") is not None else None,
            error=result.get("error")
        )
        
        if not result.get("success", False):
            # If prediction failed, return error but still valid JSON
            logger.warning(f"Prediction failed: {result.get('error', 'Unknown error')}")
            response.success = False
            response.error = result.get("error", "Prediction failed")
            return response
        
        logger.info(f"Prediction successful: {response}")
        return response
        
    except HTTPException:
        # Re-raise HTTP exceptions (like validation errors)
        raise
    except Exception as e:
        # Log the error but return valid JSON instead of 500
        error_msg = f"Internal server error: {str(e)}"
        logger.error(error_msg, exc_info=True)
        default_response.success = False
        default_response.error = error_msg
        return default_response


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
