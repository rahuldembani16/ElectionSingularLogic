"""
FastAPI Backend for Real-Time Election Prediction
Provides endpoints for predictions and WebSocket updates
"""

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List, Optional, Any
import asyncio
import json
import logging
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from data_loader import ElectionDataLoader, load_election_data
from feature_engineering import FeatureEngineer
from models.baseline import BaselinePredictor, WeightedAveragePredictor

logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Election Prediction API",
    description="Real-time election result prediction using ML models",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
DATA_PATH = Path(__file__).parent.parent / 'dataset' / 'election_dataset_2024.xlsx'
_loader = None
_dataset = None
_feature_engineer = None
_predictor = None


# ========== Pydantic Models ==========

class PredictionRequest(BaseModel):
    """Request model for predictions"""
    reporting_percentage: Optional[float] = None
    minutes_after_close: Optional[int] = None


class PartyPrediction(BaseModel):
    """Prediction for a single party"""
    party_id: int
    party_name: str
    predicted_percentage: float
    predicted_votes: int
    confidence_low: Optional[float] = None
    confidence_high: Optional[float] = None


class PredictionResponse(BaseModel):
    """Full prediction response"""
    predictions: List[PartyPrediction]
    reporting_percentage: float
    venues_reported: int
    total_venues: int
    model_used: str
    timestamp: str


class DatasetInfo(BaseModel):
    """Dataset information"""
    num_venues: int
    num_parties: int
    total_registered_voters: int
    total_votes_cast: int
    voter_turnout: float
    parties: List[Dict[str, Any]]


# ========== Startup/Shutdown ==========

@app.on_event("startup")
async def startup():
    """Load data and initialize models on startup"""
    global _loader, _dataset, _feature_engineer, _predictor
    
    logger.info("Loading election data...")
    _loader = ElectionDataLoader(str(DATA_PATH))
    _dataset = _loader.load()
    _feature_engineer = FeatureEngineer(_dataset)
    
    # Initialize baseline predictor
    _predictor = WeightedAveragePredictor(
        party_ids=list(_dataset.party_names.keys()),
        party_names=_dataset.party_names
    )
    
    logger.info("API ready")


# ========== Endpoints ==========

@app.get("/")
async def root():
    """Health check endpoint"""
    return {"status": "healthy", "service": "Election Prediction API"}


@app.get("/dataset", response_model=DatasetInfo)
async def get_dataset_info():
    """Get information about the loaded dataset"""
    if _dataset is None:
        raise HTTPException(status_code=503, detail="Dataset not loaded")
    
    parties = [
        {
            "id": int(row['GroupId']),
            "name": row['GroupName'],
            "final_votes": int(row['Votes']),
            "final_percentage": float(row['VotePercentage'])
        }
        for _, row in _dataset.final_results.iterrows()
    ]
    
    return DatasetInfo(
        num_venues=_dataset.num_venues,
        num_parties=_dataset.num_parties,
        total_registered_voters=int(_dataset.total_registered),
        total_votes_cast=int(_dataset.results['Synolo'].sum()),
        voter_turnout=round(_dataset.results['Synolo'].sum() / _dataset.total_registered * 100, 2),
        parties=sorted(parties, key=lambda x: -x['final_votes'])
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Make a prediction based on partial reporting"""
    if _loader is None or _dataset is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    
    # Determine which snapshot to use
    if request.minutes_after_close is not None:
        minutes = request.minutes_after_close
    elif request.reporting_percentage is not None:
        # Map percentage to approximate minutes
        pct = request.reporting_percentage
        if pct < 20:
            minutes = 30
        elif pct < 40:
            minutes = 60
        elif pct < 60:
            minutes = 90
        elif pct < 80:
            minutes = 120
        else:
            minutes = 180
    else:
        minutes = 60  # Default to 1 hour
    
    # Get snapshot
    snapshots = _loader.get_temporal_snapshots([minutes])
    snapshot = snapshots[minutes]
    
    # Create features
    features = _feature_engineer.create_realtime_features(
        snapshot['results'],
        snapshot['vote_details'],
        snapshot['reporting_percentage']
    )
    
    # Make prediction
    result = _predictor.predict(features.features)
    
    # Format response
    predictions = [
        PartyPrediction(
            party_id=party_id,
            party_name=_dataset.party_names.get(party_id, f"Party {party_id}"),
            predicted_percentage=round(pct, 2),
            predicted_votes=result.predicted_votes.get(party_id, 0),
            confidence_low=result.confidence_intervals.get(party_id, (0, 0))[0] if result.confidence_intervals else None,
            confidence_high=result.confidence_intervals.get(party_id, (0, 0))[1] if result.confidence_intervals else None
        )
        for party_id, pct in result.predicted_percentages.items()
    ]
    
    # Sort by predicted percentage
    predictions.sort(key=lambda x: -x.predicted_percentage)
    
    import datetime
    return PredictionResponse(
        predictions=predictions,
        reporting_percentage=round(snapshot['reporting_percentage'], 2),
        venues_reported=snapshot['venues_reported'],
        total_venues=_dataset.num_venues,
        model_used=result.metadata.get('model', 'unknown'),
        timestamp=datetime.datetime.now().isoformat()
    )


@app.get("/predict/at/{minutes}")
async def predict_at_time(minutes: int):
    """Get prediction at specific minutes after polls close"""
    request = PredictionRequest(minutes_after_close=minutes)
    return await predict(request)


@app.get("/simulation/timeline")
async def get_simulation_timeline():
    """Get prediction timeline for simulation"""
    intervals = [15, 30, 45, 60, 90, 120, 150, 180, 240, 300]
    
    timeline = []
    for minutes in intervals:
        try:
            request = PredictionRequest(minutes_after_close=minutes)
            result = await predict(request)
            timeline.append({
                "minutes": minutes,
                "reporting_percentage": result.reporting_percentage,
                "top_5_predictions": [
                    {
                        "party": p.party_name,
                        "percentage": p.predicted_percentage
                    }
                    for p in result.predictions[:5]
                ]
            })
        except Exception as e:
            logger.error(f"Error at {minutes}min: {e}")
    
    return {"timeline": timeline}


# ========== WebSocket for Real-Time Updates ==========

class ConnectionManager:
    """Manage WebSocket connections"""
    
    def __init__(self):
        self.active_connections: List[WebSocket] = []
    
    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
    
    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)
    
    async def broadcast(self, data: dict):
        for connection in self.active_connections:
            try:
                await connection.send_json(data)
            except Exception:
                pass


manager = ConnectionManager()


@app.websocket("/ws/predictions")
async def websocket_predictions(websocket: WebSocket):
    """WebSocket for real-time prediction updates"""
    await manager.connect(websocket)
    
    try:
        # Simulate real-time updates
        intervals = [30, 45, 60, 75, 90, 105, 120, 150, 180]
        
        for minutes in intervals:
            request = PredictionRequest(minutes_after_close=minutes)
            result = await predict(request)
            
            await websocket.send_json({
                "type": "prediction_update",
                "data": result.dict()
            })
            
            await asyncio.sleep(2)  # 2 second intervals for demo
        
        await websocket.send_json({"type": "simulation_complete"})
        
    except WebSocketDisconnect:
        manager.disconnect(websocket)


# ========== Main ==========

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
