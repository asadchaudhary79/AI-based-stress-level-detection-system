"""
FastAPI Backend for Stress Level Detection System

This module provides REST API endpoints for stress level prediction.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from typing import List, Optional
import pandas as pd
import numpy as np
import joblib
import os
import sys
import logging
import yaml
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.preprocessing import normalize_features
from src.features import engineer_features
from sklearn.preprocessing import StandardScaler

# Set up logging
log_level = os.getenv('LOG_LEVEL', 'INFO')
logging.basicConfig(level=getattr(logging, log_level))
logger = logging.getLogger(__name__)

# Load configuration
try:
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
except:
    config = {}

# Get API settings from environment variables or config
api_title = os.getenv('API_TITLE', config.get('api', {}).get('title', 'Stress Level Detection API'))
api_version = os.getenv('API_VERSION', config.get('api', {}).get('version', '1.0.0'))

# Initialize FastAPI app
app = FastAPI(
    title=api_title,
    version=api_version,
    description="API for predicting stress levels from physiological data"
)

# Get CORS origins from environment
cors_origins = os.getenv('CORS_ORIGINS', '*').split(',') if os.getenv('CORS_ORIGINS') != '*' else ["*"]

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model and scaler
model = None
scaler = None
feature_selector = None


# Pydantic models for request validation
class PhysiologicalData(BaseModel):
    """Single physiological data point."""
    heart_rate: float = Field(..., ge=40, le=200, description="Heart rate in BPM")
    hrv: float = Field(..., ge=5, le=100, description="Heart rate variability")
    gsr: float = Field(..., ge=0.5, le=15, description="Galvanic skin response")
    temperature: float = Field(..., ge=35.0, le=40.0, description="Body temperature in Celsius")
    
    @validator('*')
    def validate_not_nan(cls, v):
        """Ensure no NaN values."""
        if pd.isna(v):
            raise ValueError('Value cannot be NaN')
        return v


class BatchPhysiologicalData(BaseModel):
    """Batch of physiological data points."""
    data: List[PhysiologicalData]


class PredictionResponse(BaseModel):
    """Response model for single prediction."""
    stress_level: int = Field(..., description="Predicted stress level: 0=Low, 1=Medium, 2=High")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    probabilities: dict = Field(..., description="Probability for each stress level")
    message: str = Field(..., description="Human-readable stress level description")


class BatchPredictionResponse(BaseModel):
    """Response model for batch predictions."""
    predictions: List[PredictionResponse]
    total_samples: int


def load_model_and_scaler():
    """Load the trained model and scaler."""
    global model, scaler, feature_selector
    
    model_path = os.getenv('MODEL_PATH', config.get('model', {}).get('save_path', 'models/stress_model.pkl'))
    scaler_path = os.getenv('SCALER_PATH', config.get('model', {}).get('scaler_path', 'models/scaler.pkl'))
    selector_path = os.getenv('FEATURE_SELECTOR_PATH', config.get('model', {}).get('feature_selector_path', 'models/feature_selector.pkl'))
    
    try:
        if os.path.exists(model_path):
            model = joblib.load(model_path)
            logger.info(f"Model loaded from {model_path}")
        else:
            logger.warning(f"Model file not found at {model_path}")
        
        if os.path.exists(scaler_path):
            scaler = joblib.load(scaler_path)
            logger.info(f"Scaler loaded from {scaler_path}")
        else:
            logger.warning(f"Scaler file not found at {scaler_path}. Will create new one.")
            scaler = StandardScaler()
        
        if os.path.exists(selector_path):
            feature_selector = joblib.load(selector_path)
            logger.info(f"Feature selector loaded from {selector_path}")
        else:
            feature_selector = None
            logger.warning(f"Feature selector not found. Will use all features.")
    
    except Exception as e:
        logger.error(f"Error loading model/scaler: {str(e)}")
        raise


@app.on_event("startup")
async def startup_event():
    """Load model and scaler on startup."""
    load_model_and_scaler()


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Stress Level Detection API",
        "version": api_version,
        "environment": os.getenv('ENVIRONMENT', 'development'),
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "batch_predict": "/batch-predict",
            "docs": "/docs"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    model_status = "loaded" if model is not None else "not loaded"
    scaler_status = "loaded" if scaler is not None else "not loaded"
    
    return {
        "status": "healthy" if model is not None else "degraded",
        "model": model_status,
        "scaler": scaler_status
    }


def prepare_features(data: PhysiologicalData) -> pd.DataFrame:
    """
    Prepare features from input data.
    
    Parameters:
    -----------
    data : PhysiologicalData
        Input physiological data
    
    Returns:
    --------
    pd.DataFrame
        Prepared features DataFrame
    """
    # Create DataFrame with base features
    base_feature_cols = ['heart_rate', 'hrv', 'gsr', 'temperature']
    df = pd.DataFrame([{
        'heart_rate': data.heart_rate,
        'hrv': data.hrv,
        'gsr': data.gsr,
        'temperature': data.temperature,
        'stress_level': 0  # Dummy value, will be ignored
    }])
    
    # Normalize base features first (matching training pipeline)
    if scaler is not None:
        df[base_feature_cols] = scaler.transform(df[base_feature_cols])
    
    # Engineer features (after normalization, matching training pipeline)
    df = engineer_features(df)
    
    # Get feature columns (excluding stress_level)
    feature_cols = [col for col in df.columns if col != 'stress_level']
    
    # Apply feature selector if available
    if feature_selector is not None:
        try:
            df = df[feature_selector]
            feature_cols = [col for col in df.columns if col != 'stress_level']
        except:
            pass  # Use all features if selector fails
    
    return df[feature_cols]


def get_stress_message(stress_level: int) -> str:
    """Get human-readable stress level message."""
    messages = {
        0: "Low stress - You're in a relaxed state",
        1: "Medium stress - Moderate stress detected",
        2: "High stress - Elevated stress levels detected"
    }
    return messages.get(stress_level, "Unknown stress level")


@app.post("/predict", response_model=PredictionResponse)
async def predict_stress(data: PhysiologicalData):
    """
    Predict stress level from single physiological data point.
    
    Parameters:
    -----------
    data : PhysiologicalData
        Physiological data (heart_rate, hrv, gsr, temperature)
    
    Returns:
    --------
    PredictionResponse
        Predicted stress level with confidence and probabilities
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please train the model first.")
    
    try:
        # Prepare features
        features = prepare_features(data)
        
        # Make prediction
        prediction = model.predict(features)[0]
        
        # Get probabilities
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(features)[0]
            prob_dict = {
                'low': float(probabilities[0]),
                'medium': float(probabilities[1]) if len(probabilities) > 1 else 0.0,
                'high': float(probabilities[2]) if len(probabilities) > 2 else 0.0
            }
            confidence = float(max(probabilities))
        else:
            prob_dict = {'low': 0.0, 'medium': 0.0, 'high': 0.0}
            prob_dict[['low', 'medium', 'high'][prediction]] = 1.0
            confidence = 1.0
        
        return PredictionResponse(
            stress_level=int(prediction),
            confidence=confidence,
            probabilities=prob_dict,
            message=get_stress_message(int(prediction))
        )
    
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/batch-predict", response_model=BatchPredictionResponse)
async def batch_predict_stress(batch_data: BatchPhysiologicalData):
    """
    Predict stress levels for multiple physiological data points.
    
    Parameters:
    -----------
    batch_data : BatchPhysiologicalData
        List of physiological data points
    
    Returns:
    --------
    BatchPredictionResponse
        List of predictions with stress levels and confidence scores
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please train the model first.")
    
    try:
        predictions = []
        
        for data_point in batch_data.data:
            # Prepare features
            features = prepare_features(data_point)
            
            # Make prediction
            prediction = model.predict(features)[0]
            
            # Get probabilities
            if hasattr(model, 'predict_proba'):
                probabilities = model.predict_proba(features)[0]
                prob_dict = {
                    'low': float(probabilities[0]),
                    'medium': float(probabilities[1]) if len(probabilities) > 1 else 0.0,
                    'high': float(probabilities[2]) if len(probabilities) > 2 else 0.0
                }
                confidence = float(max(probabilities))
            else:
                prob_dict = {'low': 0.0, 'medium': 0.0, 'high': 0.0}
                prob_dict[['low', 'medium', 'high'][prediction]] = 1.0
                confidence = 1.0
            
            predictions.append(PredictionResponse(
                stress_level=int(prediction),
                confidence=confidence,
                probabilities=prob_dict,
                message=get_stress_message(int(prediction))
            ))
        
        return BatchPredictionResponse(
            predictions=predictions,
            total_samples=len(predictions)
        )
    
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    
    host = os.getenv('API_HOST', config.get('api', {}).get('host', '0.0.0.0'))
    port = int(os.getenv('API_PORT', config.get('api', {}).get('port', 8000)))
    reload = os.getenv('API_RELOAD', 'true').lower() == 'true'
    
    uvicorn.run(app, host=host, port=port, reload=reload)

