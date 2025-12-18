"""
Feature Engineering Module for Stress Level Detection System

This module calculates additional features from physiological data including
HRV metrics, rolling averages, trends, and composite stress indicators.
"""

import pandas as pd
import numpy as np
from typing import List, Tuple
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def calculate_hrv_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate Heart Rate Variability (HRV) metrics.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input DataFrame with 'hrv' column
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with additional HRV metrics
    """
    df_features = df.copy()
    
    # HRV standard deviation (variability measure)
    if 'hrv' in df_features.columns:
        df_features['hrv_std'] = df_features['hrv'].rolling(window=5, min_periods=1).std().fillna(0)
        
        # HRV coefficient of variation
        df_features['hrv_cv'] = (df_features['hrv_std'] / (df_features['hrv'] + 1e-6)).fillna(0)
        
        # HRV trend (difference from mean)
        hrv_mean = df_features['hrv'].mean()
        df_features['hrv_trend'] = df_features['hrv'] - hrv_mean
    
    logger.info("HRV metrics calculated")
    return df_features


def calculate_rolling_averages(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """
    Calculate rolling averages and trends for physiological features.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input DataFrame
    window : int
        Rolling window size (default: 5)
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with rolling average features
    """
    df_features = df.copy()
    feature_cols = ['heart_rate', 'hrv', 'gsr', 'temperature']
    
    for col in feature_cols:
        if col in df_features.columns:
            # Rolling mean
            df_features[f'{col}_rolling_mean'] = df_features[col].rolling(
                window=window, min_periods=1
            ).mean().fillna(df_features[col])
            
            # Rolling std
            df_features[f'{col}_rolling_std'] = df_features[col].rolling(
                window=window, min_periods=1
            ).std().fillna(0)
            
            # Rate of change
            df_features[f'{col}_roc'] = df_features[col].diff().fillna(0)
    
    logger.info(f"Rolling averages calculated with window={window}")
    return df_features


def create_composite_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create composite stress indicators from multiple physiological signals.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input DataFrame
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with composite indicators
    """
    df_features = df.copy()
    
    # Stress Index 1: Heart Rate / HRV ratio (higher = more stress)
    if 'heart_rate' in df_features.columns and 'hrv' in df_features.columns:
        df_features['stress_index_1'] = df_features['heart_rate'] / (df_features['hrv'] + 1e-6)
    
    # Stress Index 2: GSR * Heart Rate (combined arousal indicator)
    if 'gsr' in df_features.columns and 'heart_rate' in df_features.columns:
        df_features['stress_index_2'] = df_features['gsr'] * df_features['heart_rate']
    
    # Stress Index 3: Temperature deviation from normal (36.5°C)
    if 'temperature' in df_features.columns:
        normal_temp = 36.5
        df_features['temp_deviation'] = abs(df_features['temperature'] - normal_temp)
        df_features['stress_index_3'] = df_features['temp_deviation'] * df_features.get('gsr', 1)
    
    # Overall composite stress score (weighted combination)
    if all(col in df_features.columns for col in ['stress_index_1', 'stress_index_2', 'stress_index_3']):
        # Normalize each index to 0-1 range for combination
        for idx_col in ['stress_index_1', 'stress_index_2', 'stress_index_3']:
            col_min = df_features[idx_col].min()
            col_max = df_features[idx_col].max()
            if col_max > col_min:
                df_features[f'{idx_col}_norm'] = (
                    (df_features[idx_col] - col_min) / (col_max - col_min)
                )
            else:
                df_features[f'{idx_col}_norm'] = 0
        
        # Weighted combination
        df_features['composite_stress_score'] = (
            0.4 * df_features['stress_index_1_norm'] +
            0.35 * df_features['stress_index_2_norm'] +
            0.25 * df_features['stress_index_3_norm']
        )
    
    logger.info("Composite stress indicators created")
    return df_features


def feature_selection_correlation(df: pd.DataFrame, target_col: str = 'stress_level', 
                                  threshold: float = 0.1) -> List[str]:
    """
    Select features based on correlation with target.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input DataFrame
    target_col : str
        Target column name (default: 'stress_level')
    threshold : float
        Minimum absolute correlation threshold (default: 0.1)
    
    Returns:
    --------
    List[str]
        List of selected feature names
    """
    if target_col not in df.columns:
        logger.warning(f"Target column '{target_col}' not found")
        return []
    
    # Calculate correlations
    correlations = df.corr()[target_col].abs().sort_values(ascending=False)
    
    # Select features above threshold (excluding target itself)
    selected_features = correlations[
        (correlations >= threshold) & (correlations.index != target_col)
    ].index.tolist()
    
    logger.info(f"Selected {len(selected_features)} features based on correlation (threshold={threshold})")
    logger.info(f"Selected features: {selected_features}")
    
    return selected_features


def engineer_features(df: pd.DataFrame, include_hrv: bool = True, 
                     include_rolling: bool = True, include_composite: bool = True,
                     rolling_window: int = 5) -> pd.DataFrame:
    """
    Complete feature engineering pipeline.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input DataFrame
    include_hrv : bool
        Include HRV metrics (default: True)
    include_rolling : bool
        Include rolling averages (default: True)
    include_composite : bool
        Include composite indicators (default: True)
    rolling_window : int
        Rolling window size (default: 5)
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with engineered features
    """
    logger.info("Starting feature engineering pipeline...")
    
    df_features = df.copy()
    
    # Calculate HRV metrics
    if include_hrv:
        df_features = calculate_hrv_metrics(df_features)
    
    # Calculate rolling averages
    if include_rolling:
        df_features = calculate_rolling_averages(df_features, window=rolling_window)
    
    # Create composite indicators
    if include_composite:
        df_features = create_composite_indicators(df_features)
    
    # Fill any remaining NaN values
    df_features = df_features.fillna(0)
    
    logger.info(f"Feature engineering completed. New shape: {df_features.shape}")
    logger.info(f"New columns: {[col for col in df_features.columns if col not in df.columns]}")
    
    return df_features


def get_feature_columns(df: pd.DataFrame, exclude_cols: List[str] = None) -> List[str]:
    """
    Get list of feature columns (excluding target and other specified columns).
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input DataFrame
    exclude_cols : List[str]
        Columns to exclude (default: ['stress_level'])
    
    Returns:
    --------
    List[str]
        List of feature column names
    """
    if exclude_cols is None:
        exclude_cols = ['stress_level']
    
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    return feature_cols


if __name__ == "__main__":
    # Example usage
    import sys
    sys.path.append('.')
    
    # Load sample data
    from preprocessing import load_data
    
    data_path = "data/train_data.csv"
    if os.path.exists(data_path):
        df = load_data(data_path)
        
        # Engineer features
        df_features = engineer_features(df)
        
        # Feature selection
        selected = feature_selection_correlation(df_features, threshold=0.1)
        
        print(f"\nEngineered features shape: {df_features.shape}")
        print(f"\nSelected features: {selected}")
        print(f"\nFeature columns: {get_feature_columns(df_features)}")
    else:
        print(f"Data file not found: {data_path}")

