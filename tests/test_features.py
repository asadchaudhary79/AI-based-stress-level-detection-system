"""
Unit tests for feature engineering module.
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.features import (
    calculate_hrv_metrics, calculate_rolling_averages,
    create_composite_indicators, engineer_features,
    feature_selection_correlation, get_feature_columns
)


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    np.random.seed(42)
    data = {
        'heart_rate': np.random.normal(75, 10, 50),
        'hrv': np.random.normal(40, 8, 50),
        'gsr': np.random.normal(3.0, 0.5, 50),
        'temperature': np.random.normal(36.5, 0.3, 50),
        'stress_level': np.random.choice([0, 1, 2], 50)
    }
    return pd.DataFrame(data)


def test_calculate_hrv_metrics(sample_data):
    """Test HRV metrics calculation."""
    result = calculate_hrv_metrics(sample_data)
    
    assert 'hrv_std' in result.columns
    assert 'hrv_cv' in result.columns
    assert 'hrv_trend' in result.columns


def test_calculate_rolling_averages(sample_data):
    """Test rolling averages calculation."""
    result = calculate_rolling_averages(sample_data, window=5)
    
    assert 'heart_rate_rolling_mean' in result.columns
    assert 'heart_rate_rolling_std' in result.columns
    assert 'heart_rate_roc' in result.columns


def test_create_composite_indicators(sample_data):
    """Test composite indicator creation."""
    result = create_composite_indicators(sample_data)
    
    assert 'stress_index_1' in result.columns
    assert 'stress_index_2' in result.columns
    assert 'stress_index_3' in result.columns
    assert 'composite_stress_score' in result.columns


def test_engineer_features(sample_data):
    """Test complete feature engineering pipeline."""
    result = engineer_features(sample_data)
    
    assert len(result.columns) > len(sample_data.columns)
    assert result.isna().sum().sum() == 0  # No NaN values


def test_feature_selection_correlation(sample_data):
    """Test feature selection based on correlation."""
    # Engineer features first
    df_features = engineer_features(sample_data)
    
    selected = feature_selection_correlation(df_features, threshold=0.1)
    
    assert isinstance(selected, list)
    assert len(selected) > 0


def test_get_feature_columns(sample_data):
    """Test getting feature columns."""
    features = get_feature_columns(sample_data, exclude_cols=['stress_level'])
    
    assert 'stress_level' not in features
    assert 'heart_rate' in features
    assert 'hrv' in features

