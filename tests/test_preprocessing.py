"""
Unit tests for preprocessing module.
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.preprocessing import (
    load_data, handle_missing_values, remove_outliers,
    normalize_features, split_data
)


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    np.random.seed(42)
    data = {
        'heart_rate': np.random.normal(75, 10, 100),
        'hrv': np.random.normal(40, 8, 100),
        'gsr': np.random.normal(3.0, 0.5, 100),
        'temperature': np.random.normal(36.5, 0.3, 100),
        'stress_level': np.random.choice([0, 1, 2], 100)
    }
    return pd.DataFrame(data)


def test_handle_missing_values_mean(sample_data):
    """Test missing value handling with mean strategy."""
    # Add some missing values
    sample_data.loc[0, 'heart_rate'] = np.nan
    sample_data.loc[1, 'hrv'] = np.nan
    
    result = handle_missing_values(sample_data, strategy='mean')
    
    assert result['heart_rate'].isna().sum() == 0
    assert result['hrv'].isna().sum() == 0


def test_handle_missing_values_drop(sample_data):
    """Test missing value handling with drop strategy."""
    # Add some missing values
    sample_data.loc[0, 'heart_rate'] = np.nan
    
    result = handle_missing_values(sample_data, strategy='drop')
    
    assert result['heart_rate'].isna().sum() == 0
    assert len(result) < len(sample_data)


def test_remove_outliers_iqr(sample_data):
    """Test outlier removal using IQR method."""
    # Add an outlier
    sample_data.loc[0, 'heart_rate'] = 200
    
    result = remove_outliers(sample_data, method='iqr')
    
    assert len(result) <= len(sample_data)
    assert result['heart_rate'].max() < 200


def test_normalize_features(sample_data):
    """Test feature normalization."""
    result, scaler = normalize_features(sample_data, fit=True)
    
    # Check that features are normalized (mean ~0, std ~1)
    assert abs(result['heart_rate'].mean()) < 0.1
    assert abs(result['heart_rate'].std() - 1.0) < 0.1
    assert scaler is not None


def test_split_data(sample_data):
    """Test data splitting."""
    train_df, test_df = split_data(sample_data, test_size=0.2, random_state=42)
    
    assert len(train_df) + len(test_df) == len(sample_data)
    assert len(test_df) / len(sample_data) == pytest.approx(0.2, rel=0.1)
    assert 'stress_level' in train_df.columns
    assert 'stress_level' in test_df.columns

