"""
Unit tests for model module.
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.model import StressLevelClassifier


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    np.random.seed(42)
    n_samples = 100
    X = pd.DataFrame({
        'heart_rate': np.random.normal(75, 10, n_samples),
        'hrv': np.random.normal(40, 8, n_samples),
        'gsr': np.random.normal(3.0, 0.5, n_samples),
        'temperature': np.random.normal(36.5, 0.3, n_samples)
    })
    y = pd.Series(np.random.choice([0, 1, 2], n_samples))
    return X, y


def test_random_forest_classifier(sample_data):
    """Test Random Forest classifier."""
    X, y = sample_data
    classifier = StressLevelClassifier('random_forest', n_estimators=10, random_state=42)
    
    classifier.train(X, y)
    predictions = classifier.predict(X)
    
    assert len(predictions) == len(y)
    assert all(p in [0, 1, 2] for p in predictions)


def test_svm_classifier(sample_data):
    """Test SVM classifier."""
    X, y = sample_data
    classifier = StressLevelClassifier('svm', random_state=42)
    
    classifier.train(X, y)
    predictions = classifier.predict(X)
    
    assert len(predictions) == len(y)
    assert all(p in [0, 1, 2] for p in predictions)


def test_neural_network_classifier(sample_data):
    """Test Neural Network classifier."""
    X, y = sample_data
    classifier = StressLevelClassifier(
        'neural_network',
        hidden_layer_sizes=(10,),
        max_iter=100,
        random_state=42
    )
    
    classifier.train(X, y)
    predictions = classifier.predict(X)
    
    assert len(predictions) == len(y)
    assert all(p in [0, 1, 2] for p in predictions)


def test_predict_proba(sample_data):
    """Test probability prediction."""
    X, y = sample_data
    classifier = StressLevelClassifier('random_forest', n_estimators=10, random_state=42)
    
    classifier.train(X, y)
    probabilities = classifier.predict_proba(X)
    
    assert probabilities.shape[0] == len(X)
    assert probabilities.shape[1] == 3  # 3 classes
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_evaluate(sample_data):
    """Test model evaluation."""
    X, y = sample_data
    classifier = StressLevelClassifier('random_forest', n_estimators=10, random_state=42)
    
    classifier.train(X, y)
    metrics = classifier.evaluate(X, y, cv=3)
    
    assert 'cv_mean_accuracy' in metrics
    assert 'cv_std_accuracy' in metrics
    assert 'cv_scores' in metrics
    assert 0 <= metrics['cv_mean_accuracy'] <= 1

