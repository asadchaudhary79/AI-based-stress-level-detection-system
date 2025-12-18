"""
Machine Learning Model Module for Stress Level Detection System

This module implements multiple classifiers (Random Forest, SVM, Neural Network),
handles model training, evaluation, hyperparameter tuning, and model persistence.
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional, Any
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class StressLevelClassifier:
    """
    Stress Level Classifier with multiple model options.
    """
    
    def __init__(self, model_type: str = 'random_forest', **kwargs):
        """
        Initialize classifier.
        
        Parameters:
        -----------
        model_type : str
            Type of model: 'random_forest', 'svm', or 'neural_network' (default: 'random_forest')
        **kwargs
            Additional hyperparameters for the model
        """
        self.model_type = model_type
        self.model = None
        self.best_params = None
        
        if model_type == 'random_forest':
            self.model = RandomForestClassifier(**kwargs)
        elif model_type == 'svm':
            self.model = SVC(**kwargs, probability=True)
        elif model_type == 'neural_network':
            self.model = MLPClassifier(**kwargs)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        logger.info(f"Initialized {model_type} classifier")
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """
        Train the model.
        
        Parameters:
        -----------
        X_train : pd.DataFrame
            Training features
        y_train : pd.Series
            Training labels
        """
        logger.info(f"Training {self.model_type} model...")
        self.model.fit(X_train, y_train)
        logger.info("Model training completed")
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions.
        
        Parameters:
        -----------
        X : pd.DataFrame
            Input features
        
        Returns:
        --------
        np.ndarray
            Predicted stress levels
        """
        return self.model.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Get prediction probabilities.
        
        Parameters:
        -----------
        X : pd.DataFrame
            Input features
        
        Returns:
        --------
        np.ndarray
            Prediction probabilities for each class
        """
        return self.model.predict_proba(X)
    
    def evaluate(self, X: pd.DataFrame, y: pd.Series, cv: int = 5) -> Dict[str, Any]:
        """
        Evaluate model using cross-validation.
        
        Parameters:
        -----------
        X : pd.DataFrame
            Features
        y : pd.Series
            Labels
        cv : int
            Number of cross-validation folds (default: 5)
        
        Returns:
        --------
        Dict[str, Any]
            Evaluation metrics
        """
        logger.info(f"Evaluating model with {cv}-fold cross-validation...")
        
        cv_scores = cross_val_score(self.model, X, y, cv=cv, scoring='accuracy')
        
        metrics = {
            'cv_mean_accuracy': cv_scores.mean(),
            'cv_std_accuracy': cv_scores.std(),
            'cv_scores': cv_scores.tolist()
        }
        
        logger.info(f"Cross-validation accuracy: {metrics['cv_mean_accuracy']:.4f} (+/- {metrics['cv_std_accuracy']:.4f})")
        
        return metrics
    
    def hyperparameter_tuning(self, X_train: pd.DataFrame, y_train: pd.Series,
                             param_grid: Dict[str, list], cv: int = 5) -> None:
        """
        Perform hyperparameter tuning using GridSearchCV.
        
        Parameters:
        -----------
        X_train : pd.DataFrame
            Training features
        y_train : pd.Series
            Training labels
        param_grid : Dict[str, list]
            Parameter grid for grid search
        cv : int
            Number of CV folds (default: 5)
        """
        logger.info(f"Performing hyperparameter tuning for {self.model_type}...")
        
        grid_search = GridSearchCV(
            self.model, param_grid, cv=cv, scoring='accuracy', n_jobs=-1, verbose=1
        )
        grid_search.fit(X_train, y_train)
        
        self.model = grid_search.best_estimator_
        self.best_params = grid_search.best_params_
        
        logger.info(f"Best parameters: {self.best_params}")
        logger.info(f"Best CV score: {grid_search.best_score_:.4f}")
    
    def save(self, filepath: str) -> None:
        """
        Save model to file.
        
        Parameters:
        -----------
        filepath : str
            Path to save the model
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.model, filepath)
        logger.info(f"Model saved to {filepath}")
    
    @staticmethod
    def load(filepath: str) -> Any:
        """
        Load model from file.
        
        Parameters:
        -----------
        filepath : str
            Path to the model file
        
        Returns:
        --------
        Any
            Loaded model
        """
        model = joblib.load(filepath)
        logger.info(f"Model loaded from {filepath}")
        return model


def train_and_evaluate_models(X_train: pd.DataFrame, y_train: pd.Series,
                              X_test: pd.DataFrame, y_test: pd.Series,
                              config: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Train and evaluate multiple models.
    
    Parameters:
    -----------
    X_train : pd.DataFrame
        Training features
    y_train : pd.Series
        Training labels
    X_test : pd.DataFrame
        Test features
    y_test : pd.Series
        Test labels
    config : Optional[Dict]
        Configuration dictionary with model parameters
    
    Returns:
    --------
    Dict[str, Any]
        Dictionary with trained models and evaluation results
    """
    if config is None:
        config = {}
    
    models = {}
    results = {}
    
    # Random Forest
    logger.info("=" * 50)
    logger.info("Training Random Forest...")
    rf_params = config.get('random_forest', {})
    rf = StressLevelClassifier('random_forest', **rf_params)
    rf.train(X_train, y_train)
    rf_metrics = rf.evaluate(X_train, y_train)
    rf_test_pred = rf.predict(X_test)
    rf_test_acc = accuracy_score(y_test, rf_test_pred)
    
    models['random_forest'] = rf
    results['random_forest'] = {
        'cv_metrics': rf_metrics,
        'test_accuracy': rf_test_acc,
        'classification_report': classification_report(y_test, rf_test_pred),
        'confusion_matrix': confusion_matrix(y_test, rf_test_pred).tolist()
    }
    
    # SVM
    logger.info("=" * 50)
    logger.info("Training SVM...")
    svm_params = config.get('svm', {})
    svm = StressLevelClassifier('svm', **svm_params)
    svm.train(X_train, y_train)
    svm_metrics = svm.evaluate(X_train, y_train)
    svm_test_pred = svm.predict(X_test)
    svm_test_acc = accuracy_score(y_test, svm_test_pred)
    
    models['svm'] = svm
    results['svm'] = {
        'cv_metrics': svm_metrics,
        'test_accuracy': svm_test_acc,
        'classification_report': classification_report(y_test, svm_test_pred),
        'confusion_matrix': confusion_matrix(y_test, svm_test_pred).tolist()
    }
    
    # Neural Network
    logger.info("=" * 50)
    logger.info("Training Neural Network...")
    nn_params = config.get('neural_network', {})
    nn = StressLevelClassifier('neural_network', **nn_params)
    nn.train(X_train, y_train)
    nn_metrics = nn.evaluate(X_train, y_train)
    nn_test_pred = nn.predict(X_test)
    nn_test_acc = accuracy_score(y_test, nn_test_pred)
    
    models['neural_network'] = nn
    results['neural_network'] = {
        'cv_metrics': nn_metrics,
        'test_accuracy': nn_test_acc,
        'classification_report': classification_report(y_test, nn_test_pred),
        'confusion_matrix': confusion_matrix(y_test, nn_test_pred).tolist()
    }
    
    # Select best model
    best_model_name = max(results.keys(), key=lambda k: results[k]['test_accuracy'])
    best_model = models[best_model_name]
    
    logger.info("=" * 50)
    logger.info(f"Best model: {best_model_name} (Test Accuracy: {results[best_model_name]['test_accuracy']:.4f})")
    
    return {
        'models': models,
        'results': results,
        'best_model': best_model,
        'best_model_name': best_model_name
    }


def print_evaluation_summary(results: Dict[str, Any]) -> None:
    """
    Print evaluation summary for all models.
    
    Parameters:
    -----------
    results : Dict[str, Any]
        Results dictionary from train_and_evaluate_models
    """
    print("\n" + "=" * 70)
    print("MODEL EVALUATION SUMMARY")
    print("=" * 70)
    
    for model_name, result in results.items():
        print(f"\n{model_name.upper()}:")
        print(f"  CV Mean Accuracy: {result['cv_metrics']['cv_mean_accuracy']:.4f} (+/- {result['cv_metrics']['cv_std_accuracy']:.4f})")
        print(f"  Test Accuracy: {result['test_accuracy']:.4f}")
        print(f"\n  Classification Report:")
        print(f"  {result['classification_report']}")
        print(f"\n  Confusion Matrix:")
        print(f"  {result['confusion_matrix']}")


if __name__ == "__main__":
    # Example usage
    import sys
    import yaml
    sys.path.append('.')
    
    from preprocessing import load_data
    from features import engineer_features, get_feature_columns
    
    # Load config
    try:
        with open('config.yaml', 'r') as f:
            config = yaml.safe_load(f)
        model_config = config.get('models', {})
    except:
        model_config = {}
    
    # Load and prepare data
    train_path = "data/train_data.csv"
    test_path = "data/test_data.csv"
    
    if os.path.exists(train_path) and os.path.exists(test_path):
        train_df = load_data(train_path)
        test_df = load_data(test_path)
        
        # Engineer features
        train_df = engineer_features(train_df)
        test_df = engineer_features(test_df)
        
        # Get feature columns
        feature_cols = get_feature_columns(train_df)
        
        # Prepare data
        X_train = train_df[feature_cols]
        y_train = train_df['stress_level']
        X_test = test_df[feature_cols]
        y_test = test_df['stress_level']
        
        # Train and evaluate models
        output = train_and_evaluate_models(X_train, y_train, X_test, y_test, model_config)
        
        # Print summary
        print_evaluation_summary(output['results'])
        
        # Save best model
        best_model = output['best_model']
        model_path = config.get('model', {}).get('save_path', 'models/stress_model.pkl')
        best_model.save(model_path)
        
        print(f"\nBest model ({output['best_model_name']}) saved to {model_path}")
    else:
        print("Training/test data not found. Please run preprocessing first.")

