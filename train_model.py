"""
Main training script for Stress Level Detection System

This script orchestrates the complete training pipeline:
1. Generate sample data (if needed)
2. Preprocess data
3. Engineer features
4. Train and evaluate models
5. Save best model
"""

import os
import sys
import yaml
import logging
import argparse

# Add src to path
sys.path.append('.')

from src.generate_data import generate_stress_data, save_data
from src.preprocessing import preprocess_pipeline
from src.features import engineer_features, get_feature_columns
from src.model import train_and_evaluate_models, print_evaluation_summary
from src.preprocessing import load_data
from sklearn.preprocessing import StandardScaler
import joblib

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = 'config.yaml') -> dict:
    """Load configuration from YAML file."""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        logger.info(f"Configuration loaded from {config_path}")
        return config
    except FileNotFoundError:
        logger.warning(f"Config file not found: {config_path}. Using defaults.")
        return {}


def main():
    """Main training pipeline."""
    parser = argparse.ArgumentParser(description='Train Stress Level Detection Model')
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config file')
    parser.add_argument('--generate-data', action='store_true', help='Generate new sample data')
    parser.add_argument('--skip-preprocessing', action='store_true', help='Skip preprocessing if data exists')
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    logger.info("=" * 70)
    logger.info("STRESS LEVEL DETECTION - MODEL TRAINING PIPELINE")
    logger.info("=" * 70)
    
    # Step 1: Generate data (if requested or if data doesn't exist)
    raw_data_path = config.get('data', {}).get('raw_data_path', 'data/raw_data.csv')
    
    if args.generate_data or not os.path.exists(raw_data_path):
        logger.info("Step 1: Generating sample data...")
        data = generate_stress_data(n_samples=1000, random_state=42)
        save_data(data, raw_data_path)
    else:
        logger.info(f"Step 1: Using existing data at {raw_data_path}")
    
    # Step 2: Preprocess data
    train_path = config.get('data', {}).get('train_data_path', 'data/train_data.csv')
    test_path = config.get('data', {}).get('test_data_path', 'data/test_data.csv')
    
    if not args.skip_preprocessing or not (os.path.exists(train_path) and os.path.exists(test_path)):
        logger.info("Step 2: Preprocessing data...")
        train_df, test_df, scaler = preprocess_pipeline(
            raw_data_path,
            test_size=config.get('training', {}).get('test_size', 0.2),
            random_state=config.get('training', {}).get('random_state', 42),
            save_paths={'train': train_path, 'test': test_path}
        )
        
        # Save scaler
        scaler_path = config.get('model', {}).get('scaler_path', 'models/scaler.pkl')
        os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
        joblib.dump(scaler, scaler_path)
        logger.info(f"Scaler saved to {scaler_path}")
    else:
        logger.info("Step 2: Loading preprocessed data...")
        train_df = load_data(train_path)
        test_df = load_data(test_path)
        
        # Load scaler
        scaler_path = config.get('model', {}).get('scaler_path', 'models/scaler.pkl')
        if os.path.exists(scaler_path):
            scaler = joblib.load(scaler_path)
        else:
            scaler = StandardScaler()
            logger.warning(f"Scaler not found at {scaler_path}. Will create new one.")
    
    # Step 3: Engineer features
    logger.info("Step 3: Engineering features...")
    train_df = engineer_features(
        train_df,
        include_hrv=config.get('features', {}).get('hrv_metrics', True),
        include_rolling=True,
        include_composite=config.get('features', {}).get('composite_indicators', True),
        rolling_window=config.get('features', {}).get('rolling_window', 5)
    )
    test_df = engineer_features(
        test_df,
        include_hrv=config.get('features', {}).get('hrv_metrics', True),
        include_rolling=True,
        include_composite=config.get('features', {}).get('composite_indicators', True),
        rolling_window=config.get('features', {}).get('rolling_window', 5)
    )
    
    # Get feature columns
    feature_cols = get_feature_columns(train_df)
    logger.info(f"Using {len(feature_cols)} features: {feature_cols[:5]}...")
    
    # Prepare data
    X_train = train_df[feature_cols]
    y_train = train_df['stress_level']
    X_test = test_df[feature_cols]
    y_test = test_df['stress_level']
    
    # Step 4: Train and evaluate models
    logger.info("Step 4: Training and evaluating models...")
    model_config = config.get('models', {})
    
    output = train_and_evaluate_models(
        X_train, y_train, X_test, y_test, model_config
    )
    
    # Print summary
    print_evaluation_summary(output['results'])
    
    # Step 5: Save best model
    logger.info("Step 5: Saving best model...")
    best_model = output['best_model']
    best_model_name = output['best_model_name']
    
    model_path = config.get('model', {}).get('save_path', 'models/stress_model.pkl')
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    best_model.save(model_path)
    
    logger.info("=" * 70)
    logger.info(f"Training completed! Best model: {best_model_name}")
    logger.info(f"Model saved to: {model_path}")
    logger.info(f"Test Accuracy: {output['results'][best_model_name]['test_accuracy']:.4f}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()

