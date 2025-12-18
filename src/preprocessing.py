"""
Data Preprocessing Module for Stress Level Detection System

This module handles data loading, cleaning, normalization, and train/test splitting.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import logging
import os

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_data(filepath: str) -> pd.DataFrame:
    """
    Load physiological data from CSV file.
    
    Parameters:
    -----------
    filepath : str
        Path to the CSV file
    
    Returns:
    --------
    pd.DataFrame
        Loaded DataFrame
    """
    try:
        df = pd.read_csv(filepath)
        logger.info(f"Data loaded successfully from {filepath}")
        logger.info(f"Shape: {df.shape}")
        return df
    except FileNotFoundError:
        logger.error(f"File not found: {filepath}")
        raise
    except Exception as e:
        logger.error(f"Error loading data: {str(e)}")
        raise


def handle_missing_values(df: pd.DataFrame, strategy: str = 'mean') -> pd.DataFrame:
    """
    Handle missing values in the dataset.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input DataFrame
    strategy : str
        Strategy for imputation: 'mean', 'median', or 'drop' (default: 'mean')
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with missing values handled
    """
    df_cleaned = df.copy()
    
    # Separate features and target
    feature_cols = ['heart_rate', 'hrv', 'gsr', 'temperature']
    
    if strategy == 'drop':
        df_cleaned = df_cleaned.dropna()
        logger.info(f"Dropped rows with missing values. New shape: {df_cleaned.shape}")
    elif strategy == 'mean':
        for col in feature_cols:
            if col in df_cleaned.columns:
                df_cleaned[col].fillna(df_cleaned[col].mean(), inplace=True)
        logger.info("Missing values filled with mean")
    elif strategy == 'median':
        for col in feature_cols:
            if col in df_cleaned.columns:
                df_cleaned[col].fillna(df_cleaned[col].median(), inplace=True)
        logger.info("Missing values filled with median")
    
    return df_cleaned


def remove_outliers(df: pd.DataFrame, method: str = 'iqr') -> pd.DataFrame:
    """
    Remove outliers from the dataset.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input DataFrame
    method : str
        Method for outlier detection: 'iqr' or 'zscore' (default: 'iqr')
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with outliers removed
    """
    df_cleaned = df.copy()
    feature_cols = ['heart_rate', 'hrv', 'gsr', 'temperature']
    initial_shape = df_cleaned.shape
    
    if method == 'iqr':
        # Use Interquartile Range method
        for col in feature_cols:
            if col in df_cleaned.columns:
                Q1 = df_cleaned[col].quantile(0.25)
                Q3 = df_cleaned[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                # Keep only values within bounds
                df_cleaned = df_cleaned[
                    (df_cleaned[col] >= lower_bound) & 
                    (df_cleaned[col] <= upper_bound)
                ]
        
        logger.info(f"Outliers removed using IQR method. Shape: {initial_shape} -> {df_cleaned.shape}")
    
    elif method == 'zscore':
        # Use Z-score method
        from scipy import stats
        z_scores = np.abs(stats.zscore(df_cleaned[feature_cols]))
        df_cleaned = df_cleaned[(z_scores < 3).all(axis=1)]
        logger.info(f"Outliers removed using Z-score method. Shape: {initial_shape} -> {df_cleaned.shape}")
    
    return df_cleaned


def normalize_features(df: pd.DataFrame, scaler: Optional[StandardScaler] = None, 
                       fit: bool = True) -> Tuple[pd.DataFrame, StandardScaler]:
    """
    Normalize/standardize features using StandardScaler.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input DataFrame
    scaler : Optional[StandardScaler]
        Pre-fitted scaler (if None, creates new one)
    fit : bool
        Whether to fit the scaler (default: True)
    
    Returns:
    --------
    Tuple[pd.DataFrame, StandardScaler]
        Normalized DataFrame and fitted scaler
    """
    df_normalized = df.copy()
    feature_cols = ['heart_rate', 'hrv', 'gsr', 'temperature']
    
    if scaler is None:
        scaler = StandardScaler()
    
    if fit:
        scaler.fit(df_normalized[feature_cols])
        logger.info("Scaler fitted on training data")
    
    df_normalized[feature_cols] = scaler.transform(df_normalized[feature_cols])
    logger.info("Features normalized using StandardScaler")
    
    return df_normalized, scaler


def split_data(df: pd.DataFrame, test_size: float = 0.2, 
               random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data into train and test sets.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input DataFrame
    test_size : float
        Proportion of data for testing (default: 0.2)
    random_state : int
        Random seed for reproducibility (default: 42)
    
    Returns:
    --------
    Tuple[pd.DataFrame, pd.DataFrame]
        Train and test DataFrames
    """
    # Separate features and target
    X = df[['heart_rate', 'hrv', 'gsr', 'temperature']]
    y = df['stress_level']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Combine back into DataFrames
    train_df = pd.concat([X_train, y_train], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)
    
    logger.info(f"Data split: Train={train_df.shape}, Test={test_df.shape}")
    
    return train_df, test_df


def preprocess_pipeline(filepath: str, test_size: float = 0.2, 
                       random_state: int = 42, save_paths: Optional[dict] = None) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """
    Complete preprocessing pipeline.
    
    Parameters:
    -----------
    filepath : str
        Path to raw data CSV
    test_size : float
        Proportion for test set (default: 0.2)
    random_state : int
        Random seed (default: 42)
    save_paths : Optional[dict]
        Dictionary with paths to save processed data (optional)
    
    Returns:
    --------
    Tuple[pd.DataFrame, pd.DataFrame, StandardScaler]
        Train DataFrame, Test DataFrame, and fitted scaler
    """
    logger.info("Starting preprocessing pipeline...")
    
    # Load data
    df = load_data(filepath)
    
    # Handle missing values
    df = handle_missing_values(df, strategy='mean')
    
    # Remove outliers
    df = remove_outliers(df, method='iqr')
    
    # Split data before normalization (to avoid data leakage)
    train_df, test_df = split_data(df, test_size=test_size, random_state=random_state)
    
    # Normalize features (fit on train, transform on both)
    train_df, scaler = normalize_features(train_df, fit=True)
    test_df, _ = normalize_features(test_df, scaler=scaler, fit=False)
    
    # Save processed data if paths provided
    if save_paths:
        os.makedirs(os.path.dirname(save_paths.get('train', '')), exist_ok=True)
        os.makedirs(os.path.dirname(save_paths.get('test', '')), exist_ok=True)
        
        train_df.to_csv(save_paths['train'], index=False)
        test_df.to_csv(save_paths['test'], index=False)
        logger.info(f"Processed data saved to {save_paths}")
    
    logger.info("Preprocessing pipeline completed!")
    
    return train_df, test_df, scaler


if __name__ == "__main__":
    # Example usage
    raw_data_path = "data/raw_data.csv"
    train_path = "data/train_data.csv"
    test_path = "data/test_data.csv"
    
    train_df, test_df, scaler = preprocess_pipeline(
        raw_data_path,
        test_size=0.2,
        random_state=42,
        save_paths={'train': train_path, 'test': test_path}
    )
    
    print(f"\nTrain set shape: {train_df.shape}")
    print(f"Test set shape: {test_df.shape}")
    print(f"\nTrain set head:\n{train_df.head()}")

