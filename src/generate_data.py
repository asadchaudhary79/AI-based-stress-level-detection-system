"""
Sample Data Generator for Stress Level Detection System

This module generates synthetic physiological data with realistic parameters
for training and testing the stress detection model.
"""

import numpy as np
import pandas as pd
from typing import Tuple
import os


def generate_stress_data(n_samples: int = 1000, random_state: int = 42) -> pd.DataFrame:
    """
    Generate synthetic physiological data with stress levels.
    
    Parameters:
    -----------
    n_samples : int
        Number of samples to generate (default: 1000)
    random_state : int
        Random seed for reproducibility (default: 42)
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with columns: heart_rate, hrv, gsr, temperature, stress_level
    """
    np.random.seed(random_state)
    
    data = []
    
    for i in range(n_samples):
        # Randomly assign stress level (0: Low, 1: Medium, 2: High)
        stress_level = np.random.choice([0, 1, 2], p=[0.4, 0.35, 0.25])
        
        if stress_level == 0:  # Low stress
            # Normal physiological parameters
            heart_rate = np.random.normal(65, 8)  # Normal resting HR: 60-70
            hrv = np.random.normal(50, 10)  # Higher HRV indicates lower stress
            gsr = np.random.normal(2.5, 0.5)  # Lower GSR (Galvanic Skin Response)
            temperature = np.random.normal(36.5, 0.3)  # Normal body temp
            
        elif stress_level == 1:  # Medium stress
            # Moderate physiological changes
            heart_rate = np.random.normal(80, 10)  # Elevated HR
            hrv = np.random.normal(35, 8)  # Reduced HRV
            gsr = np.random.normal(4.0, 0.7)  # Increased GSR
            temperature = np.random.normal(36.8, 0.4)  # Slightly elevated
            
        else:  # High stress (stress_level == 2)
            # Significant physiological changes
            heart_rate = np.random.normal(95, 12)  # High HR
            hrv = np.random.normal(20, 6)  # Low HRV
            gsr = np.random.normal(6.0, 1.0)  # High GSR
            temperature = np.random.normal(37.2, 0.5)  # Elevated temp
        
        # Add some noise and ensure realistic bounds
        heart_rate = np.clip(heart_rate, 50, 120)
        hrv = np.clip(hrv, 10, 70)
        gsr = np.clip(gsr, 1.0, 8.0)
        temperature = np.clip(temperature, 35.5, 38.0)
        
        data.append({
            'heart_rate': round(heart_rate, 2),
            'hrv': round(hrv, 2),
            'gsr': round(gsr, 2),
            'temperature': round(temperature, 2),
            'stress_level': stress_level
        })
    
    df = pd.DataFrame(data)
    
    # Add some missing values (5% randomly)
    missing_indices = np.random.choice(df.index, size=int(0.05 * len(df)), replace=False)
    for idx in missing_indices:
        col = np.random.choice(['heart_rate', 'hrv', 'gsr', 'temperature'])
        df.loc[idx, col] = np.nan
    
    # Add some outliers (2% randomly)
    outlier_indices = np.random.choice(df.index, size=int(0.02 * len(df)), replace=False)
    for idx in outlier_indices:
        col = np.random.choice(['heart_rate', 'hrv', 'gsr', 'temperature'])
        if col == 'heart_rate':
            df.loc[idx, col] = np.random.uniform(130, 150)
        elif col == 'hrv':
            df.loc[idx, col] = np.random.uniform(5, 15)
        elif col == 'gsr':
            df.loc[idx, col] = np.random.uniform(9, 12)
        else:  # temperature
            df.loc[idx, col] = np.random.uniform(38.5, 39.5)
    
    return df


def save_data(df: pd.DataFrame, filepath: str) -> None:
    """
    Save generated data to CSV file.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame to save
    filepath : str
        Path to save the CSV file
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    df.to_csv(filepath, index=False)
    print(f"Data saved to {filepath}")
    print(f"Shape: {df.shape}")
    print(f"Stress level distribution:\n{df['stress_level'].value_counts().sort_index()}")


if __name__ == "__main__":
    # Generate and save sample data
    print("Generating synthetic stress detection data...")
    data = generate_stress_data(n_samples=1000, random_state=42)
    
    # Save to data folder
    output_path = "data/raw_data.csv"
    save_data(data, output_path)
    
    print("\nData generation complete!")
    print(f"\nSample data:\n{data.head(10)}")
    print(f"\nData statistics:\n{data.describe()}")

