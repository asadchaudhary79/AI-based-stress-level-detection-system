"""
Streamlit Dashboard for Stress Level Detection System

This module provides a web-based interface for stress level prediction and visualization.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import requests
import json
from typing import Dict, List
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# Page configuration
st.set_page_config(
    page_title="Stress Level Detection Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API endpoint
API_URL = os.getenv("API_URL", "http://localhost:8000")


def check_api_health() -> bool:
    """Check if API is available."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=2)
        return response.status_code == 200
    except:
        return False


def predict_stress(heart_rate: float, hrv: float, gsr: float, temperature: float) -> Dict:
    """Make prediction via API."""
    try:
        data = {
            "heart_rate": heart_rate,
            "hrv": hrv,
            "gsr": gsr,
            "temperature": temperature
        }
        response = requests.post(f"{API_URL}/predict", json=data, timeout=5)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        return None


def batch_predict(data: List[Dict]) -> Dict:
    """Make batch predictions via API."""
    try:
        payload = {"data": data}
        response = requests.post(f"{API_URL}/batch-predict", json=payload, timeout=10)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"Batch prediction error: {str(e)}")
        return None


def create_stress_gauge(stress_level: int, confidence: float):
    """Create a gauge chart for stress level."""
    stress_labels = ["Low", "Medium", "High"]
    stress_colors = ["#00ff00", "#ffaa00", "#ff0000"]
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=stress_level,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': f"Stress Level: {stress_labels[stress_level]}<br><span style='font-size:0.8em'>Confidence: {confidence:.1%}</span>"},
        delta={'reference': 1, 'position': "top"},
        gauge={
            'axis': {'range': [None, 2], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': stress_colors[stress_level]},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 0.5], 'color': "lightgreen"},
                {'range': [0.5, 1.5], 'color': "yellow"},
                {'range': [1.5, 2], 'color': "lightcoral"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 2
            }
        }
    ))
    
    fig.update_layout(height=300)
    return fig


def create_probability_chart(probabilities: Dict):
    """Create a bar chart for stress level probabilities."""
    fig = go.Figure(data=[
        go.Bar(
            x=list(probabilities.keys()),
            y=list(probabilities.values()),
            marker_color=['green', 'orange', 'red'],
            text=[f"{v:.1%}" for v in probabilities.values()],
            textposition='auto'
        )
    ])
    
    fig.update_layout(
        title="Stress Level Probabilities",
        xaxis_title="Stress Level",
        yaxis_title="Probability",
        yaxis_range=[0, 1],
        height=300
    )
    
    return fig


def create_timeline_chart(df: pd.DataFrame):
    """Create a timeline chart of stress levels."""
    fig = px.line(
        df,
        x=df.index,
        y='stress_level',
        title="Stress Level Over Time",
        labels={'stress_level': 'Stress Level', 'index': 'Time Point'}
    )
    
    fig.update_traces(line_color='red', line_width=2)
    fig.update_layout(height=400)
    
    return fig


# Main app
def main():
    """Main dashboard function."""
    st.title("📊 Stress Level Detection Dashboard")
    st.markdown("---")
    
    # Check API health
    api_available = check_api_health()
    
    if not api_available:
        st.warning("⚠️ API is not available. Please ensure the API server is running.")
        st.info("Start the API server with: `uvicorn api.main:app --reload`")
        return
    
    st.success("✅ API is connected")
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Choose a page", ["Single Prediction", "Batch Prediction", "Model Metrics"])
    
    if page == "Single Prediction":
        st.header("Single Stress Level Prediction")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Input Physiological Data")
            heart_rate = st.number_input("Heart Rate (BPM)", min_value=40.0, max_value=200.0, value=75.0, step=1.0)
            hrv = st.number_input("Heart Rate Variability (HRV)", min_value=5.0, max_value=100.0, value=45.0, step=1.0)
            gsr = st.number_input("Galvanic Skin Response (GSR)", min_value=0.5, max_value=15.0, value=3.0, step=0.1)
            temperature = st.number_input("Body Temperature (°C)", min_value=35.0, max_value=40.0, value=36.5, step=0.1)
            
            if st.button("Predict Stress Level", type="primary"):
                with st.spinner("Predicting..."):
                    result = predict_stress(heart_rate, hrv, gsr, temperature)
                    
                    if result:
                        st.session_state['prediction_result'] = result
        
        with col2:
            st.subheader("Prediction Results")
            
            if 'prediction_result' in st.session_state:
                result = st.session_state['prediction_result']
                
                # Stress level gauge
                st.plotly_chart(
                    create_stress_gauge(result['stress_level'], result['confidence']),
                    use_container_width=True
                )
                
                # Probabilities chart
                st.plotly_chart(
                    create_probability_chart(result['probabilities']),
                    use_container_width=True
                )
                
                # Text results
                stress_labels = {0: "Low", 1: "Medium", 2: "High"}
                stress_colors = {0: "🟢", 1: "🟡", 2: "🔴"}
                
                st.markdown(f"### {stress_colors[result['stress_level']]} {stress_labels[result['stress_level']]} Stress")
                st.info(result['message'])
                st.metric("Confidence", f"{result['confidence']:.1%}")
    
    elif page == "Batch Prediction":
        st.header("Batch Stress Level Prediction")
        
        # File upload
        uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                
                # Check required columns
                required_cols = ['heart_rate', 'hrv', 'gsr', 'temperature']
                if not all(col in df.columns for col in required_cols):
                    st.error(f"CSV must contain columns: {', '.join(required_cols)}")
                else:
                    st.success(f"✅ Loaded {len(df)} records")
                    st.dataframe(df.head(10))
                    
                    if st.button("Predict All", type="primary"):
                        with st.spinner("Processing batch predictions..."):
                            # Prepare data
                            data_list = df[required_cols].to_dict('records')
                            
                            # Make predictions
                            result = batch_predict(data_list)
                            
                            if result:
                                # Add predictions to dataframe
                                predictions = result['predictions']
                                df['predicted_stress'] = [p['stress_level'] for p in predictions]
                                df['confidence'] = [p['confidence'] for p in predictions]
                                
                                st.success(f"✅ Processed {result['total_samples']} predictions")
                                
                                # Display results
                                st.subheader("Prediction Results")
                                st.dataframe(df)
                                
                                # Timeline chart
                                st.subheader("Stress Level Timeline")
                                st.plotly_chart(create_timeline_chart(df), use_container_width=True)
                                
                                # Download results
                                csv = df.to_csv(index=False)
                                st.download_button(
                                    label="Download Results CSV",
                                    data=csv,
                                    file_name="stress_predictions.csv",
                                    mime="text/csv"
                                )
            
            except Exception as e:
                st.error(f"Error processing file: {str(e)}")
        
        # Manual batch input
        st.subheader("Or Enter Data Manually")
        num_entries = st.number_input("Number of entries", min_value=1, max_value=10, value=3)
        
        entries = []
        for i in range(num_entries):
            with st.expander(f"Entry {i+1}"):
                hr = st.number_input(f"Heart Rate", key=f"hr_{i}", value=75.0)
                hrv_val = st.number_input(f"HRV", key=f"hrv_{i}", value=45.0)
                gsr_val = st.number_input(f"GSR", key=f"gsr_{i}", value=3.0)
                temp = st.number_input(f"Temperature", key=f"temp_{i}", value=36.5)
                entries.append({
                    'heart_rate': hr,
                    'hrv': hrv_val,
                    'gsr': gsr_val,
                    'temperature': temp
                })
        
        if st.button("Predict Batch", type="primary"):
            with st.spinner("Processing..."):
                result = batch_predict(entries)
                if result:
                    st.success(f"✅ Processed {result['total_samples']} predictions")
                    for i, pred in enumerate(result['predictions']):
                        st.json(pred)
    
    elif page == "Model Metrics":
        st.header("Model Performance Metrics")
        st.info("Model metrics would be displayed here. This requires model evaluation data.")
        
        # Placeholder for model metrics
        st.subheader("Model Information")
        st.text("""
        Model Type: Random Forest / SVM / Neural Network
        Training Accuracy: N/A
        Test Accuracy: N/A
        Cross-Validation Score: N/A
        """)


if __name__ == "__main__":
    main()

