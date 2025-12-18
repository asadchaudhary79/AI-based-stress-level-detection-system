# Quick Start Guide

## Setup (One-time)

1. **Create and activate virtual environment:**

   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Linux/Mac
   source venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Training the Model

Run the complete training pipeline:

```bash
python train_model.py --generate-data
```

This will:

- Generate 1000 synthetic samples
- Preprocess the data
- Engineer features
- Train 3 models (Random Forest, SVM, Neural Network)
- Select and save the best model

## Running the System

### Option 1: Using Scripts (Windows)

**Terminal 1 - Start API:**

```bash
run_api.bat
```

**Terminal 2 - Start Dashboard:**

```bash
run_dashboard.bat
```

### Option 2: Using Scripts (Linux/Mac)

**Terminal 1 - Start API:**

```bash
chmod +x run_api.sh
./run_api.sh
```

**Terminal 2 - Start Dashboard:**

```bash
chmod +x run_dashboard.sh
./run_dashboard.sh
```

### Option 3: Manual Commands

**Terminal 1 - Start API:**

```bash
uvicorn api.main:app --reload
```

**Terminal 2 - Start Dashboard:**

```bash
streamlit run frontend/dashboard.py
```

## Using the System

1. **API**: Access at `http://localhost:8000`

   - API Docs: `http://localhost:8000/docs`
   - Health Check: `http://localhost:8000/health`

2. **Dashboard**: Opens automatically at `http://localhost:8501`
   - Single Prediction: Enter values and get instant prediction
   - Batch Prediction: Upload CSV or enter multiple data points
   - Model Metrics: View performance information

## Testing

Run unit tests:

```bash
pytest tests/ -v
```

## Example API Request

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "heart_rate": 75.0,
    "hrv": 45.0,
    "gsr": 3.0,
    "temperature": 36.5
  }'
```

## Troubleshooting

- **Model not found**: Run `python train_model.py` first
- **API not connecting**: Check if API is running on port 8000
- **Import errors**: Ensure virtual environment is activated and dependencies are installed
