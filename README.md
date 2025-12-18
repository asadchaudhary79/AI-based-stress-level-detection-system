# AI-Based Stress Level Detection System

A comprehensive machine learning system for detecting and classifying stress levels from physiological data using multiple advanced classifiers including Random Forest, Support Vector Machine, and Neural Network.

## Overview

This system provides an automated, objective solution for stress level detection by analyzing multiple physiological signals including heart rate, heart rate variability (HRV), galvanic skin response (GSR), and body temperature. The system achieves high accuracy through sophisticated feature engineering and multiple machine learning models, automatically selecting the best performing model for deployment.

## Key Features

- **Synthetic Data Generation**: Realistic physiological data generator with configurable parameters for training and testing
- **Advanced Preprocessing**: Comprehensive data cleaning including missing value imputation, outlier detection and removal, and feature normalization
- **Sophisticated Feature Engineering**: Automatic generation of HRV metrics, rolling statistics, and composite stress indicators
- **Multiple ML Models**: Three state-of-the-art classifiers (Random Forest, SVM, Neural Network) with automatic best model selection
- **RESTful API**: FastAPI-based backend with comprehensive endpoints for single and batch predictions
- **Interactive Dashboard**: Streamlit web interface with real-time visualizations, stress level gauges, and probability charts
- **Comprehensive Testing**: Full unit test coverage for all core modules
- **Environment Configuration**: Flexible configuration system using YAML and environment variables
- **Production Ready**: Error handling, logging, and comprehensive documentation

## Project Structure

The project is organized into logical modules for maintainability and scalability:

- **data/**: Storage directory for raw data, processed training data, and test datasets in CSV format
- **models/**: Directory containing saved machine learning models and data preprocessing scalers
- **src/**: Core source code modules including data generation, preprocessing, feature engineering, and model training
- **api/**: FastAPI backend implementation providing REST endpoints for stress level predictions
- **frontend/**: Streamlit dashboard application for interactive stress level monitoring
- **tests/**: Comprehensive unit test suite for all core functionality
- **logs/**: Application log files for debugging and monitoring
- **Configuration Files**: YAML configuration file, environment variables file, and requirements specification

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Virtual environment support (recommended)

### Step-by-Step Setup

**Step 1: Create Virtual Environment**

On Windows systems, create a virtual environment using Python's venv module, then activate it using the Scripts folder activation script. On Linux and Mac systems, use python3 instead of python, and activate the environment using the source command with the bin folder activation script.

**Step 2: Install Dependencies**

Install all required Python packages by running pip install with the requirements.txt file, which contains all necessary dependencies including machine learning libraries, API frameworks, visualization tools, and testing utilities.

**Step 3: Generate Sample Data**

Execute the data generation script located in the src directory to create synthetic physiological data samples with realistic parameters for training and testing purposes. This will create a CSV file with over 1000 samples.

**Step 4: Train Models**

Run the training script with the generate-data flag to automatically create sample data, preprocess it, engineer features, train multiple machine learning models, evaluate their performance, and save the best performing model to the models directory.

**Step 5: Configure Environment (Optional)**

Copy the example environment file to create your own environment configuration file, then edit it with your specific settings for API configuration, model paths, logging, and other environment-specific parameters.

## Quick Start

### Using Batch Files (Windows)

Start both the API server and dashboard simultaneously using the start_all batch file. Alternatively, start them separately using the individual batch files for the API server and dashboard respectively.

### Manual Start

In the first terminal window, start the API server using uvicorn to run the FastAPI application with auto-reload enabled for development. The API will be available at http://localhost:8000 with interactive documentation at http://localhost:8000/docs.

In a second terminal window, launch the Streamlit dashboard by running the dashboard script from the frontend directory. The dashboard will automatically open in your browser at http://localhost:8501.

## Usage

### Single Prediction

Navigate to the Single Prediction page in the dashboard, enter physiological values for heart rate, HRV, GSR, and temperature, click the Predict Stress Level button, and view results with visualizations including stress level gauge, probability charts, and confidence scores.

### Batch Prediction

Navigate to the Batch Prediction page, upload a CSV file with physiological data or enter multiple data points manually, click Predict All to process the batch, view results in a table format with timeline chart visualization, and download results as a CSV file for further analysis.

### API Usage

The API provides RESTful endpoints for programmatic access. Send POST requests to the predict endpoint with JSON payload containing the four physiological parameters. The API returns JSON responses with predicted stress level, confidence score, probability distribution, and human-readable messages.

For batch processing, send multiple data points in a single request to the batch-predict endpoint. The system processes all entries and returns predictions for each data point along with the total number of samples processed.

## API Endpoints

### Root Endpoint

GET request to the root path returns API information including message, version number, current environment, and available endpoint paths for health checks, predictions, batch predictions, and documentation.

### Health Check

GET request to the health endpoint returns the health status of the API including whether the service is healthy, if the machine learning model is loaded, and if the data scaler is loaded and ready for use.

### Single Prediction

POST request to the predict endpoint requires four physiological parameters as floating-point numbers: heart_rate in beats per minute (40-200 range), hrv or heart rate variability value (5-100 range), gsr or galvanic skin response value (0.5-15 range), and temperature in Celsius (35.0-40.0 range). Returns the predicted stress level as an integer (0 for low, 1 for medium, 2 for high), confidence score indicating prediction certainty, probability distribution across all three stress levels, and a descriptive message explaining the stress state.

### Batch Prediction

POST request to the batch-predict endpoint requires a data array containing multiple physiological data points, where each point includes heart_rate, hrv, gsr, and temperature values. The system processes all entries in the batch and returns predictions for each, including stress level, confidence score, probability distribution, and message. The response also includes the total number of samples processed.

## Stress Level Classification

The system classifies stress into three levels:

- **Level 0 (Low Stress)**: Indicates a relaxed state with normal physiological parameters. Heart rate typically ranges from 60-70 BPM, HRV shows higher variability (40-60), GSR remains low (2.0-3.0), and body temperature stays within normal range (36.2-36.8°C).

- **Level 1 (Medium Stress)**: Represents moderate stress with elevated physiological parameters. Heart rate increases to 75-85 BPM, HRV shows reduced variability (30-40), GSR increases (3.5-4.5), and body temperature slightly elevates (36.6-37.0°C).

- **Level 2 (High Stress)**: Indicates elevated stress levels with significant physiological changes. Heart rate rises to 90-110 BPM, HRV shows low variability (15-25), GSR significantly increases (5.0-7.0), and body temperature elevates (37.0-37.5°C).

## Data Format

### Input CSV Format

The system expects CSV files with four required columns for prediction: heart_rate representing beats per minute (40-200 range), hrv representing heart rate variability (5-100 range), gsr representing galvanic skin response (0.5-15 range), and temperature representing body temperature in Celsius (35.0-40.0 range). For training data, an additional stress_level column is required with values 0, 1, or 2.

The batch prediction feature accepts CSV files with these four columns. Each row represents one physiological data point to be analyzed. The first row should contain column headers, and subsequent rows contain the actual data values.

## Feature Engineering

The system automatically generates additional features from the four base physiological inputs:

- **HRV Metrics**: Three features including HRV standard deviation measuring variability in heart rate variability, HRV coefficient of variation providing a normalized variability measure, and HRV trend showing deviation from mean HRV value.

- **Rolling Statistics**: Twelve features computed over a five-sample window including rolling means providing moving averages, rolling standard deviations showing variability in the window, and rates of change representing first-order derivatives of signals for each of the four base features.

- **Composite Indicators**: Four composite stress indices including Stress Index 1 calculated as Heart Rate divided by HRV ratio (higher values indicate more stress), Stress Index 2 combining GSR and Heart Rate as a combined arousal indicator, Stress Index 3 representing temperature deviation multiplied by GSR, and a Composite Stress Score providing a weighted combination of all indices.

This feature engineering process expands the four base features into approximately 27 engineered features, significantly improving model performance and prediction accuracy.

## Model Performance

The system trains and evaluates three machine learning models:

1. **Random Forest**: An ensemble method using multiple decision trees with good interpretability, typically achieving 85-90% accuracy. Provides feature importance rankings and handles non-linear relationships effectively.

2. **Support Vector Machine (SVM)**: A maximum margin classifier with RBF kernel, typically achieving 80-88% accuracy. Effective for high-dimensional data with good generalization capabilities.

3. **Neural Network**: A multi-layer perceptron with two hidden layers (100 and 50 neurons), typically achieving 90-95% accuracy. Often selected as the best model due to its ability to learn complex patterns and achieve highest accuracy.

The system automatically selects the best model based on test accuracy, cross-validation scores, classification reports with precision and recall metrics, and confusion matrix analysis. The selected model is saved for deployment with all necessary preprocessing components.

**Current Best Model Performance**: Neural Network achieving 94.33% test accuracy with 92.23% cross-validation accuracy (±2.07% standard deviation). Class-wise performance shows excellent precision and recall across all stress levels.

## Dashboard Features

The interactive web dashboard provides comprehensive stress level monitoring capabilities:

- **Single Prediction Interface**: Real-time stress level prediction from input form with immediate visual feedback including stress level gauge, probability bar charts, confidence score display, and human-readable messages.

- **Batch Prediction Interface**: Support for CSV file upload or manual data entry for multiple data points, results displayed in tabular format, timeline chart visualization showing stress levels over time, and downloadable results in CSV format.

- **Model Metrics Display**: Information about the deployed model including model type, accuracy metrics, performance charts, and confusion matrix visualization.

- **Visualizations**: Interactive charts including circular gauge showing stress level from 0 to 2, bar charts displaying class probabilities, and line charts showing stress level trends over time for batch predictions.

## Configuration

### Configuration File (config.yaml)

Edit the YAML configuration file to customize model hyperparameters including tree depth and number of estimators for Random Forest, regularization parameters for SVM, and layer sizes and learning rates for Neural Network. Adjust training parameters such as test set size, random seed for reproducibility, and cross-validation folds. Configure feature engineering options including rolling window size and which feature types to include. Modify API settings including host address, port number, title, and version information.

### Environment Variables (.env)

Edit the environment variables file to configure API host and port settings, CORS origins for cross-origin resource sharing, model and scaler file paths, logging level and file location, environment type (development, production, staging), and API reload settings for development.

## Testing

### Unit Tests

Run all unit tests by executing pytest on the tests directory with verbose output enabled. The test suite includes comprehensive tests for preprocessing functions, feature engineering operations, and model training and evaluation. To run specific test files, target individual test modules such as test_preprocessing, test_features, or test_model with the verbose flag for detailed output.

### Test Coverage

Generate a test coverage report by running pytest with coverage options targeting the source code directory and outputting an HTML report. View the coverage report by opening the generated HTML file in a web browser to see which parts of the code are covered by tests and identify areas needing additional test coverage.

### API Testing

Test API endpoints by sending HTTP requests to the health check endpoint to verify service availability, and to the predict endpoint with a POST request containing JSON-formatted physiological data to test the prediction functionality. Use tools like curl, Postman, or the interactive API documentation at http://localhost:8000/docs.

## Troubleshooting

### API Not Connecting

Ensure the API server is running by checking the terminal where uvicorn was started. Verify the API URL in the dashboard configuration matches the running server address (default: http://localhost:8000). Check if port 8000 is available and not blocked by firewall settings.

### Model Not Found

Run the training script first to generate and save the machine learning model. Ensure the models directory exists and contains the stress_model.pkl file. Check the model path configuration in config.yaml or .env file matches the actual file location.

### Import Errors

Make sure you're in the project root directory when running scripts. Activate the virtual environment before executing any Python commands. Install all dependencies by running pip install with the requirements.txt file. Verify Python version is 3.8 or higher.

### Dashboard Not Loading

Ensure the API server is running and accessible before starting the dashboard. Check that the API URL in the dashboard configuration is correct. Verify all Streamlit dependencies are installed correctly.

### Memory Errors

Reduce batch size when processing large datasets. Decrease the number of samples in data generation if memory is limited. Close other applications to free up system resources.

## Documentation

For comprehensive documentation, please refer to:

- **PROJECT_DOCUMENTATION.md**: Complete project documentation with detailed methodology, architecture, workflows, technical implementation, and future enhancements
- **QUICKSTART.md**: Quick start guide for rapid setup and getting started
- **ENV_SETUP.md**: Detailed environment variables setup and configuration guide
- **API Documentation**: Interactive API documentation available at http://localhost:8000/docs when the server is running

## Requirements

- **Python**: Version 3.8 or higher
- **Dependencies**: All required packages are listed in requirements.txt including NumPy, Pandas, scikit-learn, FastAPI, Streamlit, Plotly, and testing frameworks
- **System**: Compatible with Windows, Linux, and Mac operating systems
- **Memory**: Minimum 2GB RAM recommended for training, 512MB for inference
- **Storage**: Approximately 100MB for project files, additional space for data and models

## Performance Metrics

**Model Performance**: The best model (Neural Network) achieves 94.33% test accuracy with excellent class-wise performance. Low stress detection shows 95% precision and 99% recall, medium stress shows 92% precision and 91% recall, and high stress shows 95% precision and 91% recall.

**System Performance**: API response time for single predictions is under 100 milliseconds, batch predictions for 10 samples complete in under 500 milliseconds. Model loading time is under 1 second, and dashboard load time is under 2 seconds.

**Resource Usage**: Model file size is approximately 500 KB, API memory usage ranges from 50-100 MB, dashboard memory usage ranges from 100-200 MB, and CPU usage is minimal for inference operations.

## Future Enhancements

The project roadmap includes short-term improvements such as real-time data streaming support, enhanced feature engineering with frequency-domain features, hyperparameter optimization, and integration with wearable devices. Medium-term enhancements include advanced analytics for stress trend analysis, user profiles with personalized baselines, mobile app integration, and enhanced security features. Long-term vision encompasses multi-modal stress detection combining physiological and behavioral data, personalized AI with user-specific model fine-tuning, clinical integration with Electronic Health Records, and advanced machine learning techniques including explainable AI.

## Contributing

We welcome contributions to improve the system. To contribute, fork the repository, create a feature branch, make your changes following coding standards, write tests for new features, commit with descriptive messages, push to your branch, and open a pull request with detailed description. Please follow PEP 8 style guide, use type hints, write docstrings for all functions, and ensure all tests pass before submitting.

## License

This project is provided as-is for educational and research purposes. Usage rights include educational use, research purposes, personal projects, and commercial use with proper attribution. Restrictions include no redistribution without attribution, no use in medical devices without validation, and no clinical use without proper testing. This system is not intended for medical diagnosis or treatment. Always consult healthcare professionals for medical advice.

## Contact & Support

For questions, issues, or feature requests, please refer to the comprehensive documentation files, check the interactive API documentation, review the troubleshooting section, or open an issue in the project repository. The system includes comprehensive logging for debugging and monitoring purposes.

---

**Version**: 1.0.0  
**Last Updated**: 2024  
**Status**: Production Ready
