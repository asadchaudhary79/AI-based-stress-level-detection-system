# Environment Variables Setup

## .env File Created ✅

A `.env` file has been created for API configuration. This file contains all the necessary environment variables for the API.

## Environment Variables

The `.env` file includes:

### API Configuration
- `API_HOST` - API server host (default: 0.0.0.0)
- `API_PORT` - API server port (default: 8000)
- `API_TITLE` - API title
- `API_VERSION` - API version

### CORS Settings
- `CORS_ORIGINS` - Allowed CORS origins (use `*` for all, or comma-separated list)

### Model Paths
- `MODEL_PATH` - Path to trained model file
- `SCALER_PATH` - Path to scaler file
- `FEATURE_SELECTOR_PATH` - Path to feature selector file

### Logging
- `LOG_LEVEL` - Logging level (DEBUG, INFO, WARNING, ERROR)
- `LOG_FILE` - Path to log file

### Environment
- `ENVIRONMENT` - Environment type (development, production, staging)

### API Settings
- `API_RELOAD` - Enable auto-reload (true/false)
- `API_WORKERS` - Number of worker processes

## Usage

The API automatically loads environment variables from the `.env` file using `python-dotenv`.

### Customizing Settings

Edit the `.env` file to change any settings:

```env
# Example: Change API port
API_PORT=8080

# Example: Set specific CORS origins
CORS_ORIGINS=http://localhost:3000,http://localhost:8501

# Example: Change log level
LOG_LEVEL=DEBUG
```

### Production Settings

For production, update these values:

```env
ENVIRONMENT=production
API_RELOAD=false
API_WORKERS=4
CORS_ORIGINS=https://yourdomain.com
LOG_LEVEL=WARNING
```

## Security Note

⚠️ The `.env` file is already in `.gitignore` and will not be committed to version control. This is important for security.

## .env.example

A `.env.example` file is provided as a template. You can copy it to create your own `.env` file:

```bash
cp .env.example .env
```

