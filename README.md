# ML Model Files - Essential Components

This directory contains all the essential files needed to run the ML models for plant disease classification.

## Directory Structure

```
Needed/
├── App/
│   ├── ml_models/              # ML Model files
│   │   ├── __init__.py
│   │   ├── segmentation_model.py
│   │   ├── classification_model.py
│   │   ├── segmodelv3.tflite       # Segmentation model (REQUIRED)
│   │   └── classmodelv5.1.tflite   # Classification model (REQUIRED)
│   │
│   ├── controllers/            # ML processing functions
│   │   ├── __init__.py
│   │   ├── ml_models.py        # Core ML functions
│   │   ├── classification.py   # Classification lookups
│   │   └── disease_Solution.py # Solution lookups
│   │
│   ├── models/                 # Database models (for reference data)
│   │   ├── __init__.py
│   │   ├── classification.py
│   │   └── disease_Solution.py
│   │
│   ├── database.py             # Database setup
│   ├── config.py               # Configuration
│   └── default_config.py       # Default config values
│
└── README.md                   # This file
```

## Critical Files

**Must-have for ML inference:**
- `App/ml_models/segmodelv3.tflite` - Segmentation model binary
- `App/ml_models/classmodelv5.1.tflite` - Classification model binary
- `App/ml_models/segmentation_model.py` - Segmentation model wrapper
- `App/ml_models/classification_model.py` - Classification model wrapper
- `App/controllers/ml_models.py` - Core ML processing functions

## Python Dependencies Required

```python
torch                          # PyTorch for tensor operations
torchvision                    # Image transforms
tensorflow-cpu==2.12.0        # For loading .tflite models
Pillow (PIL)                  # Image processing
numpy                          # Array operations
Flask                          # Web framework (for API)
Flask-CORS                     # CORS support
Flask-SQLAlchemy               # Database ORM
```

## What These Files Do

1. **Segmentation Model** (`segmodelv3.tflite`)
   - Separates leaf pixels from disease pixels in an image
   - Input: Image tensor
   - Output: Leaf mask + Disease mask

2. **Classification Model** (`classmodelv5.1.tflite`)
   - Identifies the type of plant disease
   - Input: Disease mask from segmentation
   - Output: Disease classification (8 possible classes)

3. **Processing Functions** (`ml_models.py`)
   - `FileStorage_to_Tensor()` - Converts image to tensor
   - `compute_severity()` - Calculates disease severity percentage
   - `get_classification()` - Processes model outputs to get disease name

4. **Reference Data** (Database models)
   - Classification names and IDs
   - Disease solutions/treatments
   - Used to look up treatment recommendations after classification

## Testing

### Test Script 1: `test_ml_models.py`
Comprehensive test suite that checks:
- All Python dependencies are installed
- Model files (.tflite) exist
- Models can be loaded successfully
- All ML controller functions work
- Database models can be imported

**Run it:**
```bash
cd Needed
python test_ml_models.py
```

### Test Script 2: `run_test.py`
Starts a minimal Flask server to test the actual `/classify` endpoint.

**Run it:**
```bash
cd Needed
python run_test.py
```

This will start a server on `http://localhost:5000` with:
- `GET /health` - Health check
- `GET /test` - Test endpoint
- `POST /classify` - Classify an image (requires 'image' file in form-data)

**Test with curl:**
```bash
curl -X POST http://localhost:5000/classify \
  -F "image=@path/to/your/image.jpg"
```

## Usage

These files are used by the `/classify` API endpoint which:
1. Accepts an image file
2. Runs segmentation model
3. Runs classification model
4. Computes severity
5. Looks up solutions from database
6. Returns JSON response with results

