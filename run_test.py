"""
Simple Flask app test to verify the ML models work in a Flask context.
This creates a minimal Flask app and tests the /classify endpoint.
"""

import sys
import os

# Add App directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'App'))

from flask import Flask, request, jsonify
from flask_cors import CORS

# Import ML functions
from App.controllers.ml_models import *
from App.controllers.classification import *
from App.controllers.disease_Solution import *

app = Flask(__name__)
CORS(app)

# Initialize models
print("Loading ML models...")
try:
    segmentation_model = get_segmentation_model()
    print("✓ Segmentation model loaded")
except Exception as e:
    print(f"✗ Failed to load segmentation model: {e}")
    sys.exit(1)

print("✓ All models loaded successfully!\n")

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({'status': 'healthy', 'message': 'ML server is running'}), 200

@app.route('/test', methods=['GET'])
def test_endpoint():
    """Test endpoint."""
    return jsonify({
        'message': 'Server is running',
        'models_loaded': True,
        'segmentation_model': 'loaded',
        'classification_model': 'ready'
    }), 200

@app.route('/classify', methods=['POST'])
def classify_image():
    """
    ML classification endpoint.
    Accepts an image file and returns classification results.
    """
    try:
        # Check if image is provided
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
        
        image_file = request.files['image']
        if image_file.filename == '':
            return jsonify({'error': 'Empty file name'}), 400

        image_data = image_file.read()

        # Step 1: Load image as tensor
        image = FileStorage_to_Tensor(image_data)
        
        # Step 2: Segment image
        leaf, disease = segmentation_model.forward(image.unsqueeze(0))
        
        # Step 3: Compute severity
        severity = compute_severity(leaf.squeeze(0), disease.squeeze(0))
        
        # Step 4: Classify disease
        classification_model = get_classification_model()
        outputs = classification_model.forward(disease)
        classification = get_classification(outputs)

        # Step 5: Get classification id and solutions
        try:
            classification_ID = get_classification_id_by_name(classification)
            solutions = get_solutions_by_classification(classification_ID)
            solutions_list = [solution['solution'] for solution in solutions]
        except Exception as db_error:
            # If database is not initialized, return without solutions
            print(f"Warning: Database not initialized. Error: {db_error}")
            classification_ID = None
            solutions_list = []

        return jsonify({
            "severity": float(severity),
            "classification": classification,
            "classification_id": classification_ID,
            "solutions": solutions_list
        }), 200

    except Exception as e:
        print(f"Error processing image: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'error': str(e)
        }), 500

if __name__ == '__main__':
    print("=" * 60)
    print("Starting ML Model Test Server")
    print("=" * 60)
    print("\nEndpoints available:")
    print("  GET  /health  - Health check")
    print("  GET  /test    - Test endpoint")
    print("  POST /classify - Classify an image (requires 'image' file in form-data)")
    print("\nStarting server on http://localhost:5000")
    print("Press Ctrl+C to stop\n")
    print("=" * 60 + "\n")
    
    try:
        app.run(host='0.0.0.0', port=5000, debug=True)
    except KeyboardInterrupt:
        print("\n\nServer stopped by user.")
    except Exception as e:
        print(f"\n✗ Failed to start server: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

