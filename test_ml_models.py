"""
Test script to verify ML models can be loaded and run.
Run this to check if all dependencies are installed and models work correctly.
"""

import sys
import os

# Add App directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'App'))

def test_imports():
    """Test if all required modules can be imported."""
    print("=" * 60)
    print("Testing Imports...")
    print("=" * 60)
    
    try:
        import torch
        print("✓ torch imported successfully")
        print(f"  Version: {torch.__version__}")
    except ImportError as e:
        print("✗ Failed to import torch")
        print(f"  Error: {e}")
        return False
    
    try:
        import torchvision
        print("✓ torchvision imported successfully")
        print(f"  Version: {torchvision.__version__}")
    except ImportError as e:
        print("✗ Failed to import torchvision")
        print(f"  Error: {e}")
        return False
    
    try:
        import tensorflow as tf
        print("✓ tensorflow imported successfully")
        print(f"  Version: {tf.__version__}")
    except ImportError as e:
        print("✗ Failed to import tensorflow")
        print(f"  Error: {e}")
        return False
    
    try:
        import numpy as np
        print("✓ numpy imported successfully")
        print(f"  Version: {np.__version__}")
    except ImportError as e:
        print("✗ Failed to import numpy")
        print(f"  Error: {e}")
        return False
    
    try:
        from PIL import Image
        print("✓ PIL (Pillow) imported successfully")
    except ImportError as e:
        print("✗ Failed to import PIL")
        print(f"  Error: {e}")
        return False
    
    print()
    return True

def test_model_files():
    """Test if model files exist."""
    print("=" * 60)
    print("Testing Model Files...")
    print("=" * 60)
    
    model_dir = os.path.join(os.path.dirname(__file__), 'App', 'ml_models')
    
    seg_model = os.path.join(model_dir, 'segmodelv3.tflite')
    class_model = os.path.join(model_dir, 'classmodelv5.1.tflite')
    
    if os.path.exists(seg_model):
        size = os.path.getsize(seg_model) / (1024 * 1024)  # MB
        print(f"✓ Segmentation model found: segmodelv3.tflite ({size:.2f} MB)")
    else:
        print(f"✗ Segmentation model NOT found: {seg_model}")
        return False
    
    if os.path.exists(class_model):
        size = os.path.getsize(class_model) / (1024 * 1024)  # MB
        print(f"✓ Classification model found: classmodelv5.1.tflite ({size:.2f} MB)")
    else:
        print(f"✗ Classification model NOT found: {class_model}")
        return False
    
    print()
    return True

def test_model_loading():
    """Test if models can be loaded."""
    print("=" * 60)
    print("Testing Model Loading...")
    print("=" * 60)
    
    try:
        from App.ml_models.segmentation_model import SegmentationModel
        print("✓ SegmentationModel class imported")
        
        seg_model = SegmentationModel()
        print("✓ Segmentation model loaded successfully")
        print(f"  Input shape: {seg_model.input_shape}")
    except Exception as e:
        print("✗ Failed to load segmentation model")
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    try:
        from App.ml_models.classification_model import ClassificationModel
        print("✓ ClassificationModel class imported")
        
        class_model = ClassificationModel()
        print("✓ Classification model loaded successfully")
        print(f"  Input shape: {class_model.input_shape}")
    except Exception as e:
        print("✗ Failed to load classification model")
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print()
    return True

def test_ml_controllers():
    """Test if ML controller functions can be imported."""
    print("=" * 60)
    print("Testing ML Controllers...")
    print("=" * 60)
    
    try:
        from App.controllers.ml_models import (
            get_segmentation_model,
            get_classification_model,
            FileStorage_to_Tensor,
            compute_severity,
            get_classification
        )
        print("✓ All ML controller functions imported successfully")
        
        # Test getting models
        seg_model = get_segmentation_model()
        print("✓ get_segmentation_model() works")
        
        class_model = get_classification_model()
        print("✓ get_classification_model() works")
        
    except Exception as e:
        print("✗ Failed to import ML controller functions")
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print()
    return True

def test_database_setup():
    """Test if database models can be imported."""
    print("=" * 60)
    print("Testing Database Models...")
    print("=" * 60)
    
    try:
        from App.models.classification import Classification
        print("✓ Classification model imported")
        
        from App.models.disease_Solution import DiseaseSolution
        print("✓ DiseaseSolution model imported")
        
        from App.controllers.classification import get_classification_id_by_name
        print("✓ Classification controller imported")
        
        from App.controllers.disease_Solution import get_solutions_by_classification
        print("✓ DiseaseSolution controller imported")
        
    except Exception as e:
        print("✗ Failed to import database models/controllers")
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print()
    return True

def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("ML Models Test Suite")
    print("=" * 60 + "\n")
    
    results = []
    
    # Run all tests
    results.append(("Imports", test_imports()))
    results.append(("Model Files", test_model_files()))
    results.append(("Model Loading", test_model_loading()))
    results.append(("ML Controllers", test_ml_controllers()))
    results.append(("Database Setup", test_database_setup()))
    
    # Summary
    print("=" * 60)
    print("Test Summary")
    print("=" * 60)
    
    all_passed = True
    for test_name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status} - {test_name}")
        if not passed:
            all_passed = False
    
    print("=" * 60)
    if all_passed:
        print("🎉 All tests passed! ML models are ready to use.")
    else:
        print("❌ Some tests failed. Please check the errors above.")
    print("=" * 60 + "\n")
    
    return 0 if all_passed else 1

if __name__ == "__main__":
    sys.exit(main())

