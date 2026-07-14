#!/usr/bin/env python3
"""
Basic functionality test for Deepfake Detection System
Tests core components without requiring TensorFlow
"""

import sys
import os

def test_imports():
    """Test if core modules can be imported"""
    print("🔍 Testing imports...")
    
    try:
        import flask
        print("✅ Flask imported successfully")
    except ImportError as e:
        print(f"❌ Flask import failed: {e}")
        return False
    
    try:
        import torch
        print("✅ PyTorch imported successfully")
    except ImportError as e:
        print(f"❌ PyTorch import failed: {e}")
        return False
    
    try:
        import cv2
        print("✅ OpenCV imported successfully")
    except ImportError as e:
        print(f"❌ OpenCV import failed: {e}")
        return False
    
    try:
        import numpy as np
        print("✅ NumPy imported successfully")
    except ImportError as e:
        print(f"❌ NumPy import failed: {e}")
        return False
    
    try:
        import PIL
        print("✅ PIL imported successfully")
    except ImportError as e:
        print(f"❌ PIL import failed: {e}")
        return False
    
    try:
        import mediapipe as mp
        print("✅ MediaPipe imported successfully")
    except ImportError as e:
        print(f"⚠️  MediaPipe not available for Python 3.13: {e}")
        print("✅ Using OpenCV face detection instead")
        return True  # Not a critical failure for Python 3.13
    
    return True

def test_basic_functionality():
    """Test basic functionality"""
    print("\n🔍 Testing basic functionality...")
    
    try:
        import numpy as np
        import cv2
        
        # Test NumPy
        arr = np.array([1, 2, 3, 4, 5])
        print("✅ NumPy array operations work")
        
        # Test OpenCV
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        print("✅ OpenCV image processing works")
        
        return True
    except Exception as e:
        print(f"❌ Basic functionality test failed: {e}")
        return False

def test_flask_app():
    """Test if Flask app can be created"""
    print("\n🔍 Testing Flask app creation...")
    
    try:
        from flask import Flask
        app = Flask(__name__)
        print("✅ Flask app created successfully")
        return True
    except Exception as e:
        print(f"❌ Flask app creation failed: {e}")
        return False

def test_model_imports():
    """Test if model modules can be imported"""
    print("\n🔍 Testing model imports...")
    
    try:
        from models.deepfake_detector import create_deepfake_detector, create_skin_analyzer
        print("✅ Model modules imported successfully")
        return True
    except Exception as e:
        print(f"❌ Model imports failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🚀 Deepfake Detection System - Basic Test")
    print("=" * 50)
    
    tests = [
        ("Import Test", test_imports),
        ("Basic Functionality", test_basic_functionality),
        ("Flask App", test_flask_app),
        ("Model Imports", test_model_imports),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} crashed: {e}")
            results.append((test_name, False))
    
    print("\n" + "=" * 50)
    print("📊 Test Results Summary:")
    print("=" * 50)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! System is ready to use.")
        print("\nNext steps:")
        print("1. Run: python start.py")
        print("2. Or run: python app.py")
        print("3. Open browser to: http://localhost:5000")
    else:
        print("⚠️  Some tests failed. Check the troubleshooting guide.")
        print("\nTry running:")
        print("1. python install_dependencies.py")
        print("2. Or: install_windows.bat (Windows users)")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
