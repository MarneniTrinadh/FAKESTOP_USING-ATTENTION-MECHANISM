#!/usr/bin/env python3
"""
Test script for Deepfake Detection System
"""

import sys
import os
import numpy as np
import cv2
from pathlib import Path

def test_imports():
    """Test if all required modules can be imported"""
    print("🔍 Testing imports...")
    
    try:
        import torch
        print(f"✅ PyTorch {torch.__version__}")
    except ImportError as e:
        print(f"❌ PyTorch: {e}")
        return False
    
    try:
        import torchvision
        print(f"✅ TorchVision {torchvision.__version__}")
    except ImportError as e:
        print(f"❌ TorchVision: {e}")
        return False
    
    try:
        import tensorflow as tf
        print(f"✅ TensorFlow {tf.__version__}")
    except ImportError as e:
        print(f"❌ TensorFlow: {e}")
        return False
    
    try:
        import cv2
        print(f"✅ OpenCV {cv2.__version__}")
    except ImportError as e:
        print(f"❌ OpenCV: {e}")
        return False
    
    try:
        import numpy as np
        print(f"✅ NumPy {np.__version__}")
    except ImportError as e:
        print(f"❌ NumPy: {e}")
        return False
    
    try:
        import mediapipe as mp
        print(f"✅ MediaPipe {mp.__version__}")
    except ImportError as e:
        print(f"❌ MediaPipe: {e}")
        return False
    
    try:
        import flask
        print(f"✅ Flask {flask.__version__}")
    except ImportError as e:
        print(f"❌ Flask: {e}")
        return False
    
    return True

def test_models():
    """Test if custom models can be created"""
    print("\n🤖 Testing model creation...")
    
    try:
        from models.deepfake_detector import create_deepfake_detector, create_skin_analyzer
        
        # Test deepfake detector
        detector = create_deepfake_detector(model_type='advanced')
        print("✅ Deepfake detector created successfully")
        
        # Test skin analyzer
        analyzer = create_skin_analyzer(analyzer_type='advanced')
        print("✅ Skin analyzer created successfully")
        
        return True
        
    except Exception as e:
        print(f"❌ Model creation failed: {e}")
        return False

def test_image_processing():
    """Test image processing capabilities"""
    print("\n🖼️  Testing image processing...")
    
    try:
        # Create a test image
        test_img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        
        # Test OpenCV operations
        gray = cv2.cvtColor(test_img, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(test_img, (128, 128))
        
        print("✅ Image processing operations successful")
        return True
        
    except Exception as e:
        print(f"❌ Image processing failed: {e}")
        return False

def test_attention_mechanism():
    """Test attention mechanism"""
    print("\n🧠 Testing attention mechanism...")
    
    try:
        import torch
        
        from models.deepfake_detector import MultiHeadAttention, SpatialAttentionModule, ChannelAttentionModule
        
        # Test multi-head attention
        batch_size, seq_len, d_model = 2, 64, 256
        num_heads = 8
        
        attention = MultiHeadAttention(d_model, num_heads)
        x = torch.randn(batch_size, seq_len, d_model)
        
        output, weights = attention(x, x, x)
        print(f"✅ Multi-head attention: input {x.shape} -> output {output.shape}")
        
        # Test spatial attention
        spatial_attn = SpatialAttentionModule(64)
        x_spatial = torch.randn(2, 64, 32, 32)
        output_spatial, weights_spatial = spatial_attn(x_spatial)
        print(f"✅ Spatial attention: input {x_spatial.shape} -> output {output_spatial.shape}")
        
        # Test channel attention
        channel_attn = ChannelAttentionModule(64)
        output_channel, weights_channel = channel_attn(x_spatial)
        print(f"✅ Channel attention: input {x_spatial.shape} -> output {output_channel.shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ Attention mechanism test failed: {e}")
        return False

def test_skin_analysis():
    """Test skin texture analysis"""
    print("\n🔬 Testing skin texture analysis...")
    
    try:
        from models.deepfake_detector import SkinTextureAnalyzerAdvanced
        
        # Create analyzer
        analyzer = SkinTextureAnalyzerAdvanced()
        
        # Create test image
        test_img = np.random.randint(100, 200, (256, 256, 3), dtype=np.uint8)
        
        # Test analysis
        results = analyzer.analyze_texture_advanced(test_img)
        
        print("✅ Skin texture analysis successful")
        print(f"   Texture Quality: {results['texture_quality']:.3f}")
        print(f"   Texture Consistency: {results['texture_consistency']:.3f}")
        print(f"   Pore Detection: {results['pore_detection']:.3f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Skin analysis test failed: {e}")
        return False

def test_flask_app():
    """Test Flask application setup"""
    print("\n🌐 Testing Flask application...")
    
    try:
        from app import app
        
        # Test if app can be created
        with app.test_client() as client:
            response = client.get('/')
            print("✅ Flask application created successfully")
            print(f"   Response status: {response.status_code}")
        
        return True
        
    except Exception as e:
        print(f"❌ Flask application test failed: {e}")
        return False

def run_all_tests():
    """Run all tests"""
    print("🧪 Deepfake Detection System - System Test")
    print("=" * 50)
    
    tests = [
        ("Import Test", test_imports),
        ("Model Creation Test", test_models),
        ("Image Processing Test", test_image_processing),
        ("Attention Mechanism Test", test_attention_mechanism),
        ("Skin Analysis Test", test_skin_analysis),
        ("Flask Application Test", test_flask_app)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n{test_name}:")
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"❌ Test failed with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 Test Results Summary:")
    print("=" * 50)
    
    passed = sum(1 for _, success in results if success)
    total = len(results)
    
    for test_name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{test_name}: {status}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! System is ready to use.")
        return True
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
        return False

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
