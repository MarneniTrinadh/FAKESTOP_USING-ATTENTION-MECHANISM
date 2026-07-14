#!/usr/bin/env python3
"""
Dependency installation script for Deepfake Detection System
This script helps install dependencies step by step and handles compatibility issues.
"""

import subprocess
import sys
import os

def run_command(command, description):
    """Run a command and handle errors gracefully"""
    print(f"\n{'='*50}")
    print(f"Installing: {description}")
    print(f"Command: {command}")
    print(f"{'='*50}")
    
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print("✅ Success!")
        if result.stdout:
            print("Output:", result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error: {e}")
        if e.stdout:
            print("STDOUT:", e.stdout)
        if e.stderr:
            print("STDERR:", e.stderr)
        return False

def main():
    print("🚀 Deepfake Detection System - Dependency Installer")
    print("This script will install dependencies step by step.")
    
    # Check Python version
    python_version = sys.version_info
    print(f"\n🐍 Python version: {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    if python_version < (3, 8):
        print("❌ Python 3.8+ is required!")
        return

    if python_version >= (3, 14):
        print("❌ Python 3.14 is not supported by this installer.")
        print("Please use Python 3.12 or 3.13 and run install_python313.py instead.")
        return
    
    # Upgrade pip first
    print("\n📦 Upgrading pip...")
    run_command("python -m pip install --upgrade pip", "Upgrade pip")
    
    # Install core dependencies first
    core_deps = [
        ("flask==2.3.3", "Flask web framework"),
        ("flask-cors==4.0.0", "Flask CORS support"),
        ("python-multipart==0.0.6", "File upload support"),
        ("werkzeug==2.3.7", "WSGI utilities"),
    ]
    
    print("\n🔧 Installing core dependencies...")
    for dep, desc in core_deps:
        run_command(f"pip install {dep}", desc)
    
    # Install PyTorch (CPU version for better compatibility)
    print("\n🔥 Installing PyTorch...")
    if run_command("pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cpu", "PyTorch CPU version"):
        print("✅ PyTorch installed successfully!")
    else:
        print("⚠️  PyTorch installation failed, trying alternative...")
        run_command("pip install torch torchvision", "PyTorch (latest)")
    
    # Install computer vision libraries
    vision_deps = [
        ("opencv-python==4.8.1.78", "OpenCV for computer vision"),
        ("pillow==10.0.1", "PIL for image processing"),
        ("numpy==1.24.3", "NumPy for numerical operations"),
        ("scikit-image==0.21.0", "Scikit-image for image processing"),
    ]
    
    print("\n👁️ Installing computer vision libraries...")
    for dep, desc in vision_deps:
        run_command(f"pip install {dep}", desc)
    
    # Install machine learning libraries
    ml_deps = [
        ("scikit-learn==1.3.0", "Scikit-learn for ML utilities"),
    ]
    
    print("\n🤖 Installing machine learning libraries...")
    for dep, desc in ml_deps:
        run_command(f"pip install {dep}", desc)
    
    # Install MediaPipe (face detection)
    print("\n👤 Installing MediaPipe for face detection...")
    run_command("pip install mediapipe==0.10.3", "MediaPipe")
    
    # Install visualization libraries
    viz_deps = [
        ("matplotlib==3.7.2", "Matplotlib for plotting"),
        ("seaborn==0.12.2", "Seaborn for statistical plots"),
    ]
    
    print("\n📊 Installing visualization libraries...")
    for dep, desc in viz_deps:
        run_command(f"pip install {dep}", desc)
    
    print("\n🎉 Installation complete!")
    print("\n📋 Next steps:")
    print("1. Run: python start.py")
    print("2. Or run: python app.py")
    print("3. Open your browser to: http://localhost:5000")
    
    print("\n⚠️  Note: Some dependencies were commented out due to Windows compatibility issues:")
    print("   - tensorflow (use PyTorch instead)")
    print("   - face-recognition and dlib (use MediaPipe instead)")

if __name__ == "__main__":
    main()
