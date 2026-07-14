#!/usr/bin/env python3
"""
Python 3.13 Compatible Dependency Installer for Deepfake Detection System
This script handles Python 3.13 compatibility issues and installs working alternatives.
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
    print("🚀 Deepfake Detection System - Python 3.13 Compatible Installer")
    print("This script will install dependencies compatible with Python 3.13.")
    
    # Check Python version
    python_version = sys.version_info
    print(f"\n🐍 Python version: {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    if python_version < (3, 8):
        print("❌ Python 3.8+ is required!")
        return
    
    if python_version >= (3, 13):
        print("⚠️  Python 3.13 detected - using compatible packages")
        print("Note: Some packages may not be available for Python 3.13")
    
    # Upgrade pip first
    print("\n📦 Upgrading pip...")
    run_command("python -m pip install --upgrade pip", "Upgrade pip")
    
    # Install core dependencies first
    core_deps = [
        ("flask>=3.0.0", "Flask web framework"),
        ("flask-cors>=4.0.0", "Flask CORS support"),
        ("python-multipart>=0.0.6", "File upload support"),
        ("werkzeug>=3.0.0", "WSGI utilities"),
    ]
    
    print("\n🔧 Installing core dependencies...")
    for dep, desc in core_deps:
        run_command(f"pip install {dep}", desc)
    
    # Install PyTorch (latest version for Python 3.13)
    print("\n🔥 Installing PyTorch...")
    if run_command("pip install torch torchvision", "PyTorch (latest)"):
        print("✅ PyTorch installed successfully!")
    else:
        print("⚠️  PyTorch installation failed, trying CPU version...")
        run_command("pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu", "PyTorch CPU version")
    
    # Install computer vision libraries
    vision_deps = [
        ("opencv-python>=4.9.0,<5.0", "OpenCV for computer vision"),
        ("pillow>=10.2.0", "PIL for image processing"),
        ("numpy>=1.26.0,<2.0", "NumPy for numerical operations"),
        ("scikit-image>=0.22.0", "Scikit-image for image processing"),
    ]
    
    print("\n👁️ Installing computer vision libraries...")
    for dep, desc in vision_deps:
        run_command(f"pip install {dep}", desc)
    
    # Install machine learning libraries
    ml_deps = [
        ("scikit-learn>=1.4.0", "Scikit-learn for ML utilities"),
    ]
    
    print("\n🤖 Installing machine learning libraries...")
    for dep, desc in ml_deps:
        run_command(f"pip install {dep}", desc)
    
    # Note about MediaPipe
    print("\n⚠️  MediaPipe is not available for Python 3.13")
    print("✅ Using OpenCV's built-in face detection instead")
    
    # Install visualization libraries
    viz_deps = [
        ("matplotlib>=3.8.0", "Matplotlib for plotting"),
        ("seaborn>=0.13.0", "Seaborn for statistical plots"),
    ]
    
    print("\n📊 Installing visualization libraries...")
    for dep, desc in viz_deps:
        run_command(f"pip install {dep}", desc)
    
    print("\n🎉 Installation complete!")
    print("\n📋 Next steps:")
    print("1. Run: python start.py")
    print("2. Or run: python app.py")
    print("3. Open your browser to: http://localhost:5000")
    
    print("\n⚠️  Important Notes for Python 3.13:")
    print("   - MediaPipe not available - using OpenCV face detection")
    print("   - Some packages may be in development for Python 3.13")
    print("   - If you encounter issues, consider using Python 3.11 or 3.12")

if __name__ == "__main__":
    main()
