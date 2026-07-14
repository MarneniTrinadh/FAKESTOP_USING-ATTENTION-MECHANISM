#!/usr/bin/env python3
"""
Startup script for Deepfake Detection System
"""

import os
import sys
import subprocess
import time
from pathlib import Path

def check_dependencies():
    """Check if required dependencies are installed (Python 3.13 compatible)"""
    print("🔍 Checking dependencies...")
    
    # Core packages that are required
    required_packages = [
        ('torch', 'torch'),
        ('torchvision', 'torchvision'),
        ('opencv-python', 'cv2'), 
        ('numpy', 'numpy'),
        ('pillow', 'PIL'),
        ('flask', 'flask'),
        ('flask-cors', 'flask_cors')
    ]
    
    # Optional packages that may not be available on Python 3.13
    optional_packages = [
        ('mediapipe', 'mediapipe'),
        ('tensorflow', 'tensorflow')
    ]
    
    missing_required = []
    missing_optional = []
    
    # Check required packages
    for package_name, import_name in required_packages:
        try:
            __import__(import_name)
            print(f"✅ {package_name}")
        except ImportError:
            missing_required.append(package_name)
            print(f"❌ {package_name} - Missing (Required)")
    
    # Check optional packages
    for package_name, import_name in optional_packages:
        try:
            __import__(import_name)
            print(f"✅ {package_name}")
        except ImportError:
            missing_optional.append(package_name)
            print(f"⚠️  {package_name} - Not available for Python 3.13 (Optional)")
    
    if missing_required:
        print(f"\n❌ Missing required packages: {', '.join(missing_required)}")
        print("Please install them using: pip install -r requirements_python313.txt")
        return False
    
    if missing_optional:
        print(f"\n⚠️  Note: {', '.join(missing_optional)} not available for Python 3.13")
        print("✅ Using OpenCV alternatives instead")
    
    print("✅ All required dependencies are installed!")
    return True

def create_directories():
    """Create necessary directories"""
    print("\n📁 Creating directories...")
    
    directories = [
        'uploads',
        'models',
        'temp',
        'checkpoints',
        'logs',
        'data/real',
        'data/fake'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created: {directory}")

def check_models():
    """Check if models exist or need to be created"""
    print("\n🤖 Checking models...")
    
    model_files = [
        'checkpoints/deepfake_detector.pth',
        'checkpoints/best_deepfake_detector.pth'
    ]
    
    for model_file in model_files:
        if os.path.exists(model_file):
            print(f"✅ Found: {model_file}")
        else:
            print(f"⚠️  Missing: {model_file} (will be created during training)")

def start_flask_app():
    """Start the Flask application"""
    print("\n🚀 Starting Flask application...")
    
    try:
        # Start the Flask app
        subprocess.run([sys.executable, 'app.py'], check=True)
    except KeyboardInterrupt:
        print("\n🛑 Flask application stopped by user")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error starting Flask app: {e}")
        return False
    
    return True

def run_demo():
    """Run the demo script"""
    print("\n🎮 Running demo...")
    
    try:
        subprocess.run([sys.executable, 'demo.py'], check=True)
    except subprocess.CalledProcessError as e:
        print(f"❌ Error running demo: {e}")
        return False
    
    return True

def show_menu():
    """Show the main menu"""
    print("\n" + "="*50)
    print("🤖 Deepfake Detection System")
    print("="*50)
    print("1. Start Web Application")
    print("2. Run Demo")
    print("3. Train Model")
    print("4. Check System Status")
    print("5. Exit")
    print("="*50)

def main():
    """Main function"""
    print("🤖 Deepfake Detection System Startup")
    print("="*50)
    
    # Check dependencies
    if not check_dependencies():
        print("\n❌ Please install missing dependencies first.")
        print("💡 Try: pip install -r requirements_python313.txt")
        print("💡 Or run: python install_python313.py")
        return
    
    # Create directories
    create_directories()
    
    # Check models
    check_models()
    
    while True:
        show_menu()
        
        try:
            choice = input("\nSelect an option (1-5): ").strip()
            
            if choice == '1':
                print("\n🌐 Starting web application...")
                print("The application will be available at: http://localhost:5000")
                print("Press Ctrl+C to stop the application")
                start_flask_app()
                
            elif choice == '2':
                print("\n🎮 Starting demo...")
                run_demo()
                
            elif choice == '3':
                print("\n🏋️  Starting model training...")
                print("Note: You need training data in the 'data/' directory")
                print("Structure: data/real/ and data/fake/")
                
                if not os.path.exists('data/real') or not os.path.exists('data/fake'):
                    print("⚠️  Training data directories not found!")
                    print("Please create data/real/ and data/fake/ directories with images")
                    continue
                
                try:
                    subprocess.run([sys.executable, 'train_model.py'], check=True)
                except subprocess.CalledProcessError as e:
                    print(f"❌ Error during training: {e}")
                
            elif choice == '4':
                print("\n📊 System Status:")
                print(f"Python version: {sys.version}")
                
                # Check Python version compatibility
                if sys.version_info >= (3, 13):
                    print("🐍 Python 3.13+ detected - using OpenCV alternatives")
                    print("⚠️  MediaPipe not available - using OpenCV face detection")
                elif sys.version_info >= (3, 8):
                    print("🐍 Python 3.8+ detected - full feature support")
                else:
                    print("❌ Python 3.8+ required")
                
                print(f"Working directory: {os.getcwd()}")
                print(f"Uploads directory: {os.path.exists('uploads')}")
                print(f"Models directory: {os.path.exists('models')}")
                print(f"Checkpoints directory: {os.path.exists('checkpoints')}")
                
                # Check for training data
                if os.path.exists('data/real') and os.path.exists('data/fake'):
                    real_count = len(list(Path('data/real').glob('*')))
                    fake_count = len(list(Path('data/fake').glob('*')))
                    print(f"Training data: {real_count} real, {fake_count} fake images")
                else:
                    print("Training data: Not found")
                
            elif choice == '5':
                print("\n👋 Goodbye!")
                break
                
            else:
                print("❌ Invalid choice. Please select 1-5.")
                
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
