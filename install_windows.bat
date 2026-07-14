@echo off
echo ========================================
echo Deepfake Detection System - Windows Installer
echo ========================================
echo.

echo Checking Python installation...
python --version
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8+ from https://python.org
    pause
    exit /b 1
)

echo.
echo Upgrading pip...
python -m pip install --upgrade pip

echo.
echo Installing dependencies from requirements_windows.txt...
pip install -r requirements_windows.txt

if errorlevel 1 (
    echo.
    echo Some packages failed to install. Trying alternative approach...
    echo.
    echo Installing core packages individually...
    
    pip install flask==2.3.3
    pip install flask-cors==4.0.0
    pip install python-multipart==0.0.6
    pip install werkzeug==2.3.7
    
    echo Installing PyTorch...
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    
    echo Installing OpenCV...
    pip install opencv-python
    
    echo Installing other packages...
    pip install pillow numpy scikit-image scikit-learn mediapipe matplotlib seaborn
)

echo.
echo ========================================
echo Installation complete!
echo ========================================
echo.
echo To start the system:
echo 1. Run: python start.py
echo 2. Or run: python app.py
echo 3. Open browser to: http://localhost:5000
echo.
pause
