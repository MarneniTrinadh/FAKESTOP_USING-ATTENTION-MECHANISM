# Troubleshooting Guide

## Common Installation Issues

### 1. TensorFlow Installation Error

**Error**: `ERROR: Could not find a version that satisfies the requirement tensorflow==2.13.0`

**Solution**:

- Use the Windows-compatible requirements: `pip install -r requirements_windows.txt`
- The system now uses PyTorch instead of TensorFlow for better compatibility
- Run `install_windows.bat` for automatic installation

### 2. PyTorch Installation Issues

**Error**: PyTorch installation fails

**Solution**:

- Try CPU-only version: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`
- Or use latest version: `pip install torch torchvision`

### 3. OpenCV Installation Issues

**Error**: OpenCV installation fails

**Solution**:

- Try: `pip install opencv-python-headless`
- Or: `pip install opencv-python`

### 4. MediaPipe Issues

**Error**: MediaPipe installation or import fails

**Solution**:

- Ensure Python 3.8+ is installed
- Try: `pip install mediapipe --upgrade`
- Check if your system supports MediaPipe

### 5. Permission Errors

**Error**: Permission denied during installation

**Solution**:

- Run as administrator (Windows)
- Use: `pip install --user package_name`
- Or create a virtual environment

## Runtime Issues

### 1. Import Errors

**Error**: Module not found

**Solution**:

- Check if all dependencies are installed: `pip list`
- Run: `python install_dependencies.py`
- Verify Python path and virtual environment

### 2. Flask Port Already in Use

**Error**: Port 5000 already in use

**Solution**:

- Change port in `app.py`: `app.run(port=5001)`
- Or kill the process using port 5000
- Use: `netstat -ano | findstr :5000` (Windows)

### 3. Model Loading Errors

**Error**: Model file not found

**Solution**:

- Check if model files exist in `models/` directory
- Run: `python train_model.py` to create models
- Or use demo mode: `python demo.py`

### 4. Memory Issues

**Error**: Out of memory

**Solution**:

- Reduce batch size in model configuration
- Use smaller image/video sizes
- Close other applications
- Check available RAM

## System Requirements

### Minimum Requirements

- Python 3.8+
- 4GB RAM
- 2GB free disk space
- Windows 10/11, Linux, or macOS

### Recommended Requirements

- Python 3.9+
- 8GB+ RAM
- 5GB+ free disk space
- GPU support (optional, for faster processing)

## Getting Help

### 1. Check Logs

- Look for error messages in terminal/console
- Check Flask debug output
- Review Python traceback

### 2. Test Components

- Run: `python test_system.py`
- Test individual modules
- Verify file permissions

### 3. Common Commands

```bash
# Check Python version
python --version

# Check installed packages
pip list

# Upgrade pip
python -m pip install --upgrade pip

# Install specific package
pip install package_name

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac
```

### 4. Alternative Solutions

- Use Docker container
- Try different Python versions
- Use conda instead of pip
- Install pre-built wheels

## Still Having Issues?

1. Check the project's GitHub issues page
2. Verify your system meets requirements
3. Try a fresh installation in a new directory
4. Use the provided installer scripts
5. Check for conflicting Python installations
