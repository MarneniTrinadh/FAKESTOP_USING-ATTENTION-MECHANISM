# Deepfake Detection System with Attention Mechanism

A comprehensive web application for detecting deepfake images and videos using advanced AI techniques including attention mechanisms and skin texture analysis.

## Features

- **Deepfake Detection**: Analyze images and videos for authenticity
- **Attention Mechanism**: Advanced neural network architecture for better accuracy
- **Skin Texture Analysis**: Quality assessment based on skin texture patterns
- **Real-time Processing**: Fast analysis with progress indicators
- **Modern UI**: Beautiful, responsive web interface
- **Multi-format Support**: Images (JPG, PNG) and Videos (MP4, AVI, MOV)

## Architecture

- **Backend**: Flask API with TensorFlow/PyTorch models
- **Frontend**: React with Material-UI components
- **AI Models**: Custom attention-based deepfake detection
- **Image Processing**: OpenCV and MediaPipe for face detection
- **Quality Assessment**: Skin texture analysis algorithms

## Installation

### Windows Users (Recommended)

1. Clone the repository
2. Run the Windows installer:
   ```bash
   install_windows.bat
   ```

### Alternative Windows Installation

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements_windows.txt
   ```

### Linux/Mac Users

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Manual Installation (if above methods fail)

Run the Python installer script:

```bash
python install_dependencies.py
```

### Note

- The system uses PyTorch instead of TensorFlow for better Windows compatibility
- Some dependencies are automatically handled by the installer scripts

## Usage

### Quick Start

1. Start the system:
   ```bash
   python start.py
   ```

### Manual Start

1. Start the Flask application:

   ```bash
   python app.py
   ```

2. Open http://localhost:5000 in your browser

### Alternative Start Methods

- Run demo: `python demo.py`
- Train model: `python train_model.py`
- Test system: `python test_system.py`

## API Endpoints

- `POST /api/detect-image`: Analyze image for deepfakes
- `POST /api/detect-video`: Analyze video for deepfakes
- `GET /api/quality-metrics`: Get quality assessment metrics

## Model Architecture

The system uses a custom attention mechanism that:

- Focuses on facial regions and skin texture
- Analyzes temporal consistency in videos
- Provides confidence scores and quality metrics
- Detects artifacts and inconsistencies

## Contributing

Contributions are welcome! Please read our contributing guidelines.

## License

MIT License - see LICENSE file for details.
