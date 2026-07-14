"""
Configuration file for Deepfake Detection System
"""

import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
MODELS_DIR = BASE_DIR / "models"
TEMP_DIR = BASE_DIR / "temp"

# Create directories if they don't exist
UPLOAD_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)
TEMP_DIR.mkdir(exist_ok=True)

# Flask configuration
FLASK_CONFIG = {
    'DEBUG': True,
    'HOST': '0.0.0.0',
    'PORT': 5000,
    'MAX_CONTENT_LENGTH': 100 * 1024 * 1024,  # 100MB
    'UPLOAD_FOLDER': str(UPLOAD_DIR),
    'SECRET_KEY': 'your-secret-key-here-change-in-production'
}

# Model configuration
MODEL_CONFIG = {
    'input_size': (256, 256),
    'input_channels': 3,
    'num_classes': 2,
    'attention_dim': 256,
    'num_heads': 8,
    'dropout_rate': 0.5,
    'batch_size': 32,
    'learning_rate': 0.001,
    'epochs': 100
}

# File upload configuration
UPLOAD_CONFIG = {
    'allowed_extensions': {'png', 'jpg', 'jpeg', 'mp4', 'avi', 'mov'},
    'max_file_size': 100 * 1024 * 1024,  # 100MB
    'image_formats': {'png', 'jpg', 'jpeg'},
    'video_formats': {'mp4', 'avi', 'mov'}
}

# Deepfake detection thresholds
DETECTION_THRESHOLDS = {
    'fake_probability_threshold': 0.5,
    'confidence_threshold': 0.7,
    'quality_threshold': 0.6
}

# Skin texture analysis configuration
SKIN_ANALYSIS_CONFIG = {
    'gabor_angles': [0, 45, 90, 135],
    'gabor_frequencies': [0.1, 0.3, 0.5],
    'gabor_kernel_size': 21,
    'lbp_neighborhood': 8,
    'glcm_directions': ['horizontal', 'vertical', 'diagonal']
}

# Attention mechanism configuration
ATTENTION_CONFIG = {
    'spatial_attention': True,
    'channel_attention': True,
    'multi_head_attention': True,
    'attention_heads': 8,
    'attention_dim': 256
}

# API configuration
API_CONFIG = {
    'rate_limit': '100 per minute',
    'timeout': 300,  # 5 minutes
    'cors_origins': ['http://localhost:3000', 'http://127.0.0.1:3000']
}

# Logging configuration
LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'file': BASE_DIR / 'logs' / 'deepfake_detection.log'
}

# Performance configuration
PERFORMANCE_CONFIG = {
    'enable_gpu': True,
    'num_workers': 4,
    'prefetch_factor': 2,
    'pin_memory': True
}

# Security configuration
SECURITY_CONFIG = {
    'enable_rate_limiting': True,
    'enable_file_validation': True,
    'enable_ssl': False,  # Enable in production
    'allowed_hosts': ['localhost', '127.0.0.1']
}
