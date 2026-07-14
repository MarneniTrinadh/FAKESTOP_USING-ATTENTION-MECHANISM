import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from typing import Tuple, Dict, Any

class MultiHeadAttention(nn.Module):
    """Multi-head attention mechanism for deepfake detection"""
    
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, 
                mask: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        
        batch_size = query.size(0)
        
        # Linear transformations and reshape for multi-head attention
        Q = self.w_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        context = torch.matmul(attention_weights, V)
        
        # Reshape and apply final linear transformation
        context = context.transpose(1, 2).contiguous().view(
            batch_size, -1, self.d_model
        )
        output = self.w_o(context)
        
        return output, attention_weights

class SpatialAttentionModule(nn.Module):
    """Spatial attention for focusing on important image regions"""
    
    def __init__(self, in_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 1, kernel_size=7, padding=3)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        attention_weights = self.sigmoid(self.conv1(x))
        attended_features = x * attention_weights
        return attended_features, attention_weights

class ChannelAttentionModule(nn.Module):
    """Channel attention for focusing on important feature channels"""
    
    def __init__(self, in_channels: int, reduction_ratio: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio),
            nn.ReLU(),
            nn.Linear(in_channels // reduction_ratio, in_channels)
        )
        
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, channels, _, _ = x.size()
        
        # Global average pooling
        avg_out = self.fc(self.avg_pool(x).view(batch_size, channels))
        # Global max pooling
        max_out = self.fc(self.max_pool(x).view(batch_size, channels))
        
        attention_weights = self.sigmoid(avg_out + max_out)
        attended_features = x * attention_weights.view(batch_size, channels, 1, 1)
        
        return attended_features, attention_weights

class DeepfakeDetectorAdvanced(nn.Module):
    """Advanced deepfake detection model with multiple attention mechanisms"""
    
    def __init__(self, input_channels: int = 3, num_classes: int = 2, 
                 attention_dim: int = 256, num_heads: int = 8):
        super().__init__()
        
        # Feature extraction layers
        self.conv1 = nn.Conv2d(input_channels, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.conv4 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(512)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)
        
        # Attention mechanisms
        self.spatial_attention = SpatialAttentionModule(512)
        self.channel_attention = ChannelAttentionModule(512)
        self.multi_head_attention = MultiHeadAttention(attention_dim, num_heads)
        
        # Classification layers
        self.fc1 = nn.Linear(512 * 8 * 8, attention_dim)
        self.fc2 = nn.Linear(attention_dim, 128)
        self.fc3 = nn.Linear(128, num_classes)
        
        # Quality assessment layers
        self.quality_fc1 = nn.Linear(512 * 8 * 8, 128)
        self.quality_fc2 = nn.Linear(128, 64)
        self.quality_fc3 = nn.Linear(64, 3)  # skin_quality, texture_consistency, pore_detection
        
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Feature extraction with batch normalization
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool(x)
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool(x)
        
        # Apply attention mechanisms
        spatial_attended, spatial_weights = self.spatial_attention(x)
        channel_attended, channel_weights = self.channel_attention(spatial_attended)
        
        # Prepare for multi-head attention
        batch_size, channels, height, width = channel_attended.size()
        features = channel_attended.view(batch_size, channels, height * width).transpose(1, 2)
        
        # Apply multi-head attention
        attended_features, attention_weights = self.multi_head_attention(
            features, features, features
        )
        
        # Global average pooling
        pooled_features = attended_features.mean(dim=1)
        
        # Classification branch
        x_class = self.dropout(F.relu(self.fc1(pooled_features)))
        x_class = self.dropout(F.relu(self.fc2(x_class)))
        class_output = self.fc3(x_class)
        
        # Quality assessment branch
        x_quality = self.dropout(F.relu(self.quality_fc1(pooled_features)))
        x_quality = self.dropout(F.relu(self.quality_fc2(x_quality)))
        quality_output = torch.sigmoid(self.quality_fc3(x_quality))
        
        return {
            'classification': class_output,
            'quality': quality_output,
            'spatial_attention': spatial_weights,
            'channel_attention': channel_weights,
            'multi_head_attention': attention_weights
        }

class SkinTextureAnalyzerAdvanced:
    """Advanced skin texture analysis using multiple techniques"""
    
    def __init__(self):
        self.texture_filters = self._create_texture_filters()
        
    def _create_texture_filters(self):
        """Create Gabor filters for texture analysis"""
        filters = []
        angles = [0, 45, 90, 135]
        frequencies = [0.1, 0.3, 0.5]
        
        for angle in angles:
            for freq in frequencies:
                kernel = cv2.getGaborKernel((21, 21), 8, np.radians(angle), 
                                          2*np.pi*freq, 0.5, 0, ktype=cv2.CV_32F)
                filters.append(kernel)
        
        return filters
    
    def analyze_texture_advanced(self, image: np.ndarray) -> Dict[str, float]:
        """Advanced texture analysis using multiple techniques"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
            
        # Gabor filter response
        gabor_responses = []
        for kernel in self.texture_filters:
            response = cv2.filter2D(gray, cv2.CV_8UC3, kernel)
            gabor_responses.append(np.var(response))
        
        gabor_variance = np.mean(gabor_responses)
        
        # Local Binary Pattern
        lbp = self._compute_lbp(gray)
        lbp_hist = cv2.calcHist([lbp], [0], None, [256], [0, 256])
        lbp_entropy = self._compute_entropy(lbp_hist)
        
        # Gray Level Co-occurrence Matrix
        glcm_features = self._compute_glcm_features(gray)
        
        # Normalize scores
        texture_quality = np.clip(gabor_variance / 1000, 0, 1)
        texture_consistency = np.clip(lbp_entropy / 8, 0, 1)
        pore_detection = np.clip(glcm_features['contrast'] / 100, 0, 1)
        
        return {
            'texture_quality': texture_quality,
            'texture_consistency': texture_consistency,
            'pore_detection': pore_detection,
            'gabor_variance': gabor_variance,
            'lbp_entropy': lbp_entropy,
            'glcm_contrast': glcm_features['contrast']
        }
    
    def _compute_lbp(self, image: np.ndarray) -> np.ndarray:
        """Compute Local Binary Pattern"""
        height, width = image.shape
        lbp = np.zeros((height-2, width-2), dtype=np.uint8)
        
        for i in range(1, height-1):
            for j in range(1, width-1):
                center = image[i, j]
                code = 0
                
                # 8-neighborhood
                neighbors = [
                    image[i-1, j-1], image[i-1, j], image[i-1, j+1],
                    image[i, j+1], image[i+1, j+1], image[i+1, j],
                    image[i+1, j-1], image[i, j-1]
                ]
                
                for k, neighbor in enumerate(neighbors):
                    if neighbor >= center:
                        code |= (1 << k)
                
                lbp[i-1, j-1] = code
        
        return lbp
    
    def _compute_entropy(self, histogram: np.ndarray) -> float:
        """Compute entropy from histogram"""
        histogram = histogram.flatten()
        histogram = histogram[histogram > 0]
        probabilities = histogram / np.sum(histogram)
        entropy = -np.sum(probabilities * np.log2(probabilities))
        return entropy
    
    def _compute_glcm_features(self, image: np.ndarray) -> Dict[str, float]:
        """Compute Gray Level Co-occurrence Matrix features"""
        # Simplified GLCM computation
        height, width = image.shape
        glcm = np.zeros((256, 256), dtype=np.uint32)
        
        # Horizontal co-occurrence
        for i in range(height):
            for j in range(width-1):
                glcm[image[i, j], image[i, j+1]] += 1
        
        # Normalize
        glcm = glcm.astype(np.float32) / np.sum(glcm)
        
        # Compute contrast
        contrast = 0
        for i in range(256):
            for j in range(256):
                contrast += glcm[i, j] * (i - j) ** 2
        
        return {'contrast': contrast}

# Model factory function
def create_deepfake_detector(model_type: str = 'advanced', **kwargs) -> nn.Module:
    """Create a deepfake detection model"""
    if model_type == 'advanced':
        return DeepfakeDetectorAdvanced(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

def create_skin_analyzer(analyzer_type: str = 'advanced') -> Any:
    """Create a skin texture analyzer"""
    if analyzer_type == 'advanced':
        return SkinTextureAnalyzerAdvanced()
    else:
        raise ValueError(f"Unknown analyzer type: {analyzer_type}")
