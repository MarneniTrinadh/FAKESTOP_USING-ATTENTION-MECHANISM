#!/usr/bin/env python3
"""
Demo script for Deepfake Detection System
"""

import cv2
import numpy as np
import torch
from models.deepfake_detector import create_deepfake_detector, create_skin_analyzer
from config import MODEL_CONFIG
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path

def create_demo_image():
    """Create a demo image for testing"""
    # Create a simple face-like image
    img = np.ones((256, 256, 3), dtype=np.uint8) * 200
    
    # Add some basic facial features
    # Eyes
    cv2.circle(img, (100, 100), 20, (50, 50, 50), -1)
    cv2.circle(img, (156, 100), 20, (50, 50, 50), -1)
    
    # Nose
    cv2.ellipse(img, (128, 130), (15, 25), 0, 0, 180, (100, 100, 100), -1)
    
    # Mouth
    cv2.ellipse(img, (128, 180), (30, 15), 0, 0, 180, (80, 80, 80), -1)
    
    # Add some texture
    noise = np.random.normal(0, 10, (256, 256, 3)).astype(np.uint8)
    img = cv2.add(img, noise)
    
    return img

def visualize_attention(attention_weights, title="Attention Weights"):
    """Visualize attention weights"""
    plt.figure(figsize=(10, 8))
    
    if len(attention_weights.shape) == 4:  # Spatial attention
        attention_map = attention_weights[0, 0].cpu().numpy()
        plt.imshow(attention_map, cmap='hot', interpolation='nearest')
        plt.colorbar()
        plt.title(f"{title} - Spatial")
    elif len(attention_weights.shape) == 3:  # Multi-head attention
        # Average across heads
        attention_map = attention_weights[0].mean(dim=0).cpu().numpy()
        plt.imshow(attention_map, cmap='hot', interpolation='nearest')
        plt.colorbar()
        plt.title(f"{title} - Multi-Head")
    
    plt.tight_layout()
    plt.show()

def run_demo():
    """Run the demo"""
    print("🤖 Deepfake Detection System Demo")
    print("=" * 50)
    
    # Check if CUDA is available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create demo image
    print("\n📸 Creating demo image...")
    demo_img = create_demo_image()
    
    # Save demo image
    cv2.imwrite("demo_image.jpg", demo_img)
    print("Demo image saved as 'demo_image.jpg'")
    
    # Create model
    print("\n🧠 Creating deepfake detection model...")
    model = create_deepfake_detector(
        model_type='advanced',
        input_channels=MODEL_CONFIG['input_channels'],
        num_classes=MODEL_CONFIG['num_classes'],
        attention_dim=MODEL_CONFIG['attention_dim'],
        num_heads=MODEL_CONFIG['num_heads']
    )
    model = model.to(device)
    model.eval()
    
    # Create skin analyzer
    print("🔍 Creating skin texture analyzer...")
    skin_analyzer = create_skin_analyzer(analyzer_type='advanced')
    
    # Prepare image for model
    print("\n⚙️  Preparing image for analysis...")
    img_tensor = torch.from_numpy(demo_img).float().permute(2, 0, 1).unsqueeze(0)
    img_tensor = img_tensor.to(device)
    
    # Normalize image
    img_tensor = img_tensor / 255.0
    
    # Run inference
    print("🚀 Running deepfake detection...")
    with torch.no_grad():
        outputs = model(img_tensor)
    
    # Analyze skin texture
    print("🔬 Analyzing skin texture...")
    skin_analysis = skin_analyzer.analyze_texture_advanced(demo_img)
    
    # Display results
    print("\n📊 Results:")
    print("-" * 30)
    
    # Classification results
    if isinstance(outputs, dict):
        classification = outputs['classification']
        quality = outputs['quality']
        
        # Get probabilities
        probs = torch.softmax(classification, dim=1)
        real_prob = probs[0, 0].item()
        fake_prob = probs[0, 1].item()
        
        print(f"Real Probability: {real_prob:.3f} ({real_prob*100:.1f}%)")
        print(f"Fake Probability: {fake_prob:.3f} ({fake_prob*100:.1f}%)")
        print(f"Prediction: {'REAL' if real_prob > fake_prob else 'FAKE'}")
        
        # Quality metrics
        print(f"\nQuality Assessment:")
        print(f"Skin Quality: {quality[0, 0].item():.3f}")
        print(f"Texture Consistency: {quality[0, 1].item():.3f}")
        print(f"Pore Detection: {quality[0, 2].item():.3f}")
        
        # Attention weights
        print(f"\nAttention Mechanisms:")
        print(f"Spatial Attention: {outputs['spatial_attention'].shape}")
        print(f"Channel Attention: {outputs['channel_attention'].shape}")
        print(f"Multi-Head Attention: {outputs['multi_head_attention'].shape}")
        
    else:
        # Simple output
        probs = torch.softmax(outputs, dim=1)
        real_prob = probs[0, 0].item()
        fake_prob = probs[0, 1].item()
        
        print(f"Real Probability: {real_prob:.3f} ({real_prob*100:.1f}%)")
        print(f"Fake Probability: {fake_prob:.3f} ({fake_prob*100:.1f}%)")
        print(f"Prediction: {'REAL' if real_prob > fake_prob else 'FAKE'}")
    
    # Skin analysis results
    print(f"\nSkin Texture Analysis:")
    print(f"Texture Quality: {skin_analysis['texture_quality']:.3f}")
    print(f"Texture Consistency: {skin_analysis['texture_consistency']:.3f}")
    print(f"Pore Detection: {skin_analysis['pore_detection']:.3f}")
    print(f"Gabor Variance: {skin_analysis['gabor_variance']:.2f}")
    print(f"LBP Entropy: {skin_analysis['lbp_entropy']:.2f}")
    print(f"GLCM Contrast: {skin_analysis['glcm_contrast']:.2f}")
    
    # Calculate overall quality score
    overall_quality = (skin_analysis['texture_quality'] + 
                      skin_analysis['texture_consistency'] + 
                      skin_analysis['pore_detection']) / 3
    print(f"\nOverall Quality Score: {overall_quality:.3f} ({overall_quality*100:.1f}%)")
    
    # Model information
    print(f"\n🤖 Model Information:")
    print(f"Total Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Input Size: {MODEL_CONFIG['input_size']}")
    print(f"Attention Dimension: {MODEL_CONFIG['attention_dim']}")
    print(f"Number of Heads: {MODEL_CONFIG['num_heads']}")
    
    print("\n✅ Demo completed successfully!")
    
    # Ask if user wants to visualize attention
    try:
        response = input("\nWould you like to visualize attention weights? (y/n): ").lower()
        if response == 'y' and isinstance(outputs, dict):
            print("Generating attention visualizations...")
            
            # Visualize spatial attention
            if 'spatial_attention' in outputs:
                visualize_attention(outputs['spatial_attention'], "Spatial Attention")
            
            # Visualize multi-head attention
            if 'multi_head_attention' in outputs:
                visualize_attention(outputs['multi_head_attention'], "Multi-Head Attention")
                
        print("Demo finished!")
        
    except KeyboardInterrupt:
        print("\nDemo interrupted by user.")

if __name__ == "__main__":
    run_demo()
