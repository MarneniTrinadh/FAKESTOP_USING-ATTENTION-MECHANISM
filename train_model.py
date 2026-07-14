#!/usr/bin/env python3
"""
Training script for Deepfake Detection Model with Attention Mechanisms
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
import numpy as np
import cv2
import os
import json
from pathlib import Path
from typing import Tuple, List, Dict, Any
import logging
from datetime import datetime

# Import our custom models
from models.deepfake_detector import create_deepfake_detector, create_skin_analyzer
from config import MODEL_CONFIG, PERFORMANCE_CONFIG

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class DeepfakeDataset(Dataset):
    """Custom dataset for deepfake detection training"""
    
    def __init__(self, data_dir: str, transform=None, is_training: bool = True):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.is_training = is_training
        
        # Expected directory structure:
        # data_dir/
        #   ├── real/
        #   │   ├── image1.jpg
        #   │   ├── image2.jpg
        #   └── fake/
        #       ├── fake1.jpg
        #       ├── fake2.jpg
        
        self.samples = []
        self._load_samples()
        
    def _load_samples(self):
        """Load all image samples with their labels"""
        real_dir = self.data_dir / "real"
        fake_dir = self.data_dir / "fake"
        
        # Load real images (label 0)
        if real_dir.exists():
            for img_path in real_dir.glob("*.jpg"):
                self.samples.append((str(img_path), 0))
            for img_path in real_dir.glob("*.png"):
                self.samples.append((str(img_path), 0))
        
        # Load fake images (label 1)
        if fake_dir.exists():
            for img_path in fake_dir.glob("*.jpg"):
                self.samples.append((str(img_path), 1))
            for img_path in fake_dir.glob("*.png"):
                self.samples.append((str(img_path), 1))
        
        logger.info(f"Loaded {len(self.samples)} samples: "
                   f"{sum(1 for _, label in self.samples if label == 0)} real, "
                   f"{sum(1 for _, label in self.samples if label == 1)} fake")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # Load and preprocess image
        image = cv2.imread(img_path)
        if image is None:
            raise ValueError(f"Could not load image: {img_path}")
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply transformations
        if self.transform:
            image = self.transform(image)
        
        return image, label

def create_transforms(input_size: Tuple[int, int] = (256, 256), is_training: bool = True):
    """Create image transformations"""
    if is_training:
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(input_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

def train_epoch(model: nn.Module, dataloader: DataLoader, criterion: nn.Module, 
                optimizer: optim.Optimizer, device: torch.device) -> Tuple[float, float]:
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for batch_idx, (images, labels) in enumerate(dataloader):
        images, labels = images.to(device), labels.to(device)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(images)
        if isinstance(outputs, dict):
            classification_output = outputs['classification']
        else:
            classification_output = outputs
        
        # Calculate loss
        loss = criterion(classification_output, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = torch.max(classification_output.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        if batch_idx % 10 == 0:
            logger.info(f"Batch {batch_idx}/{len(dataloader)}, "
                       f"Loss: {loss.item():.4f}, "
                       f"Acc: {100 * correct / total:.2f}%")
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc

def validate_epoch(model: nn.Module, dataloader: DataLoader, criterion: nn.Module, 
                  device: torch.device) -> Tuple[float, float]:
    """Validate for one epoch"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            
            # Forward pass
            outputs = model(images)
            if isinstance(outputs, dict):
                classification_output = outputs['classification']
            else:
                classification_output = outputs
            
            # Calculate loss
            loss = criterion(classification_output, labels)
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(classification_output.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc

def save_checkpoint(model: nn.Module, optimizer: optim.Optimizer, epoch: int, 
                   loss: float, acc: float, save_path: str):
    """Save model checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'acc': acc,
        'config': MODEL_CONFIG
    }
    
    torch.save(checkpoint, save_path)
    logger.info(f"Checkpoint saved to {save_path}")

def load_checkpoint(model: nn.Module, optimizer: optim.Optimizer, checkpoint_path: str):
    """Load model checkpoint"""
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        logger.info(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
        return start_epoch
    return 0

def main():
    """Main training function"""
    logger.info("Starting Deepfake Detection Model Training")
    
    # Check for GPU availability
    device = torch.device('cuda' if torch.cuda.is_available() and PERFORMANCE_CONFIG['enable_gpu'] else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Create model
    model = create_deepfake_detector(
        model_type='advanced',
        input_channels=MODEL_CONFIG['input_channels'],
        num_classes=MODEL_CONFIG['num_classes'],
        attention_dim=MODEL_CONFIG['attention_dim'],
        num_heads=MODEL_CONFIG['num_heads']
    )
    model = model.to(device)
    
    # Print model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    
    # Create datasets
    data_dir = "data"  # Change this to your data directory
    if not os.path.exists(data_dir):
        logger.error(f"Data directory {data_dir} does not exist!")
        logger.info("Please create the following structure:")
        logger.info(f"{data_dir}/")
        logger.info(f"{data_dir}/real/  # Put real images here")
        logger.info(f"{data_dir}/fake/  # Put fake images here")
        return
    
    # Create transforms
    train_transform = create_transforms(MODEL_CONFIG['input_size'], is_training=True)
    val_transform = create_transforms(MODEL_CONFIG['input_size'], is_training=False)
    
    # Create datasets
    train_dataset = DeepfakeDataset(data_dir, transform=train_transform, is_training=True)
    val_dataset = DeepfakeDataset(data_dir, transform=val_transform, is_training=False)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=MODEL_CONFIG['batch_size'], 
        shuffle=True,
        num_workers=PERFORMANCE_CONFIG['num_workers'],
        pin_memory=PERFORMANCE_CONFIG['pin_memory']
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=MODEL_CONFIG['batch_size'], 
        shuffle=False,
        num_workers=PERFORMANCE_CONFIG['num_workers'],
        pin_memory=PERFORMANCE_CONFIG['pin_memory']
    )
    
    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=MODEL_CONFIG['learning_rate'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5)
    
    # Load checkpoint if exists
    checkpoint_path = "checkpoints/deepfake_detector.pth"
    os.makedirs("checkpoints", exist_ok=True)
    start_epoch = load_checkpoint(model, optimizer, checkpoint_path)
    
    # Training loop
    best_val_acc = 0.0
    
    for epoch in range(start_epoch, MODEL_CONFIG['epochs']):
        logger.info(f"\nEpoch {epoch+1}/{MODEL_CONFIG['epochs']}")
        logger.info("-" * 50)
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate
        val_loss, val_acc = validate_epoch(model, val_loader, criterion, device)
        
        # Update learning rate
        scheduler.step(val_loss)
        
        # Log results
        logger.info(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        logger.info(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        logger.info(f"Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(
                model, optimizer, epoch, val_loss, val_acc,
                "checkpoints/best_deepfake_detector.pth"
            )
            logger.info(f"New best model saved with validation accuracy: {val_acc:.2f}%")
        
        # Save regular checkpoint
        if (epoch + 1) % 10 == 0:
            save_checkpoint(
                model, optimizer, epoch, val_loss, val_acc, checkpoint_path
            )
    
    logger.info("Training completed!")
    logger.info(f"Best validation accuracy: {best_val_acc:.2f}%")

if __name__ == "__main__":
    main()
