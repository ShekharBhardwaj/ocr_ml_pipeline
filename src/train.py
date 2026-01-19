"""
Model Training Script
=====================

This script trains the character recognition model on the EMNIST dataset.

EMNIST (Extended MNIST) contains handwritten characters:
- Balanced split: 47 classes (merges confusable characters)
- ByClass split: 62 classes (all characters separate)

Usage:
------
    # Train with default settings
    python -m src.train
    
    # Train with custom settings
    python -m src.train --epochs 30 --batch-size 256 --split balanced

The trained model is saved to models/balanced_ocr_model.pth
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.optim.lr_scheduler import ReduceLROnPlateau

from src.model import FullOCR
from src.utils import get_device, ensure_dir


def get_transforms():
    """
    Get data transforms for training and testing.
    
    Training uses augmentation to improve generalization:
    - Random rotation (±10°)
    - Random translation (±10%)
    
    Testing uses no augmentation for consistent evaluation.
    
    Returns:
        Tuple of (train_transform, test_transform)
    """
    train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.RandomRotation(degrees=10),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    ])
    
    test_transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    return train_transform, test_transform


def load_data(
    split: str = 'balanced',
    batch_size: int = 256,
    data_dir: str = './data'
) -> tuple:
    """
    Load EMNIST dataset.
    
    Args:
        split: EMNIST split ('balanced' or 'byclass')
        batch_size: Training batch size
        data_dir: Directory for downloaded data
    
    Returns:
        Tuple of (train_loader, test_loader, num_classes, class_names)
    """
    train_transform, test_transform = get_transforms()
    
    # Download and load datasets
    train_dataset = datasets.EMNIST(
        root=data_dir,
        split=split,
        train=True,
        download=True,
        transform=train_transform
    )
    
    test_dataset = datasets.EMNIST(
        root=data_dir,
        split=split,
        train=False,
        download=True,
        transform=test_transform
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Mac compatibility
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    num_classes = len(train_dataset.classes)
    class_names = train_dataset.classes
    
    return train_loader, test_loader, num_classes, class_names


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int,
    total_epochs: int
) -> tuple:
    """
    Train for one epoch.
    
    Args:
        model: The neural network
        train_loader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Computation device
        epoch: Current epoch number
        total_epochs: Total number of epochs
    
    Returns:
        Tuple of (average_loss, accuracy_percentage)
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    for batch_idx, (images, labels) in enumerate(train_loader):
        # Move to device
        images = images.to(device)
        labels = labels.to(device)
        
        # EMNIST images need to be transposed
        images = images.transpose(2, 3)
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Track statistics
        total_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # Print progress
        if (batch_idx + 1) % 50 == 0:
            acc = 100 * correct / total
            print(f"  Epoch {epoch+1} | Batch {batch_idx+1}/{len(train_loader)} | Acc: {acc:.2f}%")
    
    avg_loss = total_loss / len(train_loader)
    accuracy = 100 * correct / total
    
    return avg_loss, accuracy


def evaluate(
    model: nn.Module,
    test_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> tuple:
    """
    Evaluate model on test set.
    
    Args:
        model: The neural network
        test_loader: Test data loader
        criterion: Loss function
        device: Computation device
    
    Returns:
        Tuple of (average_loss, accuracy_percentage)
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            # EMNIST transpose
            images = images.transpose(2, 3)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    avg_loss = total_loss / len(test_loader)
    accuracy = 100 * correct / total
    
    return avg_loss, accuracy


def train(
    epochs: int = 20,
    batch_size: int = 256,
    learning_rate: float = 0.001,
    split: str = 'balanced',
    output_dir: str = 'models',
    min_accuracy_to_save: float = 89.0,
    early_stop_patience: int = 4
) -> dict:
    """
    Train the OCR model.
    
    Args:
        epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Initial learning rate
        split: EMNIST split ('balanced' or 'byclass')
        output_dir: Directory to save model
        min_accuracy_to_save: Minimum accuracy to save model
        early_stop_patience: Epochs to wait before early stopping
    
    Returns:
        Dictionary with training results
    """
    # Setup
    device = get_device()
    ensure_dir(output_dir)
    
    print("=" * 60)
    print("OCR Model Training")
    print("=" * 60)
    print(f"\nDevice: {device}")
    print(f"Split: {split}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {learning_rate}")
    
    # Load data
    print("\nLoading dataset...")
    train_loader, test_loader, num_classes, class_names = load_data(
        split=split,
        batch_size=batch_size
    )
    print(f"Training samples: {len(train_loader.dataset):,}")
    print(f"Test samples: {len(test_loader.dataset):,}")
    print(f"Classes: {num_classes}")
    
    # Create model
    print("\nCreating model...")
    model = FullOCR(num_classes=num_classes).to(device)
    print(f"Parameters: {model.count_parameters():,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    
    # Training state
    best_val_loss = float('inf')
    best_model_state = None
    strikes = 0
    best_accuracy = 0.0
    
    # Training loop
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60 + "\n")
    
    for epoch in range(epochs):
        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, epochs
        )
        
        # Evaluate
        val_loss, val_acc = evaluate(model, test_loader, criterion, device)
        
        # Update scheduler
        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_loss)
        
        # Check for improvement
        if val_loss < best_val_loss and val_acc > min_accuracy_to_save:
            best_val_loss = val_loss
            best_accuracy = val_acc
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            strikes = 0
            status = "✓ Saved"
        elif val_acc <= min_accuracy_to_save:
            status = "⏳ Warmup"
        else:
            strikes += 1
            status = f"✗ Strike {strikes}/{early_stop_patience}"
        
        # Print epoch summary
        print(f"\nEpoch {epoch+1:2d}/{epochs}: "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, "
              f"Val Acc: {val_acc:.2f}%, LR: {current_lr:.6f} {status}\n")
        
        # Early stopping
        if strikes >= early_stop_patience:
            print(f"Early stopping at epoch {epoch+1}!")
            break
    
    # Save model
    print("=" * 60)
    
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        model_path = os.path.join(output_dir, f'{split}_ocr_model.pth')
        torch.save(model.cpu().state_dict(), model_path)
        print(f"Model saved to: {model_path}")
        
        # Save class names
        classes_path = os.path.join(output_dir, f'{split}_ocr_classes.txt')
        with open(classes_path, 'w') as f:
            for cls in class_names:
                f.write(cls + '\n')
        print(f"Classes saved to: {classes_path}")
    else:
        print("⚠️  No model saved (didn't reach minimum accuracy)")
        model_path = None
        classes_path = None
    
    print("=" * 60)
    print("Training complete!")
    print("=" * 60)
    
    return {
        'best_accuracy': best_accuracy,
        'model_path': model_path,
        'classes_path': classes_path,
        'num_classes': num_classes
    }


def main():
    """Command line interface for training."""
    parser = argparse.ArgumentParser(
        description='Train OCR model on EMNIST dataset'
    )
    
    parser.add_argument(
        '--epochs', '-e',
        type=int,
        default=20,
        help='Number of training epochs (default: 20)'
    )
    
    parser.add_argument(
        '--batch-size', '-b',
        type=int,
        default=256,
        help='Batch size (default: 256)'
    )
    
    parser.add_argument(
        '--learning-rate', '-lr',
        type=float,
        default=0.001,
        help='Learning rate (default: 0.001)'
    )
    
    parser.add_argument(
        '--split', '-s',
        choices=['balanced', 'byclass'],
        default='balanced',
        help='EMNIST split (default: balanced)'
    )
    
    parser.add_argument(
        '--output', '-o',
        default='models',
        help='Output directory (default: models)'
    )
    
    parser.add_argument(
        '--min-accuracy',
        type=float,
        default=89.0,
        help='Minimum accuracy to save model (default: 89.0)'
    )
    
    args = parser.parse_args()
    
    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        split=args.split,
        output_dir=args.output,
        min_accuracy_to_save=args.min_accuracy
    )


if __name__ == '__main__':
    main()
