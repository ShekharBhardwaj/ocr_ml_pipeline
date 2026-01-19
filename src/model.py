"""
Neural Network Model for Character Recognition
==============================================

This module defines the CNN (Convolutional Neural Network) architecture
used for recognizing individual characters from 28x28 pixel images.

Architecture Overview:
---------------------
The model uses a standard CNN pattern:
1. Convolutional layers extract visual features (edges, curves, shapes)
2. Pooling layers reduce spatial dimensions
3. Fully connected layers classify based on extracted features

    Input (1, 28, 28)
         │
         ▼
    ┌─────────────────────────────────────┐
    │ CONV BLOCK 1                        │
    │ Conv2D(1→64) → BatchNorm → ReLU     │
    │ MaxPool(2x2)                        │
    │ Output: (64, 14, 14)                │
    └─────────────────────────────────────┘
         │
         ▼
    ┌─────────────────────────────────────┐
    │ CONV BLOCK 2                        │
    │ Conv2D(64→128) → BatchNorm → ReLU   │
    │ MaxPool(2x2)                        │
    │ Output: (128, 7, 7)                 │
    └─────────────────────────────────────┘
         │
         ▼
    ┌─────────────────────────────────────┐
    │ CONV BLOCK 3                        │
    │ Conv2D(128→256) → BatchNorm → ReLU  │
    │ MaxPool(2x2)                        │
    │ Output: (256, 3, 3)                 │
    └─────────────────────────────────────┘
         │
         ▼
    ┌─────────────────────────────────────┐
    │ CLASSIFIER                          │
    │ Flatten → FC(2304→512)              │
    │ BatchNorm → ReLU → Dropout(0.5)     │
    │ FC(512→num_classes)                 │
    └─────────────────────────────────────┘
         │
         ▼
    Output: (num_classes,) logits

Usage:
------
    from src.model import FullOCR
    
    # Create model
    model = FullOCR(num_classes=47)
    
    # Forward pass
    images = torch.randn(32, 1, 28, 28)  # Batch of 32 images
    outputs = model(images)  # Shape: (32, 47)
    
    # Get predictions
    predictions = outputs.argmax(dim=1)  # Shape: (32,)
"""

import torch
import torch.nn as nn


class FullOCR(nn.Module):
    """
    Convolutional Neural Network for Optical Character Recognition.
    
    This model is designed to recognize single characters from 28x28 grayscale
    images. It was trained on the EMNIST dataset and can recognize:
    - Digits: 0-9
    - Uppercase letters: A-Z
    - Lowercase letters: a-z (with some merged with uppercase)
    
    The architecture uses:
    - 3 convolutional blocks for feature extraction
    - Batch normalization for training stability
    - Dropout for regularization (prevents overfitting)
    - 2 fully connected layers for classification
    
    Parameters:
    -----------
    num_classes : int, default=47
        Number of character classes to predict.
        - 47 for EMNIST 'balanced' split (merges confusable characters)
        - 62 for EMNIST 'byclass' split (all characters separate)
    
    Attributes:
    -----------
    conv1, conv2, conv3 : nn.Conv2d
        Convolutional layers that extract visual features
    bn1, bn2, bn3, bn4 : nn.BatchNorm2d/1d
        Batch normalization layers for stable training
    pool1, pool2, pool3 : nn.MaxPool2d
        Pooling layers that reduce spatial dimensions
    fc1, fc2 : nn.Linear
        Fully connected layers for classification
    dropout : nn.Dropout
        Dropout layer to prevent overfitting
    relu : nn.ReLU
        Activation function (introduces non-linearity)
    
    Example:
    --------
    >>> model = FullOCR(num_classes=47)
    >>> image = torch.randn(1, 1, 28, 28)  # Single 28x28 grayscale image
    >>> output = model(image)
    >>> predicted_class = output.argmax(dim=1).item()
    >>> print(f"Predicted class index: {predicted_class}")
    """
    
    def __init__(self, num_classes: int = 47):
        """
        Initialize the OCR model.
        
        Args:
            num_classes: Number of output classes (characters to recognize)
        """
        super().__init__()
        
        # Store configuration
        self.num_classes = num_classes
        
        # =====================================================================
        # CONVOLUTIONAL BLOCK 1: Basic Feature Detection
        # =====================================================================
        # Input shape:  (batch, 1, 28, 28)   - grayscale images
        # Output shape: (batch, 64, 14, 14)  - 64 feature maps, halved size
        #
        # This block learns to detect basic visual features like:
        # - Horizontal and vertical edges
        # - Corners and curves
        # - Simple patterns
        # =====================================================================
        
        # Conv2d: Applies 64 different 3x3 filters to the image
        # - in_channels=1: grayscale input (1 channel)
        # - out_channels=64: produces 64 feature maps
        # - kernel_size=3: each filter is 3x3 pixels
        # - padding=1: adds 1 pixel border to maintain size (28→28)
        self.conv1 = nn.Conv2d(
            in_channels=1, 
            out_channels=64, 
            kernel_size=3, 
            padding=1
        )
        
        # BatchNorm2d: Normalizes the outputs of conv1
        # - Keeps activations in a reasonable range
        # - Allows higher learning rates
        # - Acts as slight regularization
        self.bn1 = nn.BatchNorm2d(64)
        
        # MaxPool2d: Reduces spatial dimensions by taking max in 2x2 regions
        # - Provides translation invariance (character can shift slightly)
        # - Reduces computation for subsequent layers
        # - 28x28 → 14x14
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # =====================================================================
        # CONVOLUTIONAL BLOCK 2: Complex Feature Detection
        # =====================================================================
        # Input shape:  (batch, 64, 14, 14)
        # Output shape: (batch, 128, 7, 7)
        #
        # This block combines basic features to detect more complex patterns:
        # - Loops (like in 'e', 'o', '0', '8')
        # - Intersections (like in 'x', 't', '+')
        # - Character-specific shapes
        # =====================================================================
        
        self.conv2 = nn.Conv2d(
            in_channels=64,   # Takes 64 feature maps from block 1
            out_channels=128, # Produces 128 feature maps
            kernel_size=3, 
            padding=1
        )
        self.bn2 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # 14x14 → 7x7
        
        # =====================================================================
        # CONVOLUTIONAL BLOCK 3: High-Level Feature Detection
        # =====================================================================
        # Input shape:  (batch, 128, 7, 7)
        # Output shape: (batch, 256, 3, 3)
        #
        # This block captures the highest-level features:
        # - Overall character structure
        # - Distinguishing characteristics between similar characters
        # - Abstract representations useful for classification
        # =====================================================================
        
        self.conv3 = nn.Conv2d(
            in_channels=128,
            out_channels=256, # Even more feature maps for fine distinctions
            kernel_size=3, 
            padding=1
        )
        self.bn3 = nn.BatchNorm2d(256)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)  # 7x7 → 3x3
        
        # =====================================================================
        # FULLY CONNECTED CLASSIFIER
        # =====================================================================
        # After conv blocks: (batch, 256, 3, 3) = 2304 features per image
        # These layers combine all features to make final prediction
        # =====================================================================
        
        # Calculate input size for first FC layer
        # After pool3: 256 channels × 3 height × 3 width = 2304
        self._fc_input_size = 256 * 3 * 3  # 2304
        
        # FC1: Compresses 2304 features to 512
        # This forces the network to learn compact representations
        self.fc1 = nn.Linear(self._fc_input_size, 512)
        
        # BatchNorm for FC layer (1d because input is 1-dimensional per sample)
        self.bn4 = nn.BatchNorm1d(512)
        
        # Dropout: Randomly sets 50% of neurons to zero during training
        # - Prevents overfitting (network can't rely on specific neurons)
        # - Creates an implicit ensemble of networks
        # - Only active during training, disabled during inference
        self.dropout = nn.Dropout(p=0.5)
        
        # FC2: Final classification layer
        # Maps 512 features to num_classes outputs (one per character)
        self.fc2 = nn.Linear(512, num_classes)
        
        # =====================================================================
        # ACTIVATION FUNCTION
        # =====================================================================
        # ReLU (Rectified Linear Unit): f(x) = max(0, x)
        # - Introduces non-linearity (essential for learning complex patterns)
        # - Computationally efficient
        # - Helps avoid vanishing gradient problem
        # =====================================================================
        
        self.relu = nn.ReLU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: Process input images through the network.
        
        This method defines how data flows through the network layers.
        PyTorch automatically handles the backward pass (gradient computation)
        based on this forward definition.
        
        Args:
            x: Input tensor of shape (batch_size, 1, 28, 28)
               - batch_size: number of images in the batch
               - 1: single channel (grayscale)
               - 28, 28: height and width in pixels
        
        Returns:
            Tensor of shape (batch_size, num_classes)
            - Raw logits (unnormalized scores) for each class
            - Apply softmax to get probabilities: probs = softmax(output, dim=1)
        
        Note:
            The output is NOT passed through softmax here because:
            1. CrossEntropyLoss expects raw logits (it applies softmax internally)
            2. For inference, you can apply softmax separately if needed
        """
        
        # =====================================================================
        # CONVOLUTIONAL FEATURE EXTRACTION
        # =====================================================================
        
        # Block 1: (batch, 1, 28, 28) → (batch, 64, 14, 14)
        x = self.conv1(x)      # Apply 64 filters: (1, 28, 28) → (64, 28, 28)
        x = self.bn1(x)        # Normalize activations
        x = self.relu(x)       # Apply non-linearity: negative values → 0
        x = self.pool1(x)      # Downsample: (64, 28, 28) → (64, 14, 14)
        
        # Block 2: (batch, 64, 14, 14) → (batch, 128, 7, 7)
        x = self.conv2(x)      # More complex features
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool2(x)      # (128, 14, 14) → (128, 7, 7)
        
        # Block 3: (batch, 128, 7, 7) → (batch, 256, 3, 3)
        x = self.conv3(x)      # Highest-level features
        x = self.bn3(x)
        x = self.relu(x)
        x = self.pool3(x)      # (256, 7, 7) → (256, 3, 3)
        
        # =====================================================================
        # FLATTEN AND CLASSIFY
        # =====================================================================
        
        # Flatten: (batch, 256, 3, 3) → (batch, 2304)
        # Converts 3D feature maps to 1D vector for fully connected layers
        # -1 means "infer this dimension" = batch_size
        x = x.view(-1, self._fc_input_size)
        
        # FC Block: (batch, 2304) → (batch, 512) → (batch, num_classes)
        x = self.fc1(x)        # Compress to 512 features
        x = self.bn4(x)        # Normalize
        x = self.relu(x)       # Non-linearity
        x = self.dropout(x)    # Regularization (only during training)
        x = self.fc2(x)        # Final classification: 512 → num_classes
        
        return x
    
    def predict(self, x: torch.Tensor) -> tuple:
        """
        Convenience method for inference: returns class and confidence.
        
        Args:
            x: Input tensor of shape (batch_size, 1, 28, 28)
        
        Returns:
            Tuple of (predicted_classes, confidences)
            - predicted_classes: Tensor of shape (batch_size,) with class indices
            - confidences: Tensor of shape (batch_size,) with confidence percentages
        
        Example:
            >>> model.eval()  # Set to evaluation mode
            >>> with torch.no_grad():
            ...     classes, confidences = model.predict(images)
            >>> print(f"Class: {classes[0]}, Confidence: {confidences[0]:.1f}%")
        """
        # Get raw outputs
        outputs = self.forward(x)
        
        # Convert to probabilities with softmax
        # dim=1 means apply softmax across classes (not across batch)
        probabilities = torch.softmax(outputs, dim=1)
        
        # Get the highest probability class and its confidence
        confidences, predicted_classes = torch.max(probabilities, dim=1)
        
        # Convert confidence to percentage
        confidences = confidences * 100
        
        return predicted_classes, confidences
    
    def count_parameters(self) -> int:
        """
        Count total number of trainable parameters in the model.
        
        Returns:
            Integer count of parameters
        
        Example:
            >>> model = FullOCR(num_classes=47)
            >>> print(f"Parameters: {model.count_parameters():,}")
            Parameters: 1,351,343
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def create_model(num_classes: int = 47, device: str = None) -> FullOCR:
    """
    Factory function to create and initialize an OCR model.
    
    Args:
        num_classes: Number of character classes
        device: Device to place model on ('cpu', 'cuda', 'mps', or None for auto)
    
    Returns:
        Initialized FullOCR model on specified device
    
    Example:
        >>> model = create_model(num_classes=47, device='mps')
        >>> print(f"Model on: {next(model.parameters()).device}")
    """
    # Auto-detect device if not specified
    if device is None:
        if torch.backends.mps.is_available():
            device = 'mps'
        elif torch.cuda.is_available():
            device = 'cuda'
        else:
            device = 'cpu'
    
    # Create and move model to device
    model = FullOCR(num_classes=num_classes)
    model = model.to(device)
    
    return model


def load_model(model_path: str, classes_path: str, device: str = None) -> tuple:
    """
    Load a trained model from disk.
    
    Args:
        model_path: Path to the .pth file with model weights
        classes_path: Path to the .txt file with class names
        device: Device to load model onto (None for auto-detect)
    
    Returns:
        Tuple of (model, classes_list)
        - model: Loaded FullOCR model in eval mode
        - classes_list: List of class names (e.g., ['0', '1', ..., 'A', 'B', ...])
    
    Example:
        >>> model, classes = load_model('models/ocr.pth', 'models/classes.txt')
        >>> print(f"Loaded model with {len(classes)} classes")
    """
    # Auto-detect device
    if device is None:
        if torch.backends.mps.is_available():
            device = 'mps'
        elif torch.cuda.is_available():
            device = 'cuda'
        else:
            device = 'cpu'
    
    # Load class names
    with open(classes_path, 'r') as f:
        classes = [line.strip() for line in f.readlines()]
    
    # Create model with correct number of classes
    model = FullOCR(num_classes=len(classes))
    
    # Load trained weights
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    
    # Move to device and set to evaluation mode
    model = model.to(device)
    model.eval()
    
    return model, classes


# =============================================================================
# MODULE TEST
# =============================================================================

if __name__ == '__main__':
    """Test the model when running this file directly."""
    
    print("=" * 60)
    print("Testing FullOCR Model")
    print("=" * 60)
    
    # Create model
    model = FullOCR(num_classes=47)
    print(f"\n✓ Model created successfully")
    print(f"  Parameters: {model.count_parameters():,}")
    
    # Test forward pass
    dummy_input = torch.randn(4, 1, 28, 28)  # Batch of 4 images
    output = model(dummy_input)
    print(f"\n✓ Forward pass successful")
    print(f"  Input shape:  {dummy_input.shape}")
    print(f"  Output shape: {output.shape}")
    
    # Test predict method
    model.eval()
    with torch.no_grad():
        classes, confidences = model.predict(dummy_input)
    print(f"\n✓ Predict method successful")
    print(f"  Predicted classes: {classes.tolist()}")
    print(f"  Confidences: {[f'{c:.1f}%' for c in confidences.tolist()]}")
    
    print("\n" + "=" * 60)
    print("All tests passed! ✓")
    print("=" * 60)
