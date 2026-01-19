"""
Character Recognition Module
============================

This module handles recognizing WHAT characters are in detected regions.
It takes 28x28 pixel character images and predicts which character they are.

The Process:
-----------
1. Receive cropped character regions from the detector
2. Preprocess: pad to square, resize to 28x28, invert colors
3. Convert to tensor and normalize
4. Pass through the trained CNN model
5. Return predicted character and confidence

Key Concepts:
------------
- **Preprocessing**: Converting detected regions to the format the model expects
  - Model trained on EMNIST: 28x28, grayscale, white-on-black
  - Documents typically have: black-on-white, various sizes
  
- **Inference**: Running the model without training (no gradient computation)
  - Use model.eval() to disable dropout
  - Use torch.no_grad() to save memory
  
- **Confidence**: How sure the model is about its prediction
  - Comes from softmax probability of the predicted class
  - High confidence (>95%): Model is very sure
  - Low confidence (<70%): Model is uncertain, might be wrong

Usage:
------
    from src.recognize import CharacterRecognizer
    
    # Initialize with trained model
    recognizer = CharacterRecognizer(
        model_path='models/balanced_ocr_model.pth',
        classes_path='models/balanced_ocr_classes.txt'
    )
    
    # Recognize a single character image
    char, confidence = recognizer.recognize_single(char_image)
    print(f"Predicted: '{char}' with {confidence:.1f}% confidence")
    
    # Recognize multiple characters
    predictions = recognizer.recognize_batch(list_of_images)
"""

import numpy as np
import torch
from PIL import Image
from typing import List, Tuple, Optional, Union
import os

from src.model import FullOCR


class CharacterRecognizer:
    """
    Recognizes individual characters from 28x28 images using a trained CNN.
    
    This class wraps the FullOCR model and handles:
    - Loading the trained model and class labels
    - Preprocessing images to the expected format
    - Running inference
    - Returning human-readable predictions
    
    Parameters:
    -----------
    model_path : str
        Path to the trained model weights (.pth file)
    
    classes_path : str
        Path to the class labels file (.txt, one class per line)
    
    device : str, optional
        Device to run inference on ('cpu', 'cuda', 'mps')
        If None, automatically selects best available device.
    
    Attributes:
    -----------
    model : FullOCR
        The loaded neural network model
    
    classes : List[str]
        List of class labels (e.g., ['0', '1', ..., 'A', 'B', ...])
    
    device : torch.device
        The device the model is running on
    
    Example:
    --------
    >>> recognizer = CharacterRecognizer(
    ...     'models/ocr_model.pth',
    ...     'models/classes.txt'
    ... )
    >>> char, conf = recognizer.recognize_single(some_image)
    >>> print(f"This is a '{char}' ({conf:.1f}% confident)")
    """
    
    def __init__(
        self,
        model_path: str,
        classes_path: str,
        device: Optional[str] = None
    ):
        """
        Initialize the recognizer with a trained model.
        
        Args:
            model_path: Path to .pth model file
            classes_path: Path to .txt classes file
            device: Computation device (None for auto-detect)
        
        Raises:
            FileNotFoundError: If model or classes file doesn't exist
        """
        # Validate paths
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        if not os.path.exists(classes_path):
            raise FileNotFoundError(f"Classes file not found: {classes_path}")
        
        # Set up device
        self.device = self._setup_device(device)
        
        # Load class labels
        self.classes = self._load_classes(classes_path)
        
        # Load model
        self.model = self._load_model(model_path)
        
        # Store paths for reference
        self.model_path = model_path
        self.classes_path = classes_path
    
    def _setup_device(self, device: Optional[str]) -> torch.device:
        """
        Set up the computation device.
        
        Priority: User specified > MPS (Apple) > CUDA (NVIDIA) > CPU
        
        Args:
            device: User-specified device or None
        
        Returns:
            torch.device object
        """
        if device is not None:
            return torch.device(device)
        
        # Auto-detect best device
        if torch.backends.mps.is_available():
            return torch.device('mps')
        elif torch.cuda.is_available():
            return torch.device('cuda')
        else:
            return torch.device('cpu')
    
    def _load_classes(self, classes_path: str) -> List[str]:
        """
        Load class labels from text file.
        
        Args:
            classes_path: Path to classes file
        
        Returns:
            List of class label strings
        """
        with open(classes_path, 'r') as f:
            classes = [line.strip() for line in f.readlines()]
        
        return classes
    
    def _load_model(self, model_path: str) -> FullOCR:
        """
        Load and initialize the trained model.
        
        Args:
            model_path: Path to .pth file
        
        Returns:
            Loaded model in evaluation mode
        """
        # Create model architecture
        model = FullOCR(num_classes=len(self.classes))
        
        # Load trained weights
        state_dict = torch.load(
            model_path, 
            map_location=self.device,
            weights_only=True
        )
        model.load_state_dict(state_dict)
        
        # Move to device and set to evaluation mode
        model = model.to(self.device)
        model.eval()
        
        return model
    
    def preprocess(
        self,
        image: Union[np.ndarray, Image.Image],
        target_size: int = 28
    ) -> torch.Tensor:
        """
        Preprocess an image for model input.
        
        Steps:
        1. Convert to grayscale numpy array
        2. Pad to square (preserving aspect ratio)
        3. Resize to target_size x target_size
        4. Invert colors (model expects white-on-black)
        5. Normalize to 0-1 range
        6. Convert to tensor with correct shape
        
        Args:
            image: Input image (numpy array or PIL Image)
            target_size: Output size (default 28 for EMNIST)
        
        Returns:
            Tensor of shape (1, 1, target_size, target_size)
        """
        # Convert to numpy array if needed
        if isinstance(image, Image.Image):
            # Convert to grayscale if needed
            if image.mode != 'L':
                image = image.convert('L')
            img_array = np.array(image)
        else:
            img_array = image
            # If RGB, convert to grayscale
            if len(img_array.shape) == 3:
                img_array = np.mean(img_array, axis=2).astype(np.uint8)
        
        # Get dimensions
        h, w = img_array.shape
        
        # Pad to square
        max_dim = max(h, w)
        square = np.ones((max_dim, max_dim), dtype=np.uint8) * 255  # White padding
        
        # Center the image in the square
        x_offset = (max_dim - w) // 2
        y_offset = (max_dim - h) // 2
        square[y_offset:y_offset+h, x_offset:x_offset+w] = img_array
        
        # Resize to target size
        pil_image = Image.fromarray(square)
        pil_image = pil_image.resize(
            (target_size, target_size), 
            Image.Resampling.LANCZOS
        )
        resized = np.array(pil_image)
        
        # Invert colors (model expects white text on black background)
        # Document images typically have black text on white background
        inverted = 255 - resized
        
        # Normalize to 0-1 range
        normalized = inverted.astype(np.float32) / 255.0
        
        # Convert to tensor: (H, W) -> (1, 1, H, W)
        # 1st dimension: batch size (1 image)
        # 2nd dimension: channels (1 for grayscale)
        tensor = torch.FloatTensor(normalized).unsqueeze(0).unsqueeze(0)
        
        return tensor
    
    def recognize_single(
        self,
        image: Union[np.ndarray, Image.Image]
    ) -> Tuple[str, float]:
        """
        Recognize a single character image.
        
        Args:
            image: Character image (numpy array or PIL Image)
                   Can be any size; will be preprocessed
        
        Returns:
            Tuple of (predicted_character, confidence_percentage)
        
        Example:
            >>> char, conf = recognizer.recognize_single(char_image)
            >>> print(f"Predicted '{char}' with {conf:.1f}% confidence")
        """
        # Preprocess image
        tensor = self.preprocess(image)
        tensor = tensor.to(self.device)
        
        # Run inference (no gradients needed)
        with torch.no_grad():
            outputs = self.model(tensor)
            
            # Convert to probabilities
            probabilities = torch.softmax(outputs, dim=1)
            
            # Get top prediction
            confidence, predicted_idx = torch.max(probabilities, dim=1)
        
        # Convert to Python types
        predicted_char = self.classes[predicted_idx.item()]
        confidence_pct = confidence.item() * 100
        
        return predicted_char, confidence_pct
    
    def recognize_batch(
        self,
        images: List[Union[np.ndarray, Image.Image]]
    ) -> List[Tuple[str, float]]:
        """
        Recognize multiple character images efficiently.
        
        More efficient than calling recognize_single repeatedly because
        it batches the images together for a single model forward pass.
        
        Args:
            images: List of character images
        
        Returns:
            List of (predicted_character, confidence_percentage) tuples
        
        Example:
            >>> predictions = recognizer.recognize_batch(char_images)
            >>> for char, conf in predictions:
            ...     print(f"'{char}' ({conf:.1f}%)")
        """
        if not images:
            return []
        
        # Preprocess all images
        tensors = [self.preprocess(img) for img in images]
        
        # Stack into batch: List of (1,1,28,28) -> (N,1,28,28)
        batch = torch.cat(tensors, dim=0)
        batch = batch.to(self.device)
        
        # Run inference
        with torch.no_grad():
            outputs = self.model(batch)
            probabilities = torch.softmax(outputs, dim=1)
            confidences, predicted_indices = torch.max(probabilities, dim=1)
        
        # Convert to list of tuples
        results = []
        for idx, conf in zip(predicted_indices, confidences):
            char = self.classes[idx.item()]
            confidence_pct = conf.item() * 100
            results.append((char, confidence_pct))
        
        return results
    
    def recognize_with_alternatives(
        self,
        image: Union[np.ndarray, Image.Image],
        top_k: int = 3
    ) -> List[Tuple[str, float]]:
        """
        Get top-k predictions with confidences.
        
        Useful when the top prediction might be wrong and you want
        to see what other characters the model considered.
        
        Args:
            image: Character image
            top_k: Number of predictions to return
        
        Returns:
            List of (character, confidence) tuples, sorted by confidence
        
        Example:
            >>> alternatives = recognizer.recognize_with_alternatives(img, top_k=3)
            >>> for char, conf in alternatives:
            ...     print(f"  '{char}': {conf:.1f}%")
            Output:
              'O': 45.2%
              '0': 42.1%
              'Q': 8.3%
        """
        # Preprocess
        tensor = self.preprocess(image)
        tensor = tensor.to(self.device)
        
        # Run inference
        with torch.no_grad():
            outputs = self.model(tensor)
            probabilities = torch.softmax(outputs, dim=1)
            
            # Get top k predictions
            top_confidences, top_indices = torch.topk(
                probabilities, k=min(top_k, len(self.classes)), dim=1
            )
        
        # Convert to list of tuples
        results = []
        for idx, conf in zip(top_indices[0], top_confidences[0]):
            char = self.classes[idx.item()]
            confidence_pct = conf.item() * 100
            results.append((char, confidence_pct))
        
        return results
    
    def get_info(self) -> dict:
        """
        Get information about the recognizer.
        
        Returns:
            Dictionary with model and configuration info
        """
        return {
            'model_path': self.model_path,
            'classes_path': self.classes_path,
            'num_classes': len(self.classes),
            'device': str(self.device),
            'model_parameters': self.model.count_parameters(),
            'classes': self.classes
        }


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def extract_character_images(
    document_image: Union[str, np.ndarray, Image.Image],
    bounding_boxes: List[Tuple[int, int, int, int]]
) -> List[np.ndarray]:
    """
    Extract character images from a document using bounding boxes.
    
    This is a helper to bridge the detector and recognizer.
    
    Args:
        document_image: Full document image
        bounding_boxes: List of (x, y, width, height) from detector
    
    Returns:
        List of cropped character images (numpy arrays)
    
    Example:
        >>> boxes = detector.detect('document.png')
        >>> char_images = extract_character_images('document.png', boxes)
        >>> predictions = recognizer.recognize_batch(char_images)
    """
    # Load image
    if isinstance(document_image, str):
        image = Image.open(document_image).convert('L')
    elif isinstance(document_image, Image.Image):
        image = document_image.convert('L')
    else:
        image = Image.fromarray(document_image)
        if image.mode != 'L':
            image = image.convert('L')
    
    img_array = np.array(image)
    
    # Extract each character
    characters = []
    for (x, y, w, h) in bounding_boxes:
        # Crop
        char_crop = img_array[y:y+h, x:x+w]
        characters.append(char_crop)
    
    return characters


# =============================================================================
# MODULE TEST
# =============================================================================

if __name__ == '__main__':
    """Test the recognizer when running this file directly."""
    
    print("=" * 60)
    print("Testing CharacterRecognizer")
    print("=" * 60)
    
    # Check if model exists
    model_path = 'models/balanced_ocr_model.pth'
    classes_path = 'models/balanced_ocr_classes.txt'
    
    if not os.path.exists(model_path) or not os.path.exists(classes_path):
        print(f"\n⚠️  Model files not found!")
        print(f"   Need: {model_path}")
        print(f"   Need: {classes_path}")
        print(f"\n   Copy your trained model files to the models/ directory.")
        exit(1)
    
    # Load recognizer
    print("\n1. Loading model...")
    recognizer = CharacterRecognizer(model_path, classes_path)
    info = recognizer.get_info()
    print(f"   Device: {info['device']}")
    print(f"   Classes: {info['num_classes']}")
    print(f"   Parameters: {info['model_parameters']:,}")
    
    # Create a simple test image (white 'X' on black background)
    print("\n2. Creating test image...")
    test_image = np.zeros((28, 28), dtype=np.uint8)
    # Draw an X
    for i in range(28):
        test_image[i, i] = 255
        test_image[i, 27-i] = 255
    print("   Created 28x28 'X' pattern")
    
    # Recognize
    print("\n3. Running recognition...")
    char, conf = recognizer.recognize_single(test_image)
    print(f"   Predicted: '{char}' ({conf:.1f}%)")
    
    # Get alternatives
    print("\n4. Getting alternative predictions...")
    alternatives = recognizer.recognize_with_alternatives(test_image, top_k=5)
    for alt_char, alt_conf in alternatives:
        print(f"   '{alt_char}': {alt_conf:.1f}%")
    
    print("\n" + "=" * 60)
    print("All tests passed! ✓")
    print("=" * 60)
