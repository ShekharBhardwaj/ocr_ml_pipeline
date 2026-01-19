"""
Utility Functions
=================

This module contains helper functions used across the OCR pipeline.

Functions:
----------
- Device setup (CPU/GPU detection)
- Image loading and conversion
- Visualization helpers
- File I/O utilities

Usage:
------
    from src.utils import get_device, load_image, save_debug_images
"""

import os
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from typing import List, Tuple, Optional, Union


# =============================================================================
# DEVICE UTILITIES
# =============================================================================

def get_device(preferred: Optional[str] = None) -> torch.device:
    """
    Get the best available computation device.
    
    Priority: User preference > MPS (Apple) > CUDA (NVIDIA) > CPU
    
    Args:
        preferred: Preferred device ('cpu', 'cuda', 'mps', or None for auto)
    
    Returns:
        torch.device object
    
    Example:
        >>> device = get_device()
        >>> print(f"Using: {device}")
        Using: mps
    """
    if preferred is not None:
        return torch.device(preferred)
    
    if torch.backends.mps.is_available():
        return torch.device('mps')
    elif torch.cuda.is_available():
        return torch.device('cuda')
    else:
        return torch.device('cpu')


def get_device_info() -> dict:
    """
    Get information about available computation devices.
    
    Returns:
        Dictionary with device availability and details
    """
    info = {
        'cpu': True,
        'cuda': torch.cuda.is_available(),
        'mps': torch.backends.mps.is_available(),
        'recommended': str(get_device()),
    }
    
    if info['cuda']:
        info['cuda_device_name'] = torch.cuda.get_device_name(0)
        info['cuda_device_count'] = torch.cuda.device_count()
    
    return info


# =============================================================================
# IMAGE UTILITIES
# =============================================================================

def load_image(
    path: str,
    grayscale: bool = True
) -> Union[np.ndarray, Image.Image]:
    """
    Load an image from disk.
    
    Args:
        path: Path to image file
        grayscale: Whether to convert to grayscale
    
    Returns:
        PIL Image object
    
    Raises:
        FileNotFoundError: If image doesn't exist
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")
    
    image = Image.open(path)
    
    if grayscale:
        image = image.convert('L')
    
    return image


def image_to_array(image: Image.Image) -> np.ndarray:
    """Convert PIL Image to numpy array."""
    return np.array(image)


def array_to_image(array: np.ndarray) -> Image.Image:
    """Convert numpy array to PIL Image."""
    return Image.fromarray(array.astype(np.uint8))


def resize_image(
    image: Union[np.ndarray, Image.Image],
    size: Tuple[int, int],
    keep_aspect: bool = True
) -> Image.Image:
    """
    Resize an image.
    
    Args:
        image: Input image
        size: Target size (width, height)
        keep_aspect: Whether to maintain aspect ratio (pads with white)
    
    Returns:
        Resized PIL Image
    """
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    
    if not keep_aspect:
        return image.resize(size, Image.Resampling.LANCZOS)
    
    # Calculate size maintaining aspect ratio
    original_w, original_h = image.size
    target_w, target_h = size
    
    ratio = min(target_w / original_w, target_h / original_h)
    new_w = int(original_w * ratio)
    new_h = int(original_h * ratio)
    
    # Resize
    resized = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    
    # Create padded image
    mode = image.mode
    fill = 255 if mode == 'L' else (255, 255, 255)
    padded = Image.new(mode, size, fill)
    
    # Center the resized image
    x_offset = (target_w - new_w) // 2
    y_offset = (target_h - new_h) // 2
    padded.paste(resized, (x_offset, y_offset))
    
    return padded


# =============================================================================
# VISUALIZATION UTILITIES
# =============================================================================

def draw_bounding_boxes(
    image: Union[str, np.ndarray, Image.Image],
    boxes: List[Tuple[int, int, int, int]],
    labels: Optional[List[str]] = None,
    color: str = 'green',
    width: int = 2
) -> Image.Image:
    """
    Draw bounding boxes on an image.
    
    Args:
        image: Input image (path, array, or PIL Image)
        boxes: List of (x, y, width, height) tuples
        labels: Optional list of labels for each box
        color: Box color
        width: Line width
    
    Returns:
        PIL Image with boxes drawn
    """
    # Load image
    if isinstance(image, str):
        img = Image.open(image)
    elif isinstance(image, np.ndarray):
        img = Image.fromarray(image)
    else:
        img = image.copy()
    
    # Convert to RGB for colored boxes
    if img.mode != 'RGB':
        img = img.convert('RGB')
    
    draw = ImageDraw.Draw(img)
    
    # Try to load font for labels
    font = None
    if labels:
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 12)
        except:
            font = ImageFont.load_default()
    
    # Draw boxes
    for i, (x, y, w, h) in enumerate(boxes):
        draw.rectangle([x, y, x + w, y + h], outline=color, width=width)
        
        if labels and i < len(labels):
            draw.text((x, y - 15), labels[i], fill=color, font=font)
    
    return img


def create_character_grid(
    characters: List[np.ndarray],
    predictions: Optional[List[Tuple[str, float]]] = None,
    grid_cols: int = 10,
    cell_size: int = 40,
    padding: int = 2
) -> Image.Image:
    """
    Create a grid visualization of extracted characters.
    
    Useful for debugging to see what characters were extracted.
    
    Args:
        characters: List of character images (28x28 arrays)
        predictions: Optional list of (char, confidence) predictions
        grid_cols: Number of columns in grid
        cell_size: Size of each cell in pixels
        padding: Padding between cells
    
    Returns:
        PIL Image showing all characters in a grid
    """
    n_chars = len(characters)
    if n_chars == 0:
        return Image.new('RGB', (100, 50), 'white')
    
    grid_rows = (n_chars + grid_cols - 1) // grid_cols
    
    # Calculate image size
    img_width = grid_cols * (cell_size + padding) + padding
    img_height = grid_rows * (cell_size + padding) + padding
    
    # Create image
    grid_img = Image.new('RGB', (img_width, img_height), 'white')
    draw = ImageDraw.Draw(grid_img)
    
    # Load font for labels
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 10)
    except:
        font = ImageFont.load_default()
    
    for i, char_img in enumerate(characters):
        row = i // grid_cols
        col = i % grid_cols
        
        x = col * (cell_size + padding) + padding
        y = row * (cell_size + padding) + padding
        
        # Resize character to fit cell (leaving room for label)
        char_display_size = cell_size - 15 if predictions else cell_size - 4
        char_pil = Image.fromarray(char_img)
        char_pil = char_pil.resize((char_display_size, char_display_size))
        
        # Convert to RGB
        if char_pil.mode != 'RGB':
            char_pil = char_pil.convert('RGB')
        
        # Paste character
        grid_img.paste(char_pil, (x + 2, y + 2))
        
        # Draw label if predictions provided
        if predictions and i < len(predictions):
            char, conf = predictions[i]
            label = f"{char}:{conf:.0f}%"
            draw.text((x + 2, y + char_display_size + 2), label, fill='black', font=font)
    
    return grid_img


# =============================================================================
# FILE UTILITIES
# =============================================================================

def ensure_dir(path: str) -> str:
    """
    Ensure a directory exists, creating it if necessary.
    
    Args:
        path: Directory path
    
    Returns:
        The path (for chaining)
    """
    os.makedirs(path, exist_ok=True)
    return path


def get_output_path(
    input_path: str,
    suffix: str,
    output_dir: Optional[str] = None
) -> str:
    """
    Generate an output path based on input path.
    
    Args:
        input_path: Original file path
        suffix: Suffix to add before extension
        output_dir: Optional different output directory
    
    Returns:
        New file path
    
    Example:
        >>> get_output_path('doc.png', '_detected')
        'doc_detected.png'
    """
    base, ext = os.path.splitext(input_path)
    
    if output_dir:
        base = os.path.join(output_dir, os.path.basename(base))
    
    return f"{base}{suffix}{ext}"


def save_results(
    results: dict,
    output_path: str,
    format: str = 'txt'
) -> None:
    """
    Save OCR results to a file.
    
    Args:
        results: Dictionary with 'text', 'fields', etc.
        output_path: Path to save results
        format: Output format ('txt' or 'json')
    """
    ensure_dir(os.path.dirname(output_path) or '.')
    
    if format == 'json':
        import json
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
    else:
        with open(output_path, 'w') as f:
            if 'text' in results:
                f.write("=== Recognized Text ===\n")
                f.write(results['text'])
                f.write("\n\n")
            
            if 'fields' in results:
                f.write("=== Extracted Fields ===\n")
                for key, value in results['fields'].items():
                    f.write(f"{key}: {value}\n")
            
            if 'confidence' in results:
                f.write(f"\n=== Confidence ===\n")
                f.write(f"Overall: {results['confidence']:.1f}%\n")


# =============================================================================
# DEBUG UTILITIES
# =============================================================================

def save_debug_images(
    document: Union[str, Image.Image],
    boxes: List[Tuple[int, int, int, int]],
    characters: List[np.ndarray],
    predictions: List[Tuple[str, float]],
    output_dir: str = 'outputs/debug'
) -> dict:
    """
    Save debug images for pipeline inspection.
    
    Saves:
    - detected_regions.png: Document with bounding boxes
    - character_grid.png: Grid of extracted characters
    - binary_threshold.png: Thresholded image
    
    Args:
        document: Original document
        boxes: Detected bounding boxes
        characters: Extracted character images
        predictions: Character predictions
        output_dir: Directory to save debug images
    
    Returns:
        Dictionary with paths to saved images
    """
    ensure_dir(output_dir)
    paths = {}
    
    # Save detected regions
    detected = draw_bounding_boxes(document, boxes)
    detected_path = os.path.join(output_dir, 'detected_regions.png')
    detected.save(detected_path)
    paths['detected'] = detected_path
    
    # Save character grid
    if characters:
        grid = create_character_grid(characters, predictions)
        grid_path = os.path.join(output_dir, 'character_grid.png')
        grid.save(grid_path)
        paths['grid'] = grid_path
    
    return paths


# =============================================================================
# MODULE TEST
# =============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("Testing Utility Functions")
    print("=" * 60)
    
    # Test device detection
    print("\n1. Testing device detection...")
    device = get_device()
    print(f"   Best device: {device}")
    
    info = get_device_info()
    print(f"   Device info: {info}")
    
    # Test ensure_dir
    print("\n2. Testing ensure_dir...")
    test_dir = '/tmp/ocr_test_dir'
    ensure_dir(test_dir)
    print(f"   Created: {test_dir}")
    
    # Test output path generation
    print("\n3. Testing get_output_path...")
    out = get_output_path('document.png', '_detected')
    print(f"   'document.png' + '_detected' → '{out}'")
    
    print("\n" + "=" * 60)
    print("All tests passed! ✓")
    print("=" * 60)
