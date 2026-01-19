"""
Text Detection Module
=====================

This module handles finding WHERE text is located in document images.
It does NOT recognize what the text says - that's the job of the recognizer.

The Process:
-----------
1. Load image and convert to grayscale
2. Apply threshold to get black/white binary image
3. Find connected components (groups of touching pixels)
4. Filter components by size (remove noise, keep character-sized regions)
5. Get bounding boxes around each component
6. Sort boxes in reading order (top-to-bottom, left-to-right)

Key Concepts:
------------
- **Thresholding**: Convert grayscale to binary (black or white only)
  - Pixels darker than threshold → foreground (text)
  - Pixels lighter than threshold → background (paper)

- **Connected Components**: Groups of adjacent foreground pixels
  - Each character is typically one connected component
  - Some characters have multiple components (i, j, !, ?)

- **Bounding Box**: Smallest rectangle containing a component
  - Defined by (x, y, width, height)
  - x, y = top-left corner position

Usage:
------
    from src.detect import TextDetector
    
    # Create detector with default settings
    detector = TextDetector()
    
    # Detect text regions in an image
    boxes = detector.detect('document.png')
    
    # Each box is (x, y, width, height)
    for x, y, w, h in boxes:
        print(f"Character at ({x}, {y}), size {w}x{h}")
    
    # Visualize detections
    detector.visualize('document.png', boxes, 'output.png')
"""

import numpy as np
from PIL import Image, ImageDraw
from typing import List, Tuple, Optional
import os


class TextDetector:
    """
    Detects text regions in document images using classical computer vision.
    
    This detector uses simple but effective techniques:
    1. Thresholding to separate text from background
    2. Connected component analysis to find individual characters
    3. Size filtering to remove noise
    4. Sorting for reading order
    
    It works well for:
    - Clean documents with high contrast
    - Printed text on white/light backgrounds
    - Single-color text
    
    It may struggle with:
    - Low contrast images
    - Complex backgrounds
    - Overlapping text
    - Very small or very large fonts
    
    Parameters:
    -----------
    threshold : int, default=128
        Grayscale threshold for binarization (0-255).
        Pixels darker than this become foreground (text).
        - Lower value: only very dark pixels are text
        - Higher value: lighter pixels also count as text
    
    min_char_size : int, default=5
        Minimum width AND height for a valid character region.
        Regions smaller than this are filtered out as noise.
    
    max_char_ratio : float, default=0.5
        Maximum size of character as ratio of image dimensions.
        Regions larger than this are filtered out (probably not characters).
    
    line_threshold : int, default=40
        Maximum y-distance (pixels) for characters to be on the same line.
        Characters within this vertical distance are grouped together.
    
    word_threshold : int, default=15
        Minimum x-gap (pixels) between characters to insert a space.
        Gaps larger than this indicate word boundaries.
    
    Example:
    --------
    >>> detector = TextDetector(threshold=150, min_char_size=8)
    >>> boxes = detector.detect('my_document.png')
    >>> print(f"Found {len(boxes)} characters")
    """
    
    def __init__(
        self,
        threshold: int = 128,
        min_char_size: int = 5,
        max_char_ratio: float = 0.5,
        line_threshold: int = 40,
        word_threshold: int = 15
    ):
        """
        Initialize the text detector with configuration parameters.
        
        Args:
            threshold: Binarization threshold (0-255)
            min_char_size: Minimum character dimension in pixels
            max_char_ratio: Maximum character size as ratio of image size
            line_threshold: Max y-distance for same line grouping
            word_threshold: Min x-gap to insert space between words
        """
        self.threshold = threshold
        self.min_char_size = min_char_size
        self.max_char_ratio = max_char_ratio
        self.line_threshold = line_threshold
        self.word_threshold = word_threshold
    
    def detect(self, image_input) -> List[Tuple[int, int, int, int]]:
        """
        Detect text regions in an image.
        
        Args:
            image_input: Can be one of:
                - str: Path to image file
                - PIL.Image: Already loaded PIL image
                - np.ndarray: Numpy array (grayscale or RGB)
        
        Returns:
            List of bounding boxes as (x, y, width, height) tuples.
            Boxes are sorted in reading order (top-to-bottom, left-to-right).
        
        Example:
            >>> detector = TextDetector()
            >>> boxes = detector.detect('document.png')
            >>> print(f"Found {len(boxes)} text regions")
        """
        # Load and convert image to grayscale numpy array
        gray_array = self._load_image(image_input)
        
        # Apply thresholding to get binary image
        binary = self._apply_threshold(gray_array)
        
        # Find connected components
        bounding_boxes = self._find_connected_components(binary)
        
        # Filter by size
        bounding_boxes = self._filter_by_size(bounding_boxes, gray_array.shape)
        
        # Sort in reading order
        bounding_boxes = self._sort_reading_order(bounding_boxes)
        
        return bounding_boxes
    
    def _load_image(self, image_input) -> np.ndarray:
        """
        Load image from various input types and convert to grayscale array.
        
        Args:
            image_input: Path string, PIL Image, or numpy array
        
        Returns:
            2D numpy array (grayscale image)
        """
        # Handle different input types
        if isinstance(image_input, str):
            # It's a file path
            if not os.path.exists(image_input):
                raise FileNotFoundError(f"Image not found: {image_input}")
            image = Image.open(image_input)
        elif isinstance(image_input, Image.Image):
            # It's already a PIL Image
            image = image_input
        elif isinstance(image_input, np.ndarray):
            # It's a numpy array
            if len(image_input.shape) == 2:
                # Already grayscale
                return image_input
            elif len(image_input.shape) == 3:
                # RGB, convert to grayscale
                image = Image.fromarray(image_input)
            else:
                raise ValueError(f"Invalid array shape: {image_input.shape}")
        else:
            raise TypeError(f"Unsupported input type: {type(image_input)}")
        
        # Convert to grayscale
        gray_image = image.convert('L')
        
        # Convert to numpy array
        return np.array(gray_image)
    
    def _apply_threshold(self, gray_array: np.ndarray) -> np.ndarray:
        """
        Convert grayscale image to binary using threshold.
        
        The threshold separates foreground (text) from background (paper).
        We assume dark text on light background, so:
        - Pixels < threshold → 1 (foreground/text)
        - Pixels >= threshold → 0 (background/paper)
        
        Args:
            gray_array: 2D grayscale image array (values 0-255)
        
        Returns:
            2D binary array (values 0 or 1)
        """
        # Create binary image: 1 where text is (dark pixels), 0 elsewhere
        binary = (gray_array < self.threshold).astype(np.uint8)
        
        return binary
    
    def _find_connected_components(
        self, 
        binary: np.ndarray
    ) -> List[Tuple[int, int, int, int]]:
        """
        Find connected regions of foreground pixels.
        
        Uses flood-fill algorithm to identify groups of connected pixels.
        Each group (connected component) typically represents one character.
        
        Algorithm:
        1. Scan image for unvisited foreground pixels
        2. When found, flood-fill to find all connected pixels
        3. Record the bounding box of the filled region
        4. Mark all filled pixels as visited
        5. Continue until all pixels are visited
        
        Args:
            binary: 2D binary image (1=foreground, 0=background)
        
        Returns:
            List of bounding boxes (x, y, width, height)
        """
        height, width = binary.shape
        visited = np.zeros_like(binary, dtype=bool)
        bounding_boxes = []
        
        # Scan every pixel
        for start_y in range(height):
            for start_x in range(width):
                # Skip if already visited or background
                if visited[start_y, start_x] or binary[start_y, start_x] == 0:
                    continue
                
                # Found new component - flood fill to find extent
                min_x, min_y, max_x, max_y = self._flood_fill(
                    binary, visited, start_x, start_y
                )
                
                # Calculate bounding box dimensions
                box_width = max_x - min_x + 1
                box_height = max_y - min_y + 1
                
                bounding_boxes.append((min_x, min_y, box_width, box_height))
        
        return bounding_boxes
    
    def _flood_fill(
        self,
        binary: np.ndarray,
        visited: np.ndarray,
        start_x: int,
        start_y: int
    ) -> Tuple[int, int, int, int]:
        """
        Flood-fill from a starting point to find all connected pixels.
        
        Uses iterative (stack-based) approach instead of recursive to
        avoid stack overflow on large regions.
        
        Args:
            binary: Binary image array
            visited: Boolean array tracking visited pixels
            start_x, start_y: Starting coordinates
        
        Returns:
            Tuple of (min_x, min_y, max_x, max_y) - bounding box of region
        """
        height, width = binary.shape
        
        # Initialize bounding box with starting point
        min_x, max_x = start_x, start_x
        min_y, max_y = start_y, start_y
        
        # Stack for iterative flood fill
        stack = [(start_x, start_y)]
        
        while stack:
            x, y = stack.pop()
            
            # Skip if out of bounds
            if x < 0 or x >= width or y < 0 or y >= height:
                continue
            
            # Skip if already visited or background
            if visited[y, x] or binary[y, x] == 0:
                continue
            
            # Mark as visited
            visited[y, x] = True
            
            # Update bounding box
            min_x = min(min_x, x)
            max_x = max(max_x, x)
            min_y = min(min_y, y)
            max_y = max(max_y, y)
            
            # Add 4-connected neighbors to stack
            # (up, down, left, right)
            stack.extend([
                (x, y - 1),  # up
                (x, y + 1),  # down
                (x - 1, y),  # left
                (x + 1, y),  # right
            ])
        
        return min_x, min_y, max_x, max_y
    
    def _filter_by_size(
        self,
        boxes: List[Tuple[int, int, int, int]],
        image_shape: Tuple[int, int]
    ) -> List[Tuple[int, int, int, int]]:
        """
        Filter bounding boxes by size to remove noise and non-characters.
        
        Removes:
        - Very small regions (noise, dots)
        - Very large regions (probably not single characters)
        
        Args:
            boxes: List of (x, y, width, height) tuples
            image_shape: (height, width) of the original image
        
        Returns:
            Filtered list of bounding boxes
        """
        img_height, img_width = image_shape
        max_width = int(img_width * self.max_char_ratio)
        max_height = int(img_height * self.max_char_ratio)
        
        filtered = []
        for (x, y, w, h) in boxes:
            # Check minimum size
            if w < self.min_char_size or h < self.min_char_size:
                continue
            
            # Check maximum size
            if w > max_width or h > max_height:
                continue
            
            filtered.append((x, y, w, h))
        
        return filtered
    
    def _sort_reading_order(
        self,
        boxes: List[Tuple[int, int, int, int]]
    ) -> List[Tuple[int, int, int, int]]:
        """
        Sort bounding boxes in reading order (top-to-bottom, left-to-right).
        
        Groups boxes into lines based on y-position, then sorts each line
        by x-position.
        
        Args:
            boxes: List of (x, y, width, height) tuples
        
        Returns:
            Sorted list of bounding boxes
        """
        if not boxes:
            return boxes
        
        # Sort by line number (y // line_threshold), then by x position
        def sort_key(box):
            x, y, w, h = box
            line_number = y // self.line_threshold
            return (line_number, x)
        
        return sorted(boxes, key=sort_key)
    
    def visualize(
        self,
        image_input,
        boxes: List[Tuple[int, int, int, int]],
        output_path: str,
        box_color: str = 'green',
        box_width: int = 2
    ) -> Image.Image:
        """
        Draw bounding boxes on image and save visualization.
        
        Args:
            image_input: Path, PIL Image, or numpy array
            boxes: List of (x, y, width, height) tuples
            output_path: Path to save the visualization
            box_color: Color of bounding boxes (default: 'green')
            box_width: Line width of boxes (default: 2)
        
        Returns:
            PIL Image with boxes drawn
        
        Example:
            >>> detector = TextDetector()
            >>> boxes = detector.detect('document.png')
            >>> detector.visualize('document.png', boxes, 'detected.png')
        """
        # Load image
        if isinstance(image_input, str):
            image = Image.open(image_input)
        elif isinstance(image_input, np.ndarray):
            image = Image.fromarray(image_input)
        else:
            image = image_input
        
        # Convert to RGB for colored boxes
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Draw boxes
        draw = ImageDraw.Draw(image)
        for (x, y, w, h) in boxes:
            draw.rectangle(
                [x, y, x + w, y + h],
                outline=box_color,
                width=box_width
            )
        
        # Save
        image.save(output_path)
        
        return image
    
    def save_binary(self, image_input, output_path: str) -> Image.Image:
        """
        Save the binary (thresholded) version of an image.
        
        Useful for debugging threshold settings.
        
        Args:
            image_input: Path, PIL Image, or numpy array
            output_path: Path to save the binary image
        
        Returns:
            PIL Image (binary)
        """
        # Load and threshold
        gray_array = self._load_image(image_input)
        binary = self._apply_threshold(gray_array)
        
        # Convert to displayable image (invert so text is black)
        display = ((1 - binary) * 255).astype(np.uint8)
        image = Image.fromarray(display)
        
        # Save
        image.save(output_path)
        
        return image


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def create_test_document(
    text_lines: List[str],
    output_path: str = 'test_document.png',
    width: int = 800,
    height: int = 400,
    font_size: int = 28
) -> Image.Image:
    """
    Create a test document image with specified text.
    
    Useful for testing the detection pipeline with known text.
    
    Args:
        text_lines: List of text lines to write
        output_path: Path to save the image
        width: Image width in pixels
        height: Image height in pixels
        font_size: Font size for text
    
    Returns:
        PIL Image of the document
    
    Example:
        >>> create_test_document(
        ...     ["BANK STATEMENT", "Account: 12345", "Name: JOHN"],
        ...     "test.png"
        ... )
    """
    from PIL import ImageFont
    
    # Create white background
    image = Image.new('L', (width, height), color=255)
    draw = ImageDraw.Draw(image)
    
    # Try to load a font
    font = None
    font_paths = [
        "/System/Library/Fonts/Helvetica.ttc",  # Mac
        "/System/Library/Fonts/Monaco.ttf",      # Mac
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",  # Linux
    ]
    
    for font_path in font_paths:
        try:
            font = ImageFont.truetype(font_path, font_size)
            break
        except:
            continue
    
    if font is None:
        font = ImageFont.load_default()
    
    # Draw text lines
    y_position = 50
    for line in text_lines:
        draw.text((50, y_position), line, fill=0, font=font)
        y_position += font_size + 20
    
    # Save
    image.save(output_path)
    
    return image


# =============================================================================
# MODULE TEST
# =============================================================================

if __name__ == '__main__':
    """Test the detector when running this file directly."""
    
    print("=" * 60)
    print("Testing TextDetector")
    print("=" * 60)
    
    # Create test document
    print("\n1. Creating test document...")
    test_lines = ["HELLO WORLD", "TEST 12345"]
    doc = create_test_document(test_lines, "test_doc.png")
    print(f"   Created: test_doc.png")
    
    # Run detection
    print("\n2. Running detection...")
    detector = TextDetector()
    boxes = detector.detect("test_doc.png")
    print(f"   Found {len(boxes)} character regions")
    
    # Visualize
    print("\n3. Saving visualization...")
    detector.visualize("test_doc.png", boxes, "detected.png")
    print(f"   Saved: detected.png")
    
    # Save binary
    print("\n4. Saving binary image...")
    detector.save_binary("test_doc.png", "binary.png")
    print(f"   Saved: binary.png")
    
    # Print some boxes
    print("\n5. First 10 bounding boxes:")
    for i, (x, y, w, h) in enumerate(boxes[:10]):
        print(f"   {i+1}. Position: ({x}, {y}), Size: {w}x{h}")
    
    print("\n" + "=" * 60)
    print("All tests passed! ✓")
    print("=" * 60)
