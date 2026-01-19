"""
OCR Pipeline - End-to-End Document Processing
==============================================

This module ties together all components into a complete OCR pipeline:
1. Text Detection → Find where text is in the document
2. Character Extraction → Crop and prepare character images
3. Character Recognition → Identify each character
4. Text Reconstruction → Combine into readable text
5. Post-Processing → Clean up and extract fields

Usage:
------
    from src.pipeline import OCRPipeline
    
    # Initialize with trained model
    pipeline = OCRPipeline(
        model_path='models/balanced_ocr_model.pth',
        classes_path='models/balanced_ocr_classes.txt'
    )
    
    # Process a document
    result = pipeline.process('document.png')
    
    # Access results
    print(result['text'])         # Recognized text
    print(result['confidence'])   # Overall confidence
    print(result['fields'])       # Extracted fields (if any)

Command Line Usage:
-------------------
    python -m src.pipeline --image document.png --output results/
"""

import os
import argparse
from typing import Optional, Union, List, Tuple, Dict, Any
import numpy as np
from PIL import Image

from src.model import FullOCR
from src.detect import TextDetector
from src.recognize import CharacterRecognizer
from src.postprocess import PostProcessor
from src.utils import (
    get_device, 
    ensure_dir, 
    save_debug_images,
    draw_bounding_boxes
)


class OCRPipeline:
    """
    Complete OCR pipeline from document image to extracted text.
    
    This class orchestrates the full OCR process:
    1. Load and preprocess document image
    2. Detect text regions using classical CV
    3. Extract and prepare character images
    4. Recognize characters using trained CNN
    5. Reconstruct text from predictions
    6. Post-process to clean up errors
    7. Optionally extract specific fields
    
    Parameters:
    -----------
    model_path : str
        Path to trained model weights (.pth file)
    
    classes_path : str
        Path to class labels (.txt file)
    
    device : str, optional
        Computation device ('cpu', 'cuda', 'mps', or None for auto)
    
    detection_config : dict, optional
        Configuration for text detector:
        - threshold: Binarization threshold (default 128)
        - min_char_size: Minimum character size (default 5)
        - line_threshold: Max y-distance for same line (default 40)
        - word_threshold: Min x-gap for space (default 15)
    
    Attributes:
    -----------
    detector : TextDetector
        Text region detector
    
    recognizer : CharacterRecognizer
        Character recognition model
    
    postprocessor : PostProcessor
        Post-processing utilities
    
    Example:
    --------
    >>> pipeline = OCRPipeline('models/ocr.pth', 'models/classes.txt')
    >>> result = pipeline.process('bank_statement.png')
    >>> print(result['text'])
    BANK STATEMENT
    Account: 12345
    Name: JOHN SMITH
    """
    
    def __init__(
        self,
        model_path: str,
        classes_path: str,
        device: Optional[str] = None,
        detection_config: Optional[dict] = None
    ):
        """
        Initialize the OCR pipeline.
        
        Args:
            model_path: Path to trained model
            classes_path: Path to class labels
            device: Computation device
            detection_config: Detection parameters
        """
        # Set up device
        self.device = get_device(device)
        
        # Initialize components
        self._init_detector(detection_config or {})
        self._init_recognizer(model_path, classes_path)
        self._init_postprocessor(detection_config or {})
        
        # Store paths
        self.model_path = model_path
        self.classes_path = classes_path
    
    def _init_detector(self, config: dict) -> None:
        """Initialize the text detector."""
        self.detector = TextDetector(
            threshold=config.get('threshold', 128),
            min_char_size=config.get('min_char_size', 5),
            max_char_ratio=config.get('max_char_ratio', 0.5),
            line_threshold=config.get('line_threshold', 40),
            word_threshold=config.get('word_threshold', 15)
        )
    
    def _init_recognizer(self, model_path: str, classes_path: str) -> None:
        """Initialize the character recognizer."""
        self.recognizer = CharacterRecognizer(
            model_path=model_path,
            classes_path=classes_path,
            device=str(self.device)
        )
    
    def _init_postprocessor(self, config: dict) -> None:
        """Initialize the post-processor."""
        self.postprocessor = PostProcessor(
            line_threshold=config.get('line_threshold', 40),
            word_threshold=config.get('word_threshold', 15),
            confidence_threshold=config.get('confidence_threshold', 70.0)
        )
    
    def process(
        self,
        image_input: Union[str, np.ndarray, Image.Image],
        extract_fields: bool = True,
        debug: bool = False,
        debug_dir: str = 'outputs/debug'
    ) -> Dict[str, Any]:
        """
        Process a document image and extract text.
        
        This is the main method that runs the full OCR pipeline.
        
        Args:
            image_input: Document image (path, array, or PIL Image)
            extract_fields: Whether to extract structured fields
            debug: Whether to save debug images
            debug_dir: Directory for debug output
        
        Returns:
            Dictionary containing:
            - 'text': Reconstructed text
            - 'confidence': Overall confidence percentage
            - 'predictions': List of (char, confidence) tuples
            - 'bounding_boxes': List of (x, y, w, h) tuples
            - 'fields': Extracted fields (if extract_fields=True)
            - 'debug_paths': Paths to debug images (if debug=True)
        """
        result = {
            'text': '',
            'confidence': 0.0,
            'predictions': [],
            'bounding_boxes': [],
            'fields': {},
            'debug_paths': {}
        }
        
        # =====================================================================
        # STEP 1: LOAD IMAGE
        # =====================================================================
        if isinstance(image_input, str):
            if not os.path.exists(image_input):
                raise FileNotFoundError(f"Image not found: {image_input}")
            image = Image.open(image_input).convert('L')
        elif isinstance(image_input, np.ndarray):
            image = Image.fromarray(image_input)
            if image.mode != 'L':
                image = image.convert('L')
        else:
            image = image_input
            if image.mode != 'L':
                image = image.convert('L')
        
        img_array = np.array(image)
        
        # =====================================================================
        # STEP 2: DETECT TEXT REGIONS
        # =====================================================================
        bounding_boxes = self.detector.detect(image)
        result['bounding_boxes'] = bounding_boxes
        
        if not bounding_boxes:
            return result  # No text found
        
        # =====================================================================
        # STEP 3: EXTRACT CHARACTER IMAGES
        # =====================================================================
        characters = self._extract_characters(img_array, bounding_boxes)
        
        # =====================================================================
        # STEP 4: RECOGNIZE CHARACTERS
        # =====================================================================
        predictions = self.recognizer.recognize_batch(characters)
        result['predictions'] = predictions
        
        # =====================================================================
        # STEP 5: RECONSTRUCT TEXT
        # =====================================================================
        text = self.postprocessor.group_into_text(bounding_boxes, predictions)
        result['text'] = text
        
        # =====================================================================
        # STEP 6: CALCULATE CONFIDENCE
        # =====================================================================
        confidence = self.postprocessor.calculate_overall_confidence(predictions)
        result['confidence'] = confidence
        
        # =====================================================================
        # STEP 7: EXTRACT FIELDS (Optional)
        # =====================================================================
        if extract_fields:
            fields = self.postprocessor.extract_fields(text)
            result['fields'] = fields
        
        # =====================================================================
        # STEP 8: SAVE DEBUG IMAGES (Optional)
        # =====================================================================
        if debug:
            debug_paths = save_debug_images(
                image, bounding_boxes, characters, predictions, debug_dir
            )
            result['debug_paths'] = debug_paths
        
        return result
    
    def _extract_characters(
        self,
        img_array: np.ndarray,
        bounding_boxes: List[Tuple[int, int, int, int]]
    ) -> List[np.ndarray]:
        """
        Extract and preprocess character images from document.
        
        Args:
            img_array: Document image as numpy array
            bounding_boxes: List of (x, y, w, h) for each character
        
        Returns:
            List of preprocessed character images
        """
        characters = []
        
        for (x, y, w, h) in bounding_boxes:
            # Crop character region
            char_crop = img_array[y:y+h, x:x+w]
            characters.append(char_crop)
        
        return characters
    
    def process_batch(
        self,
        image_paths: List[str],
        extract_fields: bool = True,
        debug: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Process multiple documents.
        
        Args:
            image_paths: List of paths to document images
            extract_fields: Whether to extract structured fields
            debug: Whether to save debug images
        
        Returns:
            List of result dictionaries, one per document
        """
        results = []
        for path in image_paths:
            try:
                result = self.process(path, extract_fields, debug)
                result['source'] = path
                result['success'] = True
            except Exception as e:
                result = {
                    'source': path,
                    'success': False,
                    'error': str(e)
                }
            results.append(result)
        
        return results
    
    def get_info(self) -> dict:
        """Get information about the pipeline configuration."""
        return {
            'device': str(self.device),
            'model_path': self.model_path,
            'classes_path': self.classes_path,
            'num_classes': len(self.recognizer.classes),
            'detector_config': {
                'threshold': self.detector.threshold,
                'min_char_size': self.detector.min_char_size,
                'line_threshold': self.detector.line_threshold,
                'word_threshold': self.detector.word_threshold
            }
        }


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def create_pipeline(
    model_path: str = 'models/balanced_ocr_model.pth',
    classes_path: str = 'models/balanced_ocr_classes.txt',
    **kwargs
) -> OCRPipeline:
    """
    Create an OCR pipeline with default paths.
    
    Args:
        model_path: Path to model file
        classes_path: Path to classes file
        **kwargs: Additional arguments for OCRPipeline
    
    Returns:
        Configured OCRPipeline instance
    """
    return OCRPipeline(model_path, classes_path, **kwargs)


def quick_ocr(
    image_path: str,
    model_path: str = 'models/balanced_ocr_model.pth',
    classes_path: str = 'models/balanced_ocr_classes.txt'
) -> str:
    """
    Quick one-liner OCR for simple use cases.
    
    Args:
        image_path: Path to document image
        model_path: Path to model file
        classes_path: Path to classes file
    
    Returns:
        Recognized text as string
    
    Example:
        >>> text = quick_ocr('document.png')
        >>> print(text)
    """
    pipeline = OCRPipeline(model_path, classes_path)
    result = pipeline.process(image_path, extract_fields=False)
    return result['text']


# =============================================================================
# COMMAND LINE INTERFACE
# =============================================================================

def main():
    """Command line interface for OCR pipeline."""
    parser = argparse.ArgumentParser(
        description='OCR Pipeline - Extract text from document images'
    )
    
    parser.add_argument(
        '--image', '-i',
        required=True,
        help='Path to document image'
    )
    
    parser.add_argument(
        '--model', '-m',
        default='models/balanced_ocr_model.pth',
        help='Path to trained model (default: models/balanced_ocr_model.pth)'
    )
    
    parser.add_argument(
        '--classes', '-c',
        default='models/balanced_ocr_classes.txt',
        help='Path to classes file (default: models/balanced_ocr_classes.txt)'
    )
    
    parser.add_argument(
        '--output', '-o',
        default='outputs',
        help='Output directory (default: outputs)'
    )
    
    parser.add_argument(
        '--debug',
        action='store_true',
        help='Save debug images'
    )
    
    parser.add_argument(
        '--no-fields',
        action='store_true',
        help='Skip field extraction'
    )
    
    args = parser.parse_args()
    
    # Create output directory
    ensure_dir(args.output)
    
    # Initialize pipeline
    print("=" * 60)
    print("OCR Pipeline")
    print("=" * 60)
    print(f"\nLoading model from: {args.model}")
    
    try:
        pipeline = OCRPipeline(args.model, args.classes)
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("\nMake sure model files exist. Train a model first with:")
        print("  python -m src.train")
        return
    
    info = pipeline.get_info()
    print(f"Device: {info['device']}")
    print(f"Classes: {info['num_classes']}")
    
    # Process image
    print(f"\nProcessing: {args.image}")
    print("-" * 40)
    
    result = pipeline.process(
        args.image,
        extract_fields=not args.no_fields,
        debug=args.debug,
        debug_dir=os.path.join(args.output, 'debug')
    )
    
    # Display results
    print("\n📄 RECOGNIZED TEXT:")
    print("-" * 40)
    print(result['text'] or "(No text detected)")
    
    print(f"\n📊 CONFIDENCE: {result['confidence']:.1f}%")
    print(f"📍 CHARACTERS: {len(result['predictions'])}")
    
    if result['fields']:
        print("\n📋 EXTRACTED FIELDS:")
        print("-" * 40)
        for key, value in result['fields'].items():
            print(f"  {key}: {value}")
    
    if result['debug_paths']:
        print("\n🔍 DEBUG IMAGES:")
        for name, path in result['debug_paths'].items():
            print(f"  {name}: {path}")
    
    # Save results
    results_file = os.path.join(args.output, 'results.txt')
    from src.utils import save_results
    save_results(result, results_file)
    print(f"\n💾 Results saved to: {results_file}")
    
    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == '__main__':
    main()
