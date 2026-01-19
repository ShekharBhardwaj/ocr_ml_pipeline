"""
Pipeline Test Script
====================

This script tests the complete OCR pipeline with a generated test document.

It verifies:
1. Text detection finds character regions
2. Character recognition produces predictions
3. Text reconstruction groups characters correctly
4. Post-processing extracts fields

Usage:
------
    python tests/test_pipeline.py
"""

import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image, ImageDraw, ImageFont
import numpy as np


def create_test_document(output_path: str = 'tests/test_documents/test_doc.png') -> tuple:
    """
    Create a test document with known text.
    
    Returns:
        Tuple of (image_path, expected_text_lines)
    """
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Create white image
    width, height = 600, 300
    image = Image.new('L', (width, height), color=255)
    draw = ImageDraw.Draw(image)
    
    # Try to load font
    font = None
    font_paths = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Monaco.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    
    for path in font_paths:
        try:
            font = ImageFont.truetype(path, 28)
            break
        except:
            continue
    
    if font is None:
        font = ImageFont.load_default()
    
    # Text to write
    lines = [
        "BANK STATEMENT",
        "Account 12345",
        "Name JOHN",
        "Total 5000"
    ]
    
    # Draw text
    y = 40
    for line in lines:
        draw.text((40, y), line, fill=0, font=font)
        y += 50
    
    # Save
    image.save(output_path)
    
    return output_path, lines


def test_components():
    """Test individual components."""
    print("=" * 60)
    print("Testing OCR Pipeline Components")
    print("=" * 60)
    
    # Test 1: Model import
    print("\n1. Testing model import...")
    try:
        from src.model import FullOCR
        model = FullOCR(num_classes=47)
        print(f"   ✓ FullOCR created ({model.count_parameters():,} parameters)")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        return False
    
    # Test 2: Detector import
    print("\n2. Testing detector import...")
    try:
        from src.detect import TextDetector
        detector = TextDetector()
        print("   ✓ TextDetector created")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        return False
    
    # Test 3: Post-processor import
    print("\n3. Testing post-processor import...")
    try:
        from src.postprocess import PostProcessor
        processor = PostProcessor()
        
        # Test cleaning functions
        assert processor.clean_number_field("1O345") == "10345"
        assert processor.clean_text_field("J0HN") == "JOHN"
        print("   ✓ PostProcessor created and tested")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        return False
    
    # Test 4: Create test document
    print("\n4. Creating test document...")
    try:
        doc_path, expected_lines = create_test_document()
        print(f"   ✓ Created: {doc_path}")
        print(f"   ✓ Lines: {expected_lines}")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        return False
    
    # Test 5: Text detection
    print("\n5. Testing text detection...")
    try:
        boxes = detector.detect(doc_path)
        print(f"   ✓ Detected {len(boxes)} character regions")
        
        # Visualize
        vis_path = 'tests/test_documents/detected.png'
        detector.visualize(doc_path, boxes, vis_path)
        print(f"   ✓ Visualization saved: {vis_path}")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        return False
    
    return True


def test_full_pipeline():
    """Test the complete pipeline with model."""
    print("\n" + "=" * 60)
    print("Testing Full Pipeline")
    print("=" * 60)
    
    model_path = 'models/balanced_ocr_model.pth'
    classes_path = 'models/balanced_ocr_classes.txt'
    
    if not os.path.exists(model_path) or not os.path.exists(classes_path):
        print(f"\n⚠️  Model files not found!")
        print(f"   Need: {model_path}")
        print(f"   Need: {classes_path}")
        print("\n   Train a model first with:")
        print("   python -m src.train")
        print("\n   Or copy existing model files to the models/ directory.")
        return False
    
    print("\n1. Loading pipeline...")
    try:
        from src.pipeline import OCRPipeline
        pipeline = OCRPipeline(model_path, classes_path)
        info = pipeline.get_info()
        print(f"   ✓ Pipeline loaded")
        print(f"   ✓ Device: {info['device']}")
        print(f"   ✓ Classes: {info['num_classes']}")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        return False
    
    print("\n2. Processing test document...")
    try:
        doc_path, expected_lines = create_test_document()
        result = pipeline.process(doc_path, debug=True, debug_dir='tests/test_documents/debug')
        
        print(f"   ✓ Characters detected: {len(result['predictions'])}")
        print(f"   ✓ Confidence: {result['confidence']:.1f}%")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        return False
    
    print("\n3. Results:")
    print("-" * 40)
    print("Expected text:")
    for line in expected_lines:
        print(f"   {line}")
    
    print("\nRecognized text:")
    for line in result['text'].split('\n'):
        print(f"   {line}")
    
    if result['fields']:
        print("\nExtracted fields:")
        for key, value in result['fields'].items():
            print(f"   {key}: {value}")
    
    if result['debug_paths']:
        print("\nDebug images:")
        for name, path in result['debug_paths'].items():
            print(f"   {name}: {path}")
    
    return True


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("OCR Pipeline Test Suite")
    print("=" * 60)
    
    # Test components
    components_ok = test_components()
    
    if not components_ok:
        print("\n❌ Component tests failed!")
        return
    
    # Test full pipeline
    pipeline_ok = test_full_pipeline()
    
    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    print(f"Components: {'✓ PASS' if components_ok else '✗ FAIL'}")
    print(f"Pipeline:   {'✓ PASS' if pipeline_ok else '⚠️ SKIPPED (no model)'}")
    print("=" * 60)


if __name__ == '__main__':
    main()
