"""
OCR ML Pipeline - Source Package
================================

This package contains all the core modules for the OCR pipeline:

Modules:
--------
- model.py      : Neural network architecture (FullOCR CNN)
- train.py      : Training script for the character recognition model
- detect.py     : Text detection (find character locations in images)
- recognize.py  : Character recognition (predict what each character is)
- postprocess.py: Post-processing (fix errors, extract fields)
- pipeline.py   : Complete end-to-end OCR pipeline
- utils.py      : Helper functions used across modules

Quick Start:
------------
    from src.pipeline import OCRPipeline
    
    ocr = OCRPipeline(
        model_path='models/balanced_ocr_model.pth',
        classes_path='models/balanced_ocr_classes.txt'
    )
    
    result = ocr.process('document.png')
    print(result['text'])

Individual Components:
----------------------
    from src.model import FullOCR
    from src.detect import TextDetector
    from src.recognize import CharacterRecognizer
    from src.postprocess import PostProcessor
"""

# Version of the OCR pipeline package
__version__ = '1.0.0'

# Author information
__author__ = 'ML Learning Journey'

# What gets imported with "from src import *"
__all__ = [
    'FullOCR',
    'TextDetector', 
    'CharacterRecognizer',
    'PostProcessor',
    'OCRPipeline',
]

# Import main classes for easier access
# Users can do: from src import OCRPipeline
# Instead of: from src.pipeline import OCRPipeline
from src.model import FullOCR
from src.detect import TextDetector
from src.recognize import CharacterRecognizer
from src.postprocess import PostProcessor
from src.pipeline import OCRPipeline
