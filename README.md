# OCR ML Pipeline

A complete Optical Character Recognition (OCR) system built from scratch using PyTorch. This project demonstrates the full pipeline from document image to extracted text.

## 🎯 Project Goal

Build an end-to-end OCR system capable of:
1. Detecting text regions in document images
2. Recognizing individual characters
3. Reconstructing readable text
4. Extracting specific fields (account numbers, names, SSNs)

## 📁 Project Structure

```
ocr_ml_pipeline/
│
├── README.md                  # This file - project documentation
│
├── data/                      # Downloaded datasets
│   └── EMNIST/               # Auto-created when training
│
├── models/                    # Saved model weights
│   ├── balanced_ocr_model.pth    # Trained model (47 classes)
│   └── balanced_ocr_classes.txt  # Class label mapping
│
├── src/                       # Source code modules
│   ├── __init__.py           # Package initializer
│   ├── model.py              # Neural network architecture
│   ├── train.py              # Model training script
│   ├── detect.py             # Text detection (find text regions)
│   ├── recognize.py          # Character recognition (read characters)
│   ├── postprocess.py        # Post-processing (fix errors)
│   ├── pipeline.py           # Complete end-to-end pipeline
│   └── utils.py              # Helper functions
│
├── tests/                     # Testing resources
│   ├── test_documents/       # Sample document images
│   └── test_pipeline.py      # Pipeline validation script
│
├── outputs/                   # Generated outputs
│   └── (detected regions, results, etc.)
│
└── requirements.txt           # Python dependencies
```

## 🧠 How It Works

### The OCR Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│                      DOCUMENT IMAGE                              │
│                    (bank statement, form)                        │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    1. TEXT DETECTION                             │
│                                                                  │
│   • Convert to grayscale                                        │
│   • Apply threshold (black/white)                               │
│   • Find connected components (characters)                      │
│   • Get bounding boxes around each character                    │
│                                                                  │
│   Output: List of (x, y, width, height) for each character      │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                 2. CHARACTER EXTRACTION                          │
│                                                                  │
│   • Crop each detected region                                   │
│   • Pad to square (preserve aspect ratio)                       │
│   • Resize to 28x28 pixels                                      │
│   • Invert colors (white-on-black for model)                    │
│                                                                  │
│   Output: List of 28x28 character images                        │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                 3. CHARACTER RECOGNITION                         │
│                                                                  │
│   • Load trained CNN model                                      │
│   • Feed each 28x28 image through model                         │
│   • Get predicted class and confidence                          │
│                                                                  │
│   Output: List of (character, confidence%) pairs                │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                  4. TEXT RECONSTRUCTION                          │
│                                                                  │
│   • Group characters by line (similar y-position)               │
│   • Detect word gaps (large x-distance)                         │
│   • Combine into readable text                                  │
│                                                                  │
│   Output: Reconstructed text with lines and spaces              │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                   5. POST-PROCESSING                             │
│                                                                  │
│   • Field-specific validation (SSN = digits only)               │
│   • Character substitution (O→0 in number fields)               │
│   • Confidence filtering (flag low-confidence predictions)      │
│                                                                  │
│   Output: Cleaned, validated text                               │
└─────────────────────────────────────────────────────────────────┘
```

### The Neural Network Model

We use a Convolutional Neural Network (CNN) trained on EMNIST (Extended MNIST):

```
Input: 28x28 grayscale image
         │
         ▼
┌─────────────────┐
│ Conv2D(64)      │  Detect basic features (edges, curves)
│ BatchNorm       │  Stabilize training
│ ReLU            │  Add non-linearity
│ MaxPool(2x2)    │  Reduce size: 28→14
└─────────────────┘
         │
         ▼
┌─────────────────┐
│ Conv2D(128)     │  Detect complex features (loops, corners)
│ BatchNorm       │
│ ReLU            │
│ MaxPool(2x2)    │  Reduce size: 14→7
└─────────────────┘
         │
         ▼
┌─────────────────┐
│ Conv2D(256)     │  Detect character-level features
│ BatchNorm       │
│ ReLU            │
│ MaxPool(2x2)    │  Reduce size: 7→3
└─────────────────┘
         │
         ▼
┌─────────────────┐
│ Flatten         │  3x3x256 = 2304 values
│ FC(512)         │  Compress to 512 features
│ BatchNorm       │
│ ReLU            │
│ Dropout(0.5)    │  Prevent overfitting
└─────────────────┘
         │
         ▼
┌─────────────────┐
│ FC(47)          │  Output: 47 character classes
│ Softmax         │  Convert to probabilities
└─────────────────┘
         │
         ▼
Output: Predicted character + confidence
```

### Dataset: EMNIST Balanced

- **47 classes**: 0-9, A-Z, a-z (with confusable characters merged)
- **Training samples**: 112,800
- **Test samples**: 18,800
- **Image size**: 28x28 grayscale

Merged characters (look too similar to distinguish):
- C/c, I/i, J/j, K/k, L/l, M/m, O/o, P/p, S/s, U/u, V/v, W/w, X/x, Y/y, Z/z

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install torch torchvision pillow numpy
```

### 2. Train the Model (Optional)

If you don't have a trained model:

```bash
cd ocr_ml_pipeline
python -m src.train
```

This will:
- Download EMNIST dataset automatically
- Train for 20 epochs
- Save model to `models/balanced_ocr_model.pth`

### 3. Run the Pipeline

```bash
python -m src.pipeline --image path/to/document.png
```

Or use the test script:

```bash
python tests/test_pipeline.py
```

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| Validation Accuracy | 89.78% |
| Number of Classes | 47 |
| Training Epochs | 20 |
| Best Epoch | 10 |

### Known Limitations

1. **Trained on handwritten characters**: May struggle with printed/typed fonts
2. **Single character recognition**: Doesn't use language context
3. **Simple text detection**: Works best on clean, high-contrast documents

### Character Confusion Examples

| True | Predicted | Reason |
|------|-----------|--------|
| `1` | `l` or `I` | Vertical line looks similar |
| `0` | `O` | Both are circular |
| `5` | `S` | Similar curves |

## 🔧 Usage Examples

### Basic Usage

```python
from src.pipeline import OCRPipeline

# Initialize pipeline
ocr = OCRPipeline(
    model_path='models/balanced_ocr_model.pth',
    classes_path='models/balanced_ocr_classes.txt'
)

# Process a document
result = ocr.process('path/to/document.png')

print(result['text'])  # Recognized text
print(result['confidence'])  # Average confidence
```

### With Post-Processing

```python
from src.pipeline import OCRPipeline
from src.postprocess import PostProcessor

# Initialize
ocr = OCRPipeline(...)
postprocessor = PostProcessor()

# Process
result = ocr.process('document.png')

# Extract specific fields
fields = postprocessor.extract_fields(result['text'])
# Returns: {'account': '12345', 'name': 'JOHN SMITH', ...}
```

### Custom Detection Settings

```python
from src.detect import TextDetector

detector = TextDetector(
    threshold=128,        # Binarization threshold (0-255)
    min_char_size=5,      # Minimum character size in pixels
    line_threshold=40,    # Max y-distance for same line
    word_threshold=15     # Min x-gap to insert space
)

boxes = detector.detect('document.png')
```

## 📈 Improving Accuracy

### Short-term Fixes

1. **Use uppercase text**: Model performs better on uppercase
2. **Increase image contrast**: Clearer black/white separation
3. **Adjust thresholds**: Tune detection parameters for your documents

### Long-term Improvements

1. **Fine-tune on target domain**: Train on actual bank documents
2. **Add language model**: Use word dictionaries for spell-check
3. **Ensemble models**: Combine multiple models for voting
4. **Use pretrained OCR**: Tesseract, EasyOCR for comparison

## 🧪 Testing

Run the test suite:

```bash
# Test individual components
python -c "from src.model import FullOCR; print('Model OK')"
python -c "from src.detect import TextDetector; print('Detector OK')"

# Test full pipeline
python tests/test_pipeline.py
```

## 📚 Learning Resources

This project was built as part of an ML learning journey. Key concepts covered:

1. **Convolutional Neural Networks (CNNs)**: Feature extraction from images
2. **Transfer Learning**: Using EMNIST pretrained weights
3. **Image Processing**: Thresholding, connected components, bounding boxes
4. **Data Augmentation**: Rotation, translation for better generalization
5. **Regularization**: Dropout, batch normalization to prevent overfitting

## 📝 License

MIT License - Feel free to use and modify for your own projects.

## 🤝 Acknowledgments

- EMNIST Dataset: Cohen, G., Afshar, S., Tapson, J., & van Schaik, A. (2017)
- PyTorch: Facebook AI Research
- Built during a 12-month ML learning journey
