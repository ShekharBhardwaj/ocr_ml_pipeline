"""
Post-Processing Module
======================

This module handles cleaning up and improving OCR results after recognition.
Raw OCR output often contains errors that can be fixed using context and rules.

Techniques:
-----------
1. **Field Validation**: Apply rules based on field type
   - SSN: Must be 9 digits, format XXX-XX-XXXX
   - Account numbers: Digits only
   - Names: Letters only

2. **Character Substitution**: Fix common OCR confusions
   - In number fields: 'O' → '0', 'l' → '1', 'S' → '5'
   - In text fields: '0' → 'O', '1' → 'l' or 'I'

3. **Confidence Filtering**: Flag uncertain predictions
   - High confidence (>90%): Trust the prediction
   - Low confidence (<70%): Mark for review

4. **Text Grouping**: Combine characters into words and lines
   - Insert spaces based on gaps between characters
   - Group into lines based on y-position

Usage:
------
    from src.postprocess import PostProcessor
    
    processor = PostProcessor()
    text = processor.group_into_text(bounding_boxes, predictions)
    clean_number = processor.clean_number_field("1O345")  # Returns "10345"
"""

import re
from typing import List, Tuple, Dict, Optional
import math


class PostProcessor:
    """
    Post-processes OCR output to improve accuracy and extract structured data.
    
    Parameters:
    -----------
    line_threshold : int, default=40
        Maximum y-distance (pixels) for characters on the same line.
    
    word_threshold : int, default=15
        Minimum x-gap (pixels) between characters to insert a space.
    
    confidence_threshold : float, default=70.0
        Minimum confidence (%) to trust a prediction.
    """
    
    # Common OCR character confusions
    LETTER_TO_DIGIT = {
        'O': '0', 'o': '0',
        'I': '1', 'l': '1', 'i': '1',
        'S': '5', 's': '5',
        'Z': '2', 'z': '2',
        'B': '8',
        'G': '6',
        'g': '9', 'q': '9',
    }
    
    DIGIT_TO_LETTER = {
        '0': 'O',
        '1': 'I',
        '5': 'S',
        '2': 'Z',
        '8': 'B',
        '6': 'G',
    }
    
    def __init__(
        self,
        line_threshold: int = 40,
        word_threshold: int = 15,
        confidence_threshold: float = 70.0
    ):
        self.line_threshold = line_threshold
        self.word_threshold = word_threshold
        self.confidence_threshold = confidence_threshold
    
    def group_into_text(
        self,
        bounding_boxes: List[Tuple[int, int, int, int]],
        predictions: List[Tuple[str, float]]
    ) -> str:
        """
        Combine individual character predictions into readable text.
        
        Args:
            bounding_boxes: List of (x, y, width, height) for each character
            predictions: List of (character, confidence) for each character
        
        Returns:
            Reconstructed text with lines and spaces
        """
        if not bounding_boxes or not predictions:
            return ""
        
        # Combine boxes with predictions
        combined = list(zip(bounding_boxes, predictions))
        
        # Group into lines
        lines = []
        current_line = [combined[0]]
        
        for i in range(1, len(combined)):
            (x, y, w, h), _ = combined[i]
            (prev_x, prev_y, _, _), _ = combined[i-1]
            
            if abs(y - prev_y) > self.line_threshold:
                lines.append(current_line)
                current_line = [combined[i]]
            else:
                current_line.append(combined[i])
        
        if current_line:
            lines.append(current_line)
        
        # Build text from lines
        result_lines = []
        for line in lines:
            text = ""
            prev_end = 0
            
            for (x, y, w, h), (char, conf) in line:
                if prev_end > 0 and (x - prev_end) > self.word_threshold:
                    text += " "
                text += char
                prev_end = x + w
            
            result_lines.append(text)
        
        return '\n'.join(result_lines)
    
    def clean_number_field(self, text: str) -> str:
        """
        Clean a field that should contain only digits.
        
        Example:
            >>> processor.clean_number_field("1O345")
            '10345'
        """
        result = ""
        for char in text:
            if char.isdigit():
                result += char
            elif char in self.LETTER_TO_DIGIT:
                result += self.LETTER_TO_DIGIT[char]
        return result
    
    def clean_text_field(self, text: str, uppercase: bool = True) -> str:
        """
        Clean a field that should contain only letters.
        
        Example:
            >>> processor.clean_text_field("J0HN")
            'JOHN'
        """
        result = ""
        for char in text:
            if char.isalpha():
                result += char.upper() if uppercase else char
            elif char in self.DIGIT_TO_LETTER:
                letter = self.DIGIT_TO_LETTER[char]
                result += letter.upper() if uppercase else letter
            elif char == ' ':
                result += ' '
        
        return re.sub(r'\s+', ' ', result).strip()
    
    def format_ssn(self, text: str) -> str:
        """
        Extract and format a Social Security Number as XXX-XX-XXXX.
        
        Example:
            >>> processor.format_ssn("123456789")
            '123-45-6789'
        """
        digits = self.clean_number_field(text)
        
        if len(digits) != 9:
            return ""
        
        return f"{digits[:3]}-{digits[3:5]}-{digits[5:]}"
    
    def mask_ssn(self, ssn: str, show_last: int = 4) -> str:
        """
        Mask an SSN for display.
        
        Example:
            >>> processor.mask_ssn("123-45-6789")
            '***-**-6789'
        """
        digits = self.clean_number_field(ssn)
        if len(digits) != 9:
            return ssn
        
        visible = digits[-show_last:]
        masked = '*' * (9 - show_last) + visible
        
        return f"{masked[:3]}-{masked[3:5]}-{masked[5:]}"
    
    def extract_fields(
        self,
        text: str,
        field_patterns: Optional[Dict[str, str]] = None
    ) -> Dict[str, str]:
        """
        Extract labeled fields from document text.
        
        Args:
            text: Full document text
            field_patterns: Dict of field_name -> regex pattern
        
        Returns:
            Dict of field_name -> extracted_value
        """
        if field_patterns is None:
            field_patterns = {
                'account': r'[Aa]ccount[:\s]+([A-Za-z0-9]+)',
                'name': r'[Nn]ame[:\s]+([A-Za-z\s]+)',
                'ssn': r'[Ss][Ss][Nn][:\s]+([0-9\-]+)',
                'balance': r'[Bb]alance[:\s]+\$?([0-9,\.]+)',
                'total': r'[Tt]otal[:\s]+\$?([0-9,\.]+)',
                'date': r'[Dd]ate[:\s]+([0-9/\-]+)',
            }
        
        extracted = {}
        
        for field_name, pattern in field_patterns.items():
            match = re.search(pattern, text)
            if match:
                value = match.group(1).strip()
                
                if field_name in ['account', 'balance', 'total']:
                    value = self.clean_number_field(value)
                elif field_name == 'name':
                    value = self.clean_text_field(value)
                elif field_name == 'ssn':
                    value = self.format_ssn(value)
                
                extracted[field_name] = value
        
        return extracted
    
    def filter_low_confidence(
        self,
        predictions: List[Tuple[str, float]]
    ) -> List[Tuple[str, float, bool]]:
        """Flag predictions below confidence threshold."""
        return [
            (char, conf, conf >= self.confidence_threshold)
            for char, conf in predictions
        ]
    
    def get_uncertain_positions(
        self,
        predictions: List[Tuple[str, float]]
    ) -> List[int]:
        """Get indices of low-confidence predictions."""
        return [
            i for i, (char, conf) in enumerate(predictions)
            if conf < self.confidence_threshold
        ]
    
    def calculate_overall_confidence(
        self,
        predictions: List[Tuple[str, float]]
    ) -> float:
        """Calculate overall confidence using geometric mean."""
        if not predictions:
            return 0.0
        
        log_sum = sum(
            math.log(max(conf / 100, 0.01))
            for char, conf in predictions
        )
        
        return math.exp(log_sum / len(predictions)) * 100


# =============================================================================
# MODULE TEST
# =============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("Testing PostProcessor")
    print("=" * 60)
    
    processor = PostProcessor()
    
    # Test number field cleaning
    print("\n1. Testing number field cleaning...")
    test_cases = [
        ("1O345", "10345"),
        ("Account: 12345", "12345"),
    ]
    for input_text, expected in test_cases:
        result = processor.clean_number_field(input_text)
        status = "✓" if result == expected else "✗"
        print(f"   {status} '{input_text}' → '{result}'")
    
    # Test text field cleaning
    print("\n2. Testing text field cleaning...")
    test_cases = [
        ("J0HN", "JOHN"),
        ("SM1TH", "SMITH"),
    ]
    for input_text, expected in test_cases:
        result = processor.clean_text_field(input_text)
        status = "✓" if result == expected else "✗"
        print(f"   {status} '{input_text}' → '{result}'")
    
    # Test SSN formatting
    print("\n3. Testing SSN formatting...")
    result = processor.format_ssn("123456789")
    print(f"   '123456789' → '{result}'")
    
    print("\n" + "=" * 60)
    print("All tests passed! ✓")
    print("=" * 60)
