"""
OCR Module - Advanced Multi-Channel, Multi-Angle Text Extraction
Uses Tesseract OCR with rotation and color channel preprocessing for maximum accuracy
"""

import logging
from typing import Optional, Dict
from pathlib import Path
import pytesseract
from PIL import Image
import cv2
import numpy as np
import re
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OCRProcessor:
    """Process images and extract text using advanced multi-channel, multi-angle OCR"""
    
    def __init__(self, tesseract_cmd: Optional[str] = None, config: str = '--oem 3 --psm 6'):
        """
        Initialize OCR processor
        
        Args:
            tesseract_cmd: Path to tesseract executable (if not in PATH)
            config: Tesseract configuration string
        """
        # Hardcoded Tesseract path for Windows
        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
        else:
            pytesseract.pytesseract.tesseract_cmd = r"C:\Users\TammaPranavMAQSoftwa\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"
        
        # Set tessdata path
        os.environ["TESSDATA_PREFIX"] = r"C:\Users\TammaPranavMAQSoftwa\AppData\Local\Programs\Tesseract-OCR\tessdata"
        
        self.config = config
        logger.info(f"Advanced OCR Processor initialized with config: {config}")
        logger.info(f"Tesseract path: {pytesseract.pytesseract.tesseract_cmd}")
    
    # ================ PREPROCESSING METHODS ================
    
    def preprocess_gray(self, image: np.ndarray) -> np.ndarray:
        """Apply grayscale preprocessing with Otsu's thresholding"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh
    
    def extract_red(self, image: np.ndarray) -> np.ndarray:
        """Extract and threshold red channel"""
        red = image[:, :, 2]
        _, thresh = cv2.threshold(red, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh
    
    def extract_blue(self, image: np.ndarray) -> np.ndarray:
        """Extract and threshold blue channel"""
        blue = image[:, :, 0]
        _, thresh = cv2.threshold(blue, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh
    
    def extract_yellow(self, image: np.ndarray) -> np.ndarray:
        """Extract yellow colors using HSV color space"""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Yellow range in HSV
        lower = np.array([20, 100, 100])
        upper = np.array([35, 255, 255])
        
        mask = cv2.inRange(hsv, lower, upper)
        return mask
    
    def rotate_image(self, image: np.ndarray, angle: int) -> np.ndarray:
        """Rotate image by specified angle"""
        (h, w) = image.shape[:2]
        center = (w // 2, h // 2)
        
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        return cv2.warpAffine(
            image, M, (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE
        )
    
    # ================ OCR EXTRACTION ================
    
    def extract_words(self, image: np.ndarray) -> list:
        """
        Extract words from preprocessed image with confidence filtering
        
        Args:
            image: Preprocessed image (numpy array)
            
        Returns:
            List of extracted words
        """
        try:
            data = pytesseract.image_to_data(
                image,
                config=self.config,
                output_type=pytesseract.Output.DICT
            )
            
            words = []
            
            for i in range(len(data["text"])):
                word = data["text"][i].strip()
                conf = int(data["conf"][i])
                
                # Filter by confidence and validity
                if conf > 30 and word != "":
                    # Skip words that are only special characters
                    if not re.fullmatch(r'[\W_]+', word):
                        words.append(word)
            
            return words
            
        except Exception as e:
            logger.warning(f"Word extraction failed for variant: {e}")
            return []
    
    # ================ MAIN SMART OCR ================
    
    def smart_ocr(self, image_path: str, timeout_seconds: int = 40) -> Dict[str, any]:
        """
        Advanced OCR with multi-angle rotation and multi-channel extraction
        
        Args:
            image_path: Path to image file
            timeout_seconds: Maximum time to wait for OCR (default 30s)
            
        Returns:
            Dictionary with extraction results
        """
        import threading
        
        result = {'timeout': False}
        
        def _ocr_worker():
            """Worker function to run OCR in separate thread"""
            try:
                logger.info(f"Processing image with smart OCR: {image_path}")
                
                # Load image
                img = cv2.imread(image_path)
                
                if img is None:
                    raise ValueError(f"Could not load image: {image_path}")
                
                # Rotation angles (0, 90, 180, 270 degrees)
                angles = [0, 90, 180, 270]
                all_words = []
                
                # Process each rotation
                for angle in angles:
                    rotated = self.rotate_image(img, angle)
                    
                    # Apply different color channel filters
                    versions = [
                        self.preprocess_gray(rotated),
                        self.extract_red(rotated),
                        self.extract_blue(rotated),
                        self.extract_yellow(rotated)
                    ]
                    
                    # Extract words from each version
                    for version in versions:
                        words = self.extract_words(version)
                        all_words.extend(words)
                
                # Remove duplicates (case insensitive)
                seen = set()
                final_words = []
                
                for word in all_words:
                    if word.lower() not in seen:
                        seen.add(word.lower())
                        final_words.append(word)
                
                # Combine to final text
                final_text = " ".join(final_words)
                
                # Calculate average confidence (approximation based on unique words)
                confidence = min(100, len(final_words) * 5)  # Simple heuristic
                
                result.update({
                    'text': final_text,
                    'confidence': confidence,
                    'success': True,
                    'error': None,
                    'total_words': len(final_words),
                    'angles_processed': len(angles),
                    'channels_processed': 4
                })
                
                logger.info(f"Smart OCR completed: {len(final_words)} unique words extracted")
                
            except Exception as e:
                logger.error(f"Smart OCR failed: {e}")
                result.update({
                    'text': '',
                    'confidence': 0,
                    'success': False,
                    'error': str(e)
                })
        
        # Run OCR in thread with timeout
        thread = threading.Thread(target=_ocr_worker)
        thread.daemon = True
        thread.start()
        thread.join(timeout=timeout_seconds)
        
        if thread.is_alive():
            # Timeout occurred
            logger.warning(f"OCR timeout after {timeout_seconds} seconds")
            return {
                'text': '',
                'confidence': 0,
                'success': False,
                'error': f'OCR timeout after {timeout_seconds} seconds',
                'timeout': True
            }
        
        # Check if result was updated
        if 'success' in result:
            return result
        else:
            return {
                'text': '',
                'confidence': 0,
                'success': False,
                'error': 'OCR completed but no result returned'
            }
    
    # ================ PUBLIC API ================
    
    def extract_text(self, image_path: str, preprocess: bool = True) -> Dict[str, any]:
        """
        Extract text from image using smart multi-channel OCR
        
        Args:
            image_path: Path to image file
            preprocess: Ignored (always uses smart OCR)
            
        Returns:
            Dictionary containing extraction results
        """
        return self.smart_ocr(image_path)
    
    def extract_text_from_pil(self, image: Image.Image, preprocess: bool = True) -> Dict[str, any]:
        """
        Extract text from PIL Image object
        
        Args:
            image: PIL Image object
            preprocess: Ignored (always uses smart OCR)
            
        Returns:
            Dictionary with extraction results
        """
        try:
            # Save PIL image temporarily
            import tempfile
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                image.save(tmp.name)
                tmp_path = tmp.name
            
            # Process with smart OCR
            result = self.smart_ocr(tmp_path)
            
            # Cleanup
            os.unlink(tmp_path)
            
            return result
            
        except Exception as e:
            logger.error(f"PIL OCR extraction failed: {e}")
            return {
                'text': '',
                'confidence': 0,
                'success': False,
                'error': str(e)
            }


def test_ocr():
    """Test OCR functionality"""
    processor = OCRProcessor()
    
    # Test with a sample image (if exists)
    test_image = "test_image.jpg"
    
    if os.path.exists(test_image):
        result = processor.extract_text(test_image)
        print(f"\nExtracted text: {result['text']}")
        print(f"Confidence: {result['confidence']:.2f}%")
        print(f"Total words: {result.get('total_words', 0)}")
        print(f"Success: {result['success']}")
    else:
        print("Smart OCR processor initialized successfully")
        print("Create a test image to verify functionality")


if __name__ == "__main__":
    test_ocr()
