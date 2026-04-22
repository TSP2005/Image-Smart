"""
Vision Module - Image Description using Groq Vision API
Uses Groq LLaMA Vision Scout for detailed image understanding
"""

import logging
import base64
from typing import Optional, Dict
from pathlib import Path
from groq import Groq
from PIL import Image
import io

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VisionProcessor:
    """Generate image descriptions using Groq Vision API"""
    
    def __init__(self, api_key: str, model: str = "meta-llama/llama-4-scout-17b-16e-instruct"):
        """
        Initialize Vision processor
        
        Args:
            api_key: Groq API key
            model: Vision model name
        """
        self.client = Groq(api_key=api_key)
        self.model = model
        logger.info(f"Vision Processor initialized with model: {model}")
    
    def _encode_image(self, image_path: str) -> str:
        """
        Encode image to base64 string
        
        Args:
            image_path: Path to image file
            
        Returns:
            Base64 encoded string
        """
        try:
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode('utf-8')
        except Exception as e:
            logger.error(f"Error encoding image: {e}")
            raise
    
    def _encode_pil_image(self, image: Image.Image) -> str:
        """
        Encode PIL Image to base64 string
        
        Args:
            image: PIL Image object
            
        Returns:
            Base64 encoded string
        """
        try:
            buffer = io.BytesIO()
            image.save(buffer, format='PNG')
            return base64.b64encode(buffer.getvalue()).decode('utf-8')
        except Exception as e:
            logger.error(f"Error encoding PIL image: {e}")
            raise
    
    def describe_image(self, image_path: str, prompt: Optional[str] = None) -> Dict[str, any]:
        """
        Generate detailed description of image
        
        Args:
            image_path: Path to image file
            prompt: Custom prompt (optional)
            
        Returns:
            Dictionary containing:
                - description: Image description
                - success: Boolean indicating success
                - error: Error message if failed
        """
        try:
            # Encode image
            base64_image = self._encode_image(image_path)
            logger.info(f"Generating description for: {image_path}")
            
            # Default prompt for detailed description
            if not prompt:
                prompt = """Provide a detailed, comprehensive description of this image. Include:
1. Main objects and items visible
2. Number of people (if any)
3. Any visible text or numbers
4. Scene context and setting
5. Important details, brands, or entities
6. Overall composition and layout

Be specific and factual. This description will be used for search and retrieval."""
            
            # Call Groq Vision API
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": prompt
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}"
                                }
                            }
                        ]
                    }
                ],
                temperature=0.3,  # Lower temperature for more factual descriptions
                max_tokens=1024
            )
            
            description = response.choices[0].message.content
            
            result = {
                'description': description,
                'success': True,
                'error': None
            }
            
            logger.info(f"Description generated successfully ({len(description)} chars)")
            return result
            
        except Exception as e:
            logger.error(f"Vision API failed: {e}")
            return {
                'description': '',
                'success': False,
                'error': str(e)
            }
    
    def describe_pil_image(self, image: Image.Image, prompt: Optional[str] = None) -> Dict[str, any]:
        """
        Generate description from PIL Image object
        
        Args:
            image: PIL Image object
            prompt: Custom prompt (optional)
            
        Returns:
            Dictionary with description results
        """
        try:
            # Encode image
            base64_image = self._encode_pil_image(image)
            logger.info("Generating description for PIL image")
            
            # Default prompt
            if not prompt:
                prompt = """Provide a detailed, comprehensive description of this image. Include:
1. Main objects and items visible
2. Number of people (if any)
3. Any visible text or numbers
4. Scene context and setting
5. Important details, brands, or entities
6. Overall composition and layout

Be specific and factual. This description will be used for search and retrieval."""
            
            # Call Groq Vision API
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": prompt
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}"
                                }
                            }
                        ]
                    }
                ],
                temperature=0.3,
                max_tokens=1024
            )
            
            description = response.choices[0].message.content
            
            result = {
                'description': description,
                'success': True,
                'error': None
            }
            
            logger.info(f"Description generated successfully ({len(description)} chars)")
            return result
            
        except Exception as e:
            logger.error(f"Vision API failed: {e}")
            return {
                'description': '',
                'success': False,
                'error': str(e)
            }
    
    def count_objects(self, image_path: str, object_type: str) -> Dict[str, any]:
        """
        Count specific objects in image
        
        Args:
            image_path: Path to image file
            object_type: Type of object to count
            
        Returns:
            Dictionary with count results
        """
        try:
            base64_image = self._encode_image(image_path)
            
            prompt = f"Count the number of {object_type} visible in this image. Return ONLY the integer count, nothing else."
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": prompt
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}"
                                }
                            }
                        ]
                    }
                ],
                temperature=0.1,  # Very low temperature for counting
                max_tokens=10
            )
            
            count_str = response.choices[0].message.content.strip()
            
            # Try to extract integer
            try:
                count = int(count_str)
            except:
                # Try to find first number in response
                import re
                numbers = re.findall(r'\d+', count_str)
                count = int(numbers[0]) if numbers else 0
            
            result = {
                'count': count,
                'object_type': object_type,
                'success': True,
                'error': None
            }
            
            logger.info(f"Counted {count} {object_type}")
            return result
            
        except Exception as e:
            logger.error(f"Count failed: {e}")
            return {
                'count': 0,
                'object_type': object_type,
                'success': False,
                'error': str(e)
            }


def test_vision():
    """Test vision functionality (requires API key)"""
    import os
    from dotenv import load_dotenv
    
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    
    if not api_key:
        print("GROQ_API_KEY not found in environment")
        return
    
    processor = VisionProcessor(api_key=api_key)
    print("Vision processor initialized successfully")


if __name__ == "__main__":
    test_vision()
