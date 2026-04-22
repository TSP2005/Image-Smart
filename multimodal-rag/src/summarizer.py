"""
Summarizer Module - Dual Summary Generation
Generates both structured JSON summaries and compressed text summaries
"""

import logging
import json
from typing import Dict, Optional
from groq import Groq
import tiktoken

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SummarizerProcessor:
    """Generate structured and compressed summaries for efficient storage and retrieval"""
    
    def __init__(self, api_key: str, model: str = "llama-3.3-70b-versatile"):
        """
        Initialize Summarizer processor
        
        Args:
            api_key: Groq API key
            model: LLM model for summarization
        """
        self.client = Groq(api_key=api_key)
        self.model = model
        
        # Initialize tokenizer for token counting
        try:
            self.tokenizer = tiktoken.encoding_for_model("gpt-3.5-turbo")
        except:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
        
        logger.info(f"Summarizer initialized with model: {model}")
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text"""
        return len(self.tokenizer.encode(text))
    
    def generate_structured_summary(
        self, 
        ocr_text: str, 
        image_description: str,
        custom_prompt: Optional[str] = None
    ) -> Dict[str, any]:
        """
        Generate structured JSON summary
        
        Args:
            ocr_text: Text extracted from OCR
            image_description: Description from vision model
            custom_prompt: Custom prompt (optional)
            
        Returns:
            Dictionary containing:
                - structured_summary: Parsed JSON object
                - structured_summary_json: JSON string
                - success: Boolean
                - error: Error message if failed
        """
        try:
            # Default structured summary prompt
            if not custom_prompt:
                from config import STRUCTURED_SUMMARY_PROMPT
                prompt = STRUCTURED_SUMMARY_PROMPT.format(
                    ocr_text=ocr_text or "No text detected",
                    image_description=image_description or "No description available"
                )
            else:
                prompt = custom_prompt
            
            logger.info("Generating structured summary...")
            
            # Call LLM
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert at analyzing images and creating structured JSON summaries. Always respond with valid JSON only."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.2,
                max_tokens=512
            )
            
            json_str = response.choices[0].message.content.strip()
            
            # Remove markdown code blocks if present
            if json_str.startswith("```"):
                json_str = json_str.split("```")[1]
                if json_str.startswith("json"):
                    json_str = json_str[4:]
                json_str = json_str.strip()
            
            # Parse JSON
            structured_data = json.loads(json_str)
            
            # Validate required fields
            required_fields = [
                'key_objects', 'people_count', 'visible_text_summary',
                'scene_context', 'important_numbers', 'important_entities'
            ]
            
            for field in required_fields:
                if field not in structured_data:
                    structured_data[field] = [] if field != 'people_count' and field != 'visible_text_summary' and field != 'scene_context' else (0 if field == 'people_count' else "")
            
            result = {
                'structured_summary': structured_data,
                'structured_summary_json': json.dumps(structured_data, indent=2),
                'success': True,
                'error': None
            }
            
            logger.info(f"Structured summary generated: {structured_data.get('people_count', 0)} people, {len(structured_data.get('key_objects', []))} key objects")
            return result
            
        except json.JSONDecodeError as e:
            logger.error(f"JSON parsing failed: {e}")
            logger.error(f"Raw response: {json_str}")
            
            # Return default structure
            default_data = {
                'key_objects': [],
                'people_count': 0,
                'visible_text_summary': ocr_text[:200] if ocr_text else "",
                'scene_context': image_description[:200] if image_description else "",
                'important_numbers': [],
                'important_entities': []
            }
            
            return {
                'structured_summary': default_data,
                'structured_summary_json': json.dumps(default_data, indent=2),
                'success': False,
                'error': f"JSON parsing failed: {str(e)}"
            }
            
        except Exception as e:
            logger.error(f"Structured summary generation failed: {e}")
            
            default_data = {
                'key_objects': [],
                'people_count': 0,
                'visible_text_summary': "",
                'scene_context': "",
                'important_numbers': [],
                'important_entities': []
            }
            
            return {
                'structured_summary': default_data,
                'structured_summary_json': json.dumps(default_data, indent=2),
                'success': False,
                'error': str(e)
            }
    
    def generate_compressed_summary(
        self,
        ocr_text: str,
        image_description: str,
        min_tokens: int = 150,
        max_tokens: int = 250,
        custom_prompt: Optional[str] = None
    ) -> Dict[str, any]:
        """
        Generate compressed summary optimized for embeddings
        
        Args:
            ocr_text: Text extracted from OCR
            image_description: Description from vision model
            min_tokens: Minimum token count
            max_tokens: Maximum token count
            custom_prompt: Custom prompt (optional)
            
        Returns:
            Dictionary with compressed summary results
        """
        try:
            # Default compressed summary prompt
            if not custom_prompt:
                from config import COMPRESSED_SUMMARY_PROMPT
                prompt = COMPRESSED_SUMMARY_PROMPT.format(
                    ocr_text=ocr_text or "No text detected",
                    image_description=image_description or "No description available"
                )
            else:
                prompt = custom_prompt
            
            logger.info("Generating compressed summary...")
            
            # Call LLM
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert at creating concise, information-dense summaries optimized for semantic search."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.3,
                max_tokens=max_tokens * 2  # Give some buffer
            )
            
            compressed = response.choices[0].message.content.strip()
            
            # Count tokens
            token_count = self.count_tokens(compressed)
            
            result = {
                'compressed_summary': compressed,
                'token_count': token_count,
                'within_limit': min_tokens <= token_count <= max_tokens,
                'success': True,
                'error': None
            }
            
            logger.info(f"Compressed summary generated: {token_count} tokens")
            return result
            
        except Exception as e:
            logger.error(f"Compressed summary generation failed: {e}")
            
            # Fallback: simple concatenation
            fallback = f"{image_description[:500]} {ocr_text[:300]}".strip()
            
            return {
                'compressed_summary': fallback,
                'token_count': self.count_tokens(fallback),
                'within_limit': False,
                'success': False,
                'error': str(e)
            }
    
    def generate_dual_summaries(
        self,
        ocr_text: str,
        image_description: str
    ) -> Dict[str, any]:
        """
        Generate both structured and compressed summaries
        
        Args:
            ocr_text: Text extracted from OCR
            image_description: Description from vision model
            
        Returns:
            Dictionary with both summaries
        """
        logger.info("Generating dual summaries...")
        
        # Generate structured summary
        structured_result = self.generate_structured_summary(ocr_text, image_description)
        
        # Generate compressed summary
        compressed_result = self.generate_compressed_summary(ocr_text, image_description)
        
        return {
            'structured_summary': structured_result['structured_summary'],
            'structured_summary_json': structured_result['structured_summary_json'],
            'structured_success': structured_result['success'],
            'structured_error': structured_result['error'],
            
            'compressed_summary': compressed_result['compressed_summary'],
            'compressed_token_count': compressed_result['token_count'],
            'compressed_within_limit': compressed_result['within_limit'],
            'compressed_success': compressed_result['success'],
            'compressed_error': compressed_result['error']
        }


def test_summarizer():
    """Test summarizer functionality (requires API key)"""
    import os
    from dotenv import load_dotenv
    
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    
    if not api_key:
        print("GROQ_API_KEY not found in environment")
        return
    
    processor = SummarizerProcessor(api_key=api_key)
    
    # Test data
    ocr_text = "Meeting Agenda\n1. Q4 Results\n2. 2024 Planning\n3. Budget Review"
    description = "A conference room with 3 people sitting around a table with laptops. A presentation screen shows charts and graphs."
    
    result = processor.generate_dual_summaries(ocr_text, description)
    
    print("\n=== Structured Summary ===")
    print(result['structured_summary_json'])
    
    print("\n=== Compressed Summary ===")
    print(result['compressed_summary'])
    print(f"Tokens: {result['compressed_token_count']}")


if __name__ == "__main__":
    test_summarizer()
