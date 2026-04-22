"""
Configuration management for Multimodal RAG System
Centralized configuration for API keys, models, paths, and system parameters
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Project root directory
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = PROJECT_ROOT / "logs"

# Create directories if they don't exist
DATA_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

# ==================== API Configuration ====================

# Groq API
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"  # Updated: LLaMA 4 Scout for vision
GROQ_CHAT_MODEL = "llama-3.3-70b-versatile"  # LLaMA 3.3 for chat and summarization

# ==================== Model Configuration ====================

# Embedding Model (CPU-optimized)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# ==================== Database Configuration ====================

# ChromaDB
CHROMA_DB_PATH = str(DATA_DIR / "chromadb")
COLLECTION_NAME = "multimodal_images"

# ==================== Token Limits ====================

MAX_CONTEXT_TOKENS = 1500
COMPRESSED_SUMMARY_MIN_TOKENS = 150
COMPRESSED_SUMMARY_MAX_TOKENS = 250

# ==================== OCR Configuration ====================

# Tesseract configuration
TESSERACT_CMD = r"C:\Users\TammaPranavMAQSoftwa\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"
TESSERACT_CONFIG = '--oem 3 --psm 6'  # OEM 3: Default, PSM 6: Assume uniform block of text

# ==================== System Prompts ====================

STRUCTURED_SUMMARY_PROMPT = """You are an expert image analyst. Analyze the following image information and create a structured JSON summary.

OCR Text: {ocr_text}

Image Description: {image_description}

Generate a JSON object with the following fields:
- key_objects: Array of main objects/items visible in the image
- people_count: Integer count of people visible (0 if none)
- visible_text_summary: Brief summary of any visible text
- scene_context: Brief description of the overall scene/setting
- important_numbers: Array of any significant numbers visible
- important_entities: Array of important entities (brands, names, etc.)

Respond ONLY with valid JSON. Be precise with counts. If unsure about a count, use the description to make the best estimate.

Example:
{{
  "key_objects": ["laptop", "coffee cup", "notebook"],
  "people_count": 2,
  "visible_text_summary": "Company logo and meeting agenda visible",
  "scene_context": "Office meeting or workspace",
  "important_numbers": [2024, 15],
  "important_entities": ["Microsoft", "Q4 Report"]
}}

JSON:"""

COMPRESSED_SUMMARY_PROMPT = """You are an expert at creating concise, information-dense summaries optimized for semantic search and retrieval.

OCR Text: {ocr_text}

Image Description: {image_description}

Create a compressed summary (150-250 tokens) that:
1. Captures all essential visual and textual information
2. Includes key objects, people count, visible text, scene context
3. Mentions important numbers, entities, and brands
4. Uses clear, searchable language
5. Optimizes for semantic retrieval

Be factual and precise. This summary will be used for embedding and retrieval.

Compressed Summary:"""

CHATBOT_SYSTEM_PROMPT = """You are an intelligent image analysis assistant. You help users understand and retrieve information from images they've uploaded.

Your responses should be:
- Accurate and factual (based on provided context)
- Concise and clear
- Helpful and friendly

When answering:
- For COUNT questions: Use the exact numbers from structured data
- For TEXT questions: Quote the relevant OCR text
- For CONTEXTUAL questions: Use the scene description
- If unsure, say so clearly

Never hallucinate or guess information not present in the context."""

# ==================== Intent Classification Keywords ====================

COUNT_KEYWORDS = [
    "how many", "count", "number of", "total", "quantity",
    "how much", "amount of"
]

TEXT_KEYWORDS = [
    "what does the text say", "what text", "read the text",
    "what is written", "visible text", "text content", "words visible"
]

CONTEXTUAL_KEYWORDS = [
    "what is happening", "describe", "what's in", "scene",
    "context", "situation", "what kind of", "type of"
]

# ==================== Logging Configuration ====================

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_FILE = LOGS_DIR / "multimodal_rag.log"

# ==================== Validation ====================

def validate_config():
    """Validate critical configuration"""
    errors = []
    
    if not GROQ_API_KEY:
        errors.append("GROQ_API_KEY not set. Please set it in .env file")
    
    if errors:
        return False, errors
    
    return True, []

# ==================== Helper Functions ====================

def get_config_summary():
    """Get configuration summary for logging"""
    return {
        "project_root": str(PROJECT_ROOT),
        "data_dir": str(DATA_DIR),
        "groq_vision_model": GROQ_VISION_MODEL,
        "groq_chat_model": GROQ_CHAT_MODEL,
        "embedding_model": EMBEDDING_MODEL,
        "chroma_db_path": CHROMA_DB_PATH,
        "max_context_tokens": MAX_CONTEXT_TOKENS,
    }
