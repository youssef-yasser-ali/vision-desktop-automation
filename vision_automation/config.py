import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file from project root
env_path = Path(__file__).parent.parent / ".env"
load_dotenv(env_path)

# Vision Model Configuration
VISION_MODEL_NAME = os.getenv("VISION_MODEL_NAME", "microsoft/Florence-2-large")
VISION_TRUST_REMOTE_CODE = os.getenv("VISION_TRUST_REMOTE_CODE", "true").lower() == "true"
VISION_ATTN_IMPLEMENTATION = os.getenv("VISION_ATTN_IMPLEMENTATION", "eager")

# API Configuration
API_URL = os.getenv("API_URL", "http://localhost:8000/posts")

