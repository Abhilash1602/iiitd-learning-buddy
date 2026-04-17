import os
from dotenv import load_dotenv

load_dotenv()

VALID_INTENTS = {
    "academic_query",
    "career_query",
    "pathway_query",
    "regulation_query",
    "mixed_query",
    "general_query",
}

class Settings:
    APP_NAME = "IIITD Offline Advisor Backend"

    # Runtime
    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
    REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "300"))

    # Ollama config
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

    # Neo4j config
    NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    NEO4J_USER = os.getenv("NEO4J_USER", "")
    NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

    # Optional cloud fallbacks
    GROK_API_KEY = os.getenv("GROK_API_KEY", "")
    GROK_BASE_URL = os.getenv("GROK_BASE_URL", "https://api.x.ai/v1")
    GROK_MODEL = os.getenv("GROK_MODEL", "grok-2-latest")

    NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
    NVIDIA_BASE_URL = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
    NVIDIA_MODEL = os.getenv("NVIDIA_MODEL", "qwen/qwen2.5-7b-instruct")


settings = Settings()
