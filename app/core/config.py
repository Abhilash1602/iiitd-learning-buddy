import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

VALID_INTENTS = {
    "academic_query",
    "career_query",
    "pathway_query",
    "regulation_query",
    "mixed_query",
    "general_query",
}

# Tracks the advisor supports. Keys are program scopes used by the rule registry.
SPECIALIZATIONS = {
    "CSE_GEN": "M.Tech CSE (General)",
    "CSE_AI": "M.Tech CSE (AI Specialization)",
    "MTECH_RESEARCH_CSE": "M.Tech CSE (Research)",
}
DEFAULT_PROGRAM_SCOPE = os.getenv("DEFAULT_PROGRAM_SCOPE", "CSE_GEN")


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _path_env(name: str, default: Path) -> Path:
    value = _env(name)
    path = Path(value) if value else default
    return path if path.is_absolute() else PROJECT_ROOT / path


class Settings:
    APP_NAME = "IIITD Learning Pathway Advisor"

    # ---- Language model -------------------------------------------------
    # ollama            : local Ollama server (default, private)
    # openai_compatible : any OpenAI-compatible endpoint (OpenAI, Groq, NVIDIA NIM,
    #                     xAI, OpenRouter, vLLM, LM Studio, Anthropic's OpenAI SDK
    #                     compatibility endpoint, ...). Set LLM_BASE_URL + LLM_API_KEY.
    # nvidia / grok     : legacy aliases of openai_compatible with preset base URLs.
    LLM_PROVIDER = _env("LLM_PROVIDER", "ollama").lower()
    REQUEST_TIMEOUT = int(_env("REQUEST_TIMEOUT", "300"))
    LLM_TEMPERATURE = float(_env("LLM_TEMPERATURE", "0.2"))
    LLM_MAX_TOKENS = int(_env("LLM_MAX_TOKENS", "2048"))
    LLM_JSON_RETRIES = int(_env("LLM_JSON_RETRIES", "1"))

    OLLAMA_BASE_URL = _env("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL = _env("OLLAMA_MODEL", "qwen3.5:4b")
    OLLAMA_NUM_CTX = int(_env("OLLAMA_NUM_CTX", "8192"))
    OLLAMA_KEEP_ALIVE = _env("OLLAMA_KEEP_ALIVE", "30m")

    LLM_BASE_URL = _env("LLM_BASE_URL")
    LLM_API_KEY = _env("LLM_API_KEY")
    LLM_MODEL = _env("LLM_MODEL")

    # Optional per-role model overrides (fall back to the provider's model).
    # Lets a small fast model plan while a stronger one writes the final answer.
    PLANNER_MODEL = _env("PLANNER_MODEL")
    ANALYZER_MODEL = _env("ANALYZER_MODEL")
    SYNTHESIZER_MODEL = _env("SYNTHESIZER_MODEL")

    # Legacy provider settings, still honoured.
    GROK_API_KEY = _env("GROK_API_KEY")
    GROK_BASE_URL = _env("GROK_BASE_URL", "https://api.x.ai/v1")
    GROK_MODEL = _env("GROK_MODEL", "grok-2-latest")
    NVIDIA_API_KEY = _env("NVIDIA_API_KEY")
    NVIDIA_BASE_URL = _env("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
    NVIDIA_MODEL = _env("NVIDIA_MODEL", "qwen/qwen2.5-7b-instruct")

    # ---- Embeddings -----------------------------------------------------
    # sentence_transformers : in-process all-MiniLM-L6-v2 (needs requirements-ml.txt)
    # ollama                : Ollama /api/embed (used by the Docker bundle)
    EMBEDDING_PROVIDER = _env("EMBEDDING_PROVIDER", "ollama").lower()
    EMBEDDING_MODEL = _env("EMBEDDING_MODEL", "")

    # ---- Stores ---------------------------------------------------------
    NEO4J_URI = _env("NEO4J_URI", "bolt://localhost:7687")
    NEO4J_USER = _env("NEO4J_USER")
    NEO4J_PASSWORD = _env("NEO4J_PASSWORD")
    NEO4J_ENABLED = _env("NEO4J_ENABLED", "true").lower() not in {"0", "false", "no"}

    CHROMA_DIR = _path_env("CHROMA_DIR", PROJECT_ROOT / "chroma_db")
    SESSION_DB_PATH = _path_env("SESSION_DB_PATH", PROJECT_ROOT / "data" / "memory" / "session_memory.db")
    KNOWLEDGE_PACK_DIR = _path_env("KNOWLEDGE_PACK_DIR", PROJECT_ROOT / "knowledge_pack")
    SESSION_TTL_DAYS = int(_env("SESSION_TTL_DAYS", "30"))

    # ---- Transcript reading ---------------------------------------------
    # Optional vision model in Ollama for scanned transcripts (text-layer PDFs
    # are parsed without any model). Empty disables the vision fallback.
    VISION_MODEL = _env("VISION_MODEL", "")

    # ---- Decision agent ("LLM-as-Jev") ----------------------------------
    # auto           : Jev if JEV_API_KEY is set, else local logprobs
    # local_logprobs : local model, next-token probabilities of option letters (private)
    # local_sampling : local model, N constrained samples (for servers without logprobs)
    # jev            : TypeSafe Jev decision model (cloud; minimised context only)
    DECISION_BACKEND = _env("DECISION_BACKEND", "auto").lower()
    DECISION_MODEL = _env("DECISION_MODEL", "")
    DECISION_CONFIDENCE_THRESHOLD = float(_env("DECISION_CONFIDENCE_THRESHOLD", "0.6"))
    JEV_API_KEY = _env("JEV_API_KEY")
    JEV_DECISIONS_URL = _env("JEV_DECISIONS_URL", "https://api.aimlapi.com/v1/decisions")
    JEV_MODEL = _env("JEV_MODEL", "typesafe/jev")


settings = Settings()
