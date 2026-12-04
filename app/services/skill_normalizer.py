"""Canonical skill names shared by the knowledge-pack builder and runtime matching.

Resumes, company postings and project descriptions spell the same skill many
ways ("Sickit-Learn", "sklearn", "scikit learn"). Matching on canonical keys is
what makes the deterministic company/project matchers reliable.
"""

from __future__ import annotations

import re
from typing import Iterable

# canonical display name -> aliases (lowercase, compared after cleanup)
_ALIASES: dict[str, list[str]] = {
    "Python": ["python", "python3", "py"],
    "C++": ["c++", "cpp", "c plus plus"],
    "C": ["c", "c language"],
    "Java": ["java", "core java"],
    "JavaScript": ["javascript", "js", "es6"],
    "TypeScript": ["typescript", "ts"],
    "Go": ["go", "golang"],
    "Rust": ["rust"],
    "SQL": ["sql", "mysql", "postgresql", "postgres", "sqlite", "pl/sql", "oracle sql"],
    "NoSQL": ["nosql", "mongodb", "mongo", "cassandra", "redis", "dynamodb"],
    "Machine Learning": ["machine learning", "ml", "scikit-learn", "sklearn", "scikit learn",
                         "sickit-learn", "sickit learn", "xgboost", "lightgbm"],
    "Deep Learning": ["deep learning", "dl", "neural networks", "cnn", "rnn", "lstm"],
    "PyTorch": ["pytorch", "torch"],
    "TensorFlow": ["tensorflow", "tf", "keras"],
    "NLP": ["nlp", "natural language processing", "text mining", "transformers",
            "hugging face", "huggingface", "bert"],
    "LLMs / GenAI": ["llm", "llms", "generative ai", "genai", "gen ai", "langchain", "langgraph",
                     "rag", "prompt engineering", "large language models", "fine-tuning llms"],
    "Computer Vision": ["computer vision", "cv", "opencv", "image processing", "yolo"],
    "Reinforcement Learning": ["reinforcement learning", "rl"],
    "Data Analysis": ["data analysis", "data analytics", "pandas", "numpy", "excel", "eda",
                      "matplotlib", "seaborn", "tableau", "power bi", "powerbi"],
    "Statistics": ["statistics", "probability", "statistical modeling"],
    "Big Data": ["big data", "spark", "pyspark", "hadoop", "kafka", "apache kafka", "hive", "airflow"],
    "Cloud": ["cloud", "aws", "gcp", "azure", "google cloud", "amazon web services"],
    "DevOps": ["devops", "docker", "kubernetes", "k8s", "ci/cd", "jenkins", "terraform",
               "prometheus", "grafana", "prometheus-grafana"],
    "Git": ["git", "github", "gitlab", "version control"],
    "Linux": ["linux", "unix", "bash", "shell scripting"],
    "Web Development": ["web development", "html", "css", "react", "reactjs", "node", "nodejs",
                        "node.js", "django", "flask", "fastapi", "spring", "spring boot", "rest api"],
    "Data Structures & Algorithms": ["dsa", "data structures", "algorithms",
                                     "data structures and algorithms", "competitive programming"],
    "Operating Systems": ["operating systems", "os"],
    "Computer Networks": ["computer networks", "networking", "networks"],
    "Databases": ["dbms", "database management systems", "databases"],
    "Security": ["security", "cybersecurity", "cyber security", "cryptography",
                 "network security", "penetration testing"],
    "Distributed Systems": ["distributed systems", "microservices"],
    "Embedded / Hardware": ["embedded", "embedded systems", "verilog", "vhdl", "fpga", "vivado",
                            "hls", "matlab", "simulink", "arduino", "raspberry pi"],
    "MLOps": ["mlops", "mlflow", "kubeflow", "model deployment"],
    "Graph Databases": ["neo4j", "graph database", "cypher"],
}

_LOOKUP: dict[str, str] = {}
for canonical, aliases in _ALIASES.items():
    _LOOKUP[canonical.lower()] = canonical
    for alias in aliases:
        _LOOKUP[alias] = canonical

_SPLIT_RE = re.compile(r"[,;/|\n•]+|\band\b", re.IGNORECASE)
_CLEAN_RE = re.compile(r"[^a-z0-9+#./ \-]")


def _clean(token: str) -> str:
    token = token.strip().lower()
    token = re.sub(r"\(.*?\)", "", token)
    token = _CLEAN_RE.sub("", token)
    return re.sub(r"\s+", " ", token).strip(" .-")


def canonical_skill(token: str) -> str | None:
    """Return the canonical name for one skill token, or None if unknown."""
    cleaned = _clean(token)
    if not cleaned:
        return None
    if cleaned in _LOOKUP:
        return _LOOKUP[cleaned]
    compact = cleaned.replace("-", " ").replace(".", "")
    return _LOOKUP.get(compact)


def extract_skills(values: Iterable[str] | str | None) -> list[str]:
    """Canonical skills found in free text or a list of tokens (order kept, unique)."""
    if values is None:
        return []
    if isinstance(values, str):
        values = [values]

    found: list[str] = []
    for value in values:
        text = str(value or "")
        tokens = [t for t in _SPLIT_RE.split(text) if t and t.strip()]
        for token in tokens:
            skill = canonical_skill(token)
            if skill and skill not in found:
                found.append(skill)
        # Multi-word aliases inside longer sentences ("experience with deep learning").
        lowered = f" {_clean(text)} "
        for alias, canonical in _LOOKUP.items():
            if len(alias) > 3 and f" {alias} " in lowered and canonical not in found:
                found.append(canonical)
    return found


def all_canonical_skills() -> list[str]:
    return list(_ALIASES)
