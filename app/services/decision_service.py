"""Decision agent: fast, calibrated answers to narrow typed questions ("LLM-as-Jev").

Generators write prose; many advisor steps only need a choice: "Does this resume show ML
project experience?", "Does this excerpt say overloading needs CGPA >= 8?". This service
answers such questions with a probability per option.

Backends
--------
local_logprobs  Default. Ask the local model (Ollama, or an OpenAI-compatible server) to
                answer with one option letter, and read the next-token log-probabilities
                of the letters (softmax over options). One token generated; private.
local_sampling  Fallback when the server returns no logprobs: schema-constrained answer
                sampled N times at temperature 0.8; vote shares (+0.5 smoothing).
jev             Optional: TypeSafe's Jev decision model via a decisions endpoint
                (JEV_API_KEY + JEV_DECISIONS_URL). Only the question and a minimised context
                are sent; never raw documents.
"""

from __future__ import annotations

import json
import logging
import math
import string
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import requests

from app.core.config import settings
from app.services import llm_service

logger = logging.getLogger(__name__)

LETTERS = string.ascii_uppercase
SYSTEM_PROMPT = (
    "You are a decision model. Read the context and the question, then answer with the single "
    "letter of the best option. Output only the letter."
)


@dataclass
class Decision:
    choice: str
    probabilities: dict[str, float]
    confidence: float
    backend: str
    latency_ms: int
    options: list[str] = field(default_factory=list)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _context_text(context: Any, limit: int = 6000) -> str:
    if context is None:
        return ""
    text = context if isinstance(context, str) else json.dumps(context, ensure_ascii=False, default=str)
    return text[:limit]


def build_prompt(question: str, options: Sequence[str], context: Any = None) -> str:
    lines = []
    ctx = _context_text(context)
    if ctx:
        lines += ["Context:", ctx, ""]
    lines += [f"Question: {question}", "Options:"]
    lines += [f"{LETTERS[i]}) {option}" for i, option in enumerate(options)]
    lines += ["", "Answer with one letter."]
    return "\n".join(lines)


def _normalize(scores: dict[str, float], options: Sequence[str]) -> dict[str, float]:
    total = sum(scores.values())
    if total <= 0:
        return {o: round(1 / len(options), 4) for o in options}
    return {o: round(scores.get(o, 0.0) / total, 4) for o in options}


def probabilities_from_top_logprobs(top: list[dict[str, Any]], options: Sequence[str]) -> dict[str, float] | None:
    """Softmax over option letters found among the first generated token's top candidates."""
    letter_to_option = {LETTERS[i]: o for i, o in enumerate(options)}
    mass: dict[str, float] = {}
    for candidate in top or []:
        token = str(candidate.get("token", "")).strip().strip("().:").upper()
        option = letter_to_option.get(token)
        if option is not None:
            mass[option] = mass.get(option, 0.0) + math.exp(float(candidate.get("logprob", -100)))
    if not mass:
        return None
    # Options absent from the top-k get a small floor so nothing is exactly 0.
    floor = min(mass.values()) * 0.01
    return _normalize({o: mass.get(o, floor) for o in options}, options)


def _first_token_top(data: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Extract top_logprobs of the first token from an Ollama or OpenAI-style response."""
    logprobs = data.get("logprobs")
    if isinstance(logprobs, list) and logprobs:  # Ollama /api/chat
        first = logprobs[0]
        return first.get("top_logprobs") or [first]
    choices = data.get("choices") or []
    if choices:  # OpenAI chat completions
        content = ((choices[0].get("logprobs") or {}).get("content")) or []
        if content:
            return content[0].get("top_logprobs") or [content[0]]
    return None


def _local_logprobs(question: str, options: Sequence[str], context: Any, model: str | None) -> dict[str, float] | None:
    config = llm_service.resolve_provider("planner")
    prompt = build_prompt(question, options, context)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    if config.kind == "ollama":
        payload = {
            "model": model or settings.DECISION_MODEL or config.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "keep_alive": settings.OLLAMA_KEEP_ALIVE,
            "logprobs": True,
            "top_logprobs": min(20, max(5, len(options) + 3)),
            "options": {"temperature": 0, "num_predict": 1, "num_ctx": settings.OLLAMA_NUM_CTX},
        }
        data = llm_service._ollama_post(config, payload).json()
    else:
        response = requests.post(
            f"{config.base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {config.api_key}"} if config.api_key else {},
            json={"model": model or settings.DECISION_MODEL or config.model, "messages": messages,
                  "max_tokens": 1, "temperature": 0, "logprobs": True,
                  "top_logprobs": min(20, max(5, len(options) + 3))},
            timeout=settings.REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        data = response.json()
    top = _first_token_top(data)
    return probabilities_from_top_logprobs(top, options) if top else None


def _local_sampling(question: str, options: Sequence[str], context: Any, samples: int) -> dict[str, float]:
    letters = [LETTERS[i] for i in range(len(options))]
    schema = {"type": "object", "properties": {"answer": {"type": "string", "enum": letters}},
              "required": ["answer"]}
    prompt = build_prompt(question, options, context) + '\nReturn JSON: {"answer": "<letter>"}'
    votes = {o: 0.5 for o in options}  # add-half smoothing
    for _ in range(samples):
        try:
            result = llm_service.call_llm_json(prompt, SYSTEM_PROMPT, role="planner", schema=schema,
                                               temperature=0.8)
            letter = str(result.get("answer", "")).strip().upper()[:1]
            if letter in letters:
                votes[options[letters.index(letter)]] += 1
        except llm_service.LLMError:
            continue
    return _normalize(votes, options)


def _jev(question: str, options: Sequence[str], context: Any) -> dict[str, float]:
    """TypeSafe Jev via a decisions endpoint (AIML/OpenRouter-style gateway schema)."""
    yes_no = [o.lower() for o in options] == ["yes", "no"]
    spec: dict[str, Any] = {"type": "noul", "instructions": question} if yes_no else {
        "type": "choice", "instructions": question, "criteria": {o: None for o in options}}
    response = requests.post(
        settings.JEV_DECISIONS_URL,
        headers={"Authorization": f"Bearer {settings.JEV_API_KEY}", "Content-Type": "application/json"},
        json={"model": settings.JEV_MODEL, "state": _context_text(context, 20000) or "(no context)",
              "questions": {"q": spec}},
        timeout=30,
    )
    response.raise_for_status()
    answer = (response.json().get("answers") or {}).get("q") or {}
    if yes_no:
        p_yes = float(answer.get("noul", 0.5))
        return {options[0]: round(p_yes, 4), options[1]: round(1 - p_yes, 4)}
    probs = answer.get("probabilities") or {}
    return _normalize({o: float(probs.get(o, 0.0)) for o in options}, options)


def active_backend() -> str:
    preferred = (settings.DECISION_BACKEND or "auto").lower()
    if preferred == "jev" or (preferred == "auto" and settings.JEV_API_KEY):
        return "jev" if settings.JEV_API_KEY else "local_logprobs"
    return "local_sampling" if preferred == "local_sampling" else "local_logprobs"


def decide(question: str, options: Sequence[str] = ("yes", "no"), context: Any = None, *,
           backend: str | None = None, model: str | None = None, samples: int = 5) -> Decision:
    """Answer a typed question. Never raises: on failure returns a uniform, zero-confidence Decision."""
    options = [str(o) for o in options]
    if not 2 <= len(options) <= len(LETTERS):
        raise ValueError("A decision needs between 2 and 26 options.")
    chosen = backend or active_backend()
    started = time.perf_counter()
    probs: dict[str, float] | None = None
    error = ""
    try:
        if chosen == "jev":
            probs = _jev(question, options, context)
        elif chosen == "local_sampling":
            probs = _local_sampling(question, options, context, samples)
        else:
            probs = _local_logprobs(question, options, context, model)
            if probs is None:  # server/model returned no logprobs
                chosen = "local_sampling"
                probs = _local_sampling(question, options, context, samples)
    except Exception as exc:  # decisions must not take the advisor down
        logger.warning("Decision backend %s failed: %s", chosen, exc)
        error = f"{type(exc).__name__}: {exc}"
    if not probs:
        probs = {o: round(1 / len(options), 4) for o in options}
    best = max(options, key=lambda o: probs[o])
    # Confidence: probability of the chosen option rescaled so a uniform answer scores 0.
    uniform = 1 / len(options)
    confidence = 0.0 if error else round(max(0.0, (probs[best] - uniform) / (1 - uniform)), 4)
    return Decision(choice=best, probabilities=probs, confidence=confidence, backend=chosen,
                    latency_ms=int((time.perf_counter() - started) * 1000), options=options, error=error)
