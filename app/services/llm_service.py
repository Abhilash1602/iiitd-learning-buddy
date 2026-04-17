import requests, os
from app.core.config import settings
from openai import OpenAI
from xai_sdk import Client
from xai_sdk.chat import user, system

def call_ollama(prompt: str, system_prompt: str) -> str:
    url = f"{settings.OLLAMA_BASE_URL}/api/generate"
    response = requests.post(
        url,
        json={
            "model": settings.OLLAMA_MODEL,
            "prompt": prompt,
            "system": system_prompt,
            "stream": False
        },
        timeout=settings.REQUEST_TIMEOUT
    )
    response.raise_for_status()
    data = response.json()
    return data["response"]

def call_grok(prompt: str, system_prompt: str) -> str:
    client = Client(api_key=os.getenv("XAI_API_KEY"))
    chat = client.chat.create(model="grok-4.20-reasoning")
    chat.append(system(system_prompt))
    chat.append(user(prompt))
    response = chat.sample()
    return response.content

def call_nvidia(prompt: str, system_prompt: str) -> str:
    if not settings.NVIDIA_API_KEY:
        raise ValueError("NVIDIA_API_KEY is missing. Put it in your .env file.")

    client = OpenAI(
        api_key=settings.NVIDIA_API_KEY,
        base_url=settings.NVIDIA_BASE_URL,
    )

    response = client.chat.completions.create(
        model=settings.NVIDIA_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2, # Added slight temperature for better text generation
        max_tokens=800,  # Increased so the LLM doesn't cut off mid-sentence
    )
    return response.choices[0].message.content

def call_llm(prompt: str, system_prompt: str) -> str:
    if settings.LLM_PROVIDER == "ollama":
        return call_ollama(prompt, system_prompt)
    elif settings.LLM_PROVIDER == "nvidia":
        return call_nvidia(prompt, system_prompt)
    elif settings.LLM_PROVIDER == "grok": 
        return call_grok(prompt, system_prompt)
    else:
        raise ValueError(f"Unsupported LLM_PROVIDER: {settings.LLM_PROVIDER}")