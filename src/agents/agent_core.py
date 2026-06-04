import os
import json
import re
import subprocess
import time
from typing import Dict, Any, List

# =====================================================================
# 1. CORE LLM BACKBONE (Initialization & Inference)
# =====================================================================

# Global client and configuration state
_llm_client: Any = None
_model_name: str = ""
_model_provider: str = ""

def init_model(cfg: Dict[str, Any]) -> None:
    """
    Initializes the global LLM client based on the provider config.
    Expected keys in cfg: 'model_name', 'model_provider', 'api_key' (optional)
    """
    global _llm_client, _model_name, _model_provider
    
    _model_name = cfg.get("model_name")
    _model_provider = cfg.get("model_provider", "").lower()
    api_key = cfg.get("api_key")

    if _model_provider == "ollama":
        # Ollama doesn't use a formal SDK client in the same way, we'll use requests/api_key if needed
        # but typically runs on a local endpoint.
        _llm_client = cfg.get("ollama_url", "http://localhost:11434/api/generate")
        _ensure_ollama_model_loaded(_model_name)
        print(f" initialized Ollama model '{_model_name}' at {_llm_client}")
        
    elif _model_provider == "groq":
        from groq import Groq
        key = api_key or os.environ.get("GROQ_API_KEY")
        if not key:
            raise ValueError("Groq API key is required either in config or GROQ_API_KEY env var.")
        _llm_client = Groq(api_key=key)
        print(f" initialized Groq model '{_model_name}'")
        
    elif _model_provider == "google":
        from google import genai
        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise ValueError("Google Gemini API key is required either in config or GEMINI_API_KEY env var.")
        _llm_client = genai.Client(api_key=key)
        print(f" initialized Google Gemini model '{_model_name}'")
        
    else:
        raise ValueError(f"Unsupported model provider: {_model_provider}")


def call_model(prompt: str, system_prompt: str = "You are a helpful assistant.") -> str:
    """
    The unified backbone execution function that handles API mutations across providers.
    """
    global _llm_client, _model_name, _model_provider
    
    if not _llm_client:
        raise RuntimeError("Model backbone not initialized. Please call init_model(cfg) first.")

    # --- OLLAMA ROUTE ---
    if _model_provider == "ollama":
        import requests
        payload = {
            "model": _model_name,
            "prompt": f"System: {system_prompt}\n\nUser: {prompt}",
            "stream": False,
            "options": {"temperature": 0.1}
        }
        response = requests.post(_llm_client, json=payload)
        try:
            response.raise_for_each_status() if hasattr(response, 'raise_for_each_status') else response.raise_for_status()
        except Exception as e:
            raise RuntimeError(f"Ollama Error: {str(e)}")

        return response.json().get("response", "")

    # --- GROQ ROUTE ---
    elif _model_provider == "groq":
        try:
            completion = _llm_client.chat.completions.create(
                model=_model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
            )
            return completion.choices[0].message.content
        except Exception as e:
            raise RuntimeError(f"Groq Error: {str(e)}")

    # --- GOOGLE ROUTE ---
    elif _model_provider == "google":
        try:
            from google.genai import types
            response = _llm_client.models.generate_content(
                model=_model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.1
                )
            )
            
            return response.text if response.text else ""
        except Exception as e:
            raise RuntimeError(f"Google Error: {str(e)}")

    raise RuntimeError(f"Unsupported model provider: {_model_provider}")


def _ensure_ollama_model_loaded(model_name: str) -> None:
    """Start Ollama model if it is not already active."""
    if not model_name:
        raise ValueError("Ollama model_name must be provided in config.")

    running_models = _get_ollama_running_models()
    if model_name in running_models:
        return

    print(f"Starting Ollama model '{model_name}'...")
    try:
        subprocess.run(
            ["ollama", "run", model_name, "hello", "--keepalive", "30m"],
            check=True,
            capture_output=True,
            text=True,
            encoding='utf-8',
            timeout=60,
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"Failed to start Ollama model '{model_name}': {e.stderr.strip() or e.stdout.strip()}"
        )
    except Exception as e:
        raise RuntimeError(f"Failed to start Ollama model '{model_name}': {e}")

    # Wait until the local Ollama endpoint becomes responsive.
    for attempt in range(12):
        try:
            import requests
            response = requests.post(
                _llm_client,
                json={
                    "model": model_name,
                    "prompt": "echo ping",
                    "stream": False,
                    "options": {"temperature": 0.0},
                },
                timeout=5,
            )
            response.raise_for_status()
            return
        except Exception:
            time.sleep(2)

    raise RuntimeError(f"Ollama model '{model_name}' did not become available in time.")


def _get_ollama_running_models() -> List[str]:
    """Return names of currently loaded Ollama models."""
    try:
        proc = subprocess.run(
            ["ollama", "ps"],
            capture_output=True,
            text=True,
            encoding='utf-8',
            timeout=10,
        )
    except Exception as e:
        raise RuntimeError(f"Unable to query Ollama status: {e}")

    if proc.returncode != 0:
        raise RuntimeError(
            f"Ollama ps failed: {proc.stderr.strip() or proc.stdout.strip()}"
        )

    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if len(lines) <= 1:
        return []

    models = []
    for line in lines[1:]:
        cols = line.split()
        if cols:
            models.append(cols[0])
    return models

