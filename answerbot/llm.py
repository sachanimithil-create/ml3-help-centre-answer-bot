"""Groq Chat model wrapper."""
from __future__ import annotations


class MissingAPIKeyError(RuntimeError):
    pass


class LLMError(RuntimeError):
    pass


def create_chat_model(api_key: str, model: str, temperature: float = 0.1, max_tokens: int = 700):
    if not api_key:
        raise MissingAPIKeyError("GROQ_API_KEY is missing. Create a .env file and set GROQ_API_KEY.")
    try:
        from langchain_groq import ChatGroq
    except ImportError as exc:
        raise LLMError("langchain-groq is not installed.") from exc
    try:
        return ChatGroq(
            groq_api_key=api_key,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    except Exception as exc:
        raise LLMError(f"Could not initialize Groq model '{model}'. {exc}") from exc


def friendly_llm_error(exc: Exception) -> str:
    text = str(exc)
    lower = text.lower()
    if "401" in text or "invalid_api_key" in lower or "api key" in lower:
        return "Groq rejected the API key. Check GROQ_API_KEY in your .env file."
    if "429" in text or "rate limit" in lower:
        return "Groq rate limit reached. Wait briefly and try again."
    if "model" in lower and ("not found" in lower or "decommission" in lower):
        return "The selected Groq model is unavailable. Choose another model in Model Settings."
    if "connection" in lower or "timeout" in lower or "network" in lower:
        return "Could not connect to Groq. Check your internet connection and try again."
    return f"Groq request failed: {text[:300]}"


class LLM:
    """Compatibility wrapper for the existing CLI answer pipeline."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.client = create_chat_model(cfg.api_key, cfg.model, cfg.temperature, cfg.max_tokens)

    def structured(self, system: str, user: str, tool_name: str, description: str, schema: dict, retries: int = 3):
        import json
        import time
        from langchain_core.messages import HumanMessage, SystemMessage

        last = None
        for attempt in range(retries):
            try:
                response = self.client.invoke([
                    SystemMessage(content=system),
                    HumanMessage(content=user + "\n\nReturn valid JSON matching this description: " + description),
                ])
                text = response.content if hasattr(response, "content") else str(response)
                start = text.find("{")
                end = text.rfind("}")
                if start < 0 or end < start:
                    raise LLMError("model returned no JSON object")
                return json.loads(text[start:end + 1])
            except Exception as exc:
                last = exc
                time.sleep(1.5 * (2 ** attempt))
        raise LLMError(f"LLM call failed after {retries} attempts: {last}")
