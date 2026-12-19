from abc import ABC, abstractmethod
import time
from google import genai
from google.genai import types
from google.genai.errors import APIError

from src.config import get_settings


class BaseLLMProvider(ABC):
    """Abstract LLM interface so providers (Gemini, Ollama, OpenAI) can be swapped cleanly."""

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        pass


class GeminiProvider(BaseLLMProvider):
    """Google Gemini API provider with free-tier rate-limit retry handling."""

    def __init__(self, model_name: str | None = None, max_retries: int = 3) -> None:
        settings = get_settings()
        if not settings.gemini_api_key or settings.gemini_api_key == "your_gemini_api_key_here":
            raise ValueError("Valid GEMINI_API_KEY is missing in .env")

        self.client = genai.Client(api_key=settings.gemini_api_key)
        self.model_name = model_name or settings.gemini_model
        self.max_retries = max_retries

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        """Calls Gemini with low temperature for factual grounding and exponential backoff on 429s."""
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
        )

        for attempt in range(self.max_retries):
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=user_prompt,
                    config=config,
                )
                return response.text or ""
            except APIError as exc:
                if exc.code in (429, 503) and attempt < self.max_retries - 1:
                    wait_seconds = 2 ** (attempt + 1)
                    print(f"[GeminiProvider] Rate/server limit ({exc.code}). Retrying in {wait_seconds}s...")
                    time.sleep(wait_seconds)
                else:
                    raise


def get_llm_provider() -> BaseLLMProvider:
    """Factory returning the active LLM provider."""
    return GeminiProvider()
