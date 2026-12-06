"""
This file creates and returns the AI objects used by the application.

Why it exists:
We need one central place to configure and create the chat models (Gemini and
Groq) and the embeddings model. This keeps the setup clean and avoids
repeating the same code in many files.
"""

import logging

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from app.config import settings

logger = logging.getLogger(__name__)

SUPPORTED_CHAT_PROVIDERS = {"gemini", "groq"}


def get_llm(
    provider: str = "gemini",
    api_key: str | None = None,
    temperature: float = 0.7,
) -> BaseChatModel:
    """
    Create and return the selected chat model with resolved credentials and temperature.

    Priority for the API key:
    1. The key passed to this function (sent by the client)
    2. The key from settings (.env or the hosting environment)
    """
    try:
        if provider == "gemini":
            resolved_key = api_key or settings.gemini_api_key
            if not resolved_key:
                raise ValueError("Gemini API key not provided")
            return ChatGoogleGenerativeAI(
                model=settings.gemini_llm_model,
                google_api_key=resolved_key,
                temperature=temperature,
            )
        if provider == "groq":
            resolved_key = api_key or settings.groq_api_key
            if not resolved_key:
                raise ValueError("Groq API key not provided")

            return ChatGroq(
                model=settings.groq_llm_model,
                api_key=resolved_key,
                temperature=temperature,
            )

        raise ValueError(f"Unsupported provider: {provider}")
    except Exception as exc:
        logger.exception(
            "Failed to create chat model for provider '%s' with temperature %.1f.",
            provider,
            temperature,
        )
        raise RuntimeError(f"Could not initialize the '{provider}' chat model.") from exc


def get_chat_provider_order(provider: str) -> list[str]:
    """
    Return the ordered list of chat providers to try for a request.
    """
    if provider == "auto":
        ordered_providers = [
            settings.primary_chat_provider,
            settings.fallback_chat_provider,
        ]

        # Remove duplicates while preserving order.
        unique_providers = list(dict.fromkeys(ordered_providers))
        invalid_providers = [
            item for item in unique_providers if item not in SUPPORTED_CHAT_PROVIDERS
        ]
        if invalid_providers:
            raise RuntimeError(
                "Invalid chat provider configuration: "
                + ", ".join(invalid_providers)
            )
        return unique_providers

    if provider not in SUPPORTED_CHAT_PROVIDERS:
        raise RuntimeError(f"Unsupported provider: {provider}")

    return [provider]


def resolve_user_key(
    provider: str,
    requested_provider: str,
    api_key: str | None,
    gemini_api_key: str | None,
    groq_api_key: str | None,
) -> str | None:
    """
    Pick the client-supplied key that belongs to `provider`, or None to use the server's key.

    - gemini_api_key / groq_api_key are always used for their own provider only,
      so a Gemini key is never sent to Groq (or the other way round).
    - The older single `api_key` is used only when that provider was chosen
      explicitly. In "auto" mode it is ignored, because we cannot know which
      provider it belongs to.
    """
    per_provider_key = {"gemini": gemini_api_key, "groq": groq_api_key}.get(provider)
    if per_provider_key:
        return per_provider_key

    if api_key and requested_provider == provider:
        return api_key

    return None


def message_text(message) -> str:
    """
    Return the plain text of a chat model reply.

    Newer Gemini integrations return `content` as a list of blocks such as
    [{"type": "text", "text": "..."}], while Groq returns a plain string.
    """
    content = getattr(message, "content", message)

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)

    return str(content)


def get_embeddings(api_key: str | None = None):
    """
    Create the embeddings model. A client-supplied Gemini key wins over the server's key.
    """
    provider = settings.embedding_provider.lower()

    if provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model=settings.gemini_embedding_model,
            google_api_key=api_key or settings.gemini_api_key,
        )

    raise RuntimeError(f"Unsupported embedding provider: {provider}")
