"""
This file contains the direct chat endpoint.

Why it exists:
We keep chat routes separate so the API structure stays clean and easy
to grow as the project gets more features.
"""

import logging

from fastapi import APIRouter, HTTPException, status

from app.models.schemas import ChatRequest, ChatResponse
from app.services.errors import classify_error
from app.services.llm_factory import (
    get_chat_provider_order,
    get_llm,
    message_text,
    resolve_user_key,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])


@router.post(
    "/chat",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
)
def chat(request: ChatRequest) -> ChatResponse:
    """
    Accept a user message, send it to the selected provider, and return the answer.

    Accepts:
        message: The user's chat message
        provider: LLM provider ("auto", "gemini", "groq")
        gemini_api_key / groq_api_key: Optional client keys, each used only for its own provider
        temperature: Response creativity (0.0-1.0)
    """
    try:
        providers_to_try = get_chat_provider_order(request.provider)
    except RuntimeError as exc:
        logger.exception("Chat provider configuration is invalid.")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The chat provider configuration is invalid.",
        ) from exc

    last_exception: Exception | None = None

    for index, provider in enumerate(providers_to_try):
        try:
            llm = get_llm(
                provider=provider,
                api_key=resolve_user_key(
                    provider,
                    request.provider,
                    request.api_key,
                    request.gemini_api_key,
                    request.groq_api_key,
                ),
                temperature=request.temperature,
            )
            llm_response = llm.invoke(request.message)
            return ChatResponse(
                answer=message_text(llm_response),
                provider=provider,
                fallback_used=index > 0,
            )
        except Exception as exc:
            last_exception = exc
            logger.warning(
                "Chat failed for provider '%s' (%s). Trying next provider if available.",
                provider,
                type(exc).__name__,
            )

    status_code, message = classify_error(last_exception or RuntimeError("no provider"))
    raise HTTPException(status_code=status_code, detail=message) from last_exception
