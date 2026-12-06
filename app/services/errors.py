"""
This file turns low-level provider errors into safe, user-friendly API errors.

Why it exists:
Errors from Gemini, Groq or FAISS can contain internal details such as raw JSON
from the provider. Clients should get a short message and the right HTTP status,
while the full error stays in the server logs.
"""

RATE_LIMIT_MARKERS = ("429", "resource_exhausted", "rate limit", "rate_limit", "quota")
INVALID_KEY_MARKERS = (
    "api key not valid",
    "api_key_invalid",
    "invalid_api_key",
    "invalid api key",
    "incorrect api key",
)


def _error_chain_text(exc: BaseException) -> str:
    """
    Collect the text of an exception and everything that caused it.
    """
    texts: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        texts.append(str(current).lower())
        current = current.__cause__ or current.__context__
    return " | ".join(texts)


def is_rate_limited(exc: BaseException) -> bool:
    """
    Return True when the error (or one of its causes) is a rate limit or quota error.
    """
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        # Matched by name so this file does not depend on any one Google package.
        if type(current).__name__ == "ResourceExhausted":
            return True
        current = current.__cause__ or current.__context__

    text = _error_chain_text(exc)
    return any(marker in text for marker in RATE_LIMIT_MARKERS)


def classify_error(exc: BaseException) -> tuple[int, str]:
    """
    Map an exception to (HTTP status code, message that is safe to show to a user).
    """
    text = _error_chain_text(exc)

    if any(marker in text for marker in INVALID_KEY_MARKERS):
        # The keys belong to the server, so this is a configuration problem, not the user's fault.
        return (
            503,
            "The AI service is not configured correctly right now. Please try again later.",
        )

    if is_rate_limited(exc):
        return (
            429,
            "The AI provider is rate-limited right now. Please try again in a minute.",
        )

    return 500, "Could not complete the request. Please try again."
