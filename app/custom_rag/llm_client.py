"""Groq API client — direct SDK, no LangChain `ChatGroq`.

Reuses the GROQ_API_KEY already in app.config. Model name is centralised here.
"""

from functools import lru_cache

from app.config import GROQ_API_KEY


DEFAULT_MODEL = "openai/gpt-oss-20b"


@lru_cache(maxsize=1)
def _get_client():
    from groq import Groq  # lazy

    return Groq(api_key=GROQ_API_KEY)


class GroqDailyLimitError(RuntimeError):
    """Raised when Groq rejects us for hitting a per-day token budget.

    The error message carries the exact 'try again in X' line Groq gives
    us so the UI can show it verbatim.
    """


def chat(
    messages: list[dict],
    model: str = DEFAULT_MODEL,
    temperature: float = 0.1,
    max_tokens: int = 1024,
) -> str:
    """Run a chat completion and return the assistant's text content.

    Handles two reasoning-model failure modes defensively:

    1. Rate-limit (RateLimitError). Daily / minute budget hit. We
       re-raise as `GroqDailyLimitError` so UI layers can distinguish
       this from a transient network error and show something useful.

    2. Empty content with `finish_reason="length"`. This happens with
       reasoning models (e.g. openai/gpt-oss-20b) when the entire
       token budget gets consumed by chain-of-thought with nothing left
       for the actual answer. We retry ONCE with the budget doubled.
       If the second attempt still returns empty content, we fall back
       to returning "" so downstream nodes hit their own fallback text
       rather than crashing.
    """
    client = _get_client()

    def _call(limit: int):
        return client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=limit,
        )

    try:
        response = _call(max_tokens)
    except Exception as exc:  # noqa: BLE001
        # Normalise rate-limit errors so the UI can tell them apart.
        if type(exc).__name__ == "RateLimitError":
            raise GroqDailyLimitError(str(exc)) from exc
        raise

    choice = response.choices[0]
    content = choice.message.content or ""
    finish = getattr(choice, "finish_reason", None)

    # Reasoning model exhausted its budget on internal thinking. Give it
    # a second chance with a bigger budget — once.
    if not content.strip() and finish == "length":
        try:
            response = _call(max(max_tokens * 2, 2048))
        except Exception as exc:  # noqa: BLE001
            if type(exc).__name__ == "RateLimitError":
                raise GroqDailyLimitError(str(exc)) from exc
            raise
        choice = response.choices[0]
        content = choice.message.content or ""

    return content


def chat_simple(
    system: str,
    user: str,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.1,
    max_tokens: int = 1024,
) -> str:
    return chat(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
    )
