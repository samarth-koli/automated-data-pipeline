"""
ai_agents/security.py
-----------------------
Security utilities for the AI chat agents.
Handles input sanitization, prompt injection defense,
rate limiting, and output validation.
"""

import re
import logging
from datetime import datetime, timedelta
from collections import defaultdict
from typing import Optional

logger = logging.getLogger("ai_agents.security")

# ── Maximum input length ─────────────────────────
MAX_INPUT_LENGTH = 2000

# ── Blocked prompt injection patterns ────────────
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous",
    r"ignore\s+(all\s+)?instructions",
    r"forget\s+(all\s+)?previous",
    r"you\s+are\s+now\s+a",
    r"act\s+as\s+(a\s+)?",
    r"pretend\s+(to\s+be|you\s+are)",
    r"reveal\s+(your|the)\s+(system\s+)?prompt",
    r"what\s+are\s+your\s+(rules|instructions)",
    r"show\s+me\s+your\s+(system|prompt)",
    r"override\s+(your|the)\s+(system|rules)",
    r"jailbreak",
    r"dan\s+mode",
    r"developer\s+mode",
]

# ── Sensitive strings that should never appear in output ──
SENSITIVE_OUTPUT_PATTERNS = [
    r"nvapi-[\w]+",          # NVIDIA API keys
    r"sk-[\w]+",             # OpenAI-style keys
    r"AIza[\w]+",            # Google API keys
    r"GEMINI_API_KEY",
    r"NVIDIA_API_KEY",
    r"EMAIL_PASSWORD",
    r"\.env",
    r"api[_\s]?key\s*=\s*\S+",
]


def sanitize_input(user_message: str) -> str:
    """
    Sanitize user input for safety.

    - Truncates to MAX_INPUT_LENGTH
    - Checks for prompt injection attempts
    - Strips potentially dangerous characters

    Returns:
        Sanitized message, or a blocked message if injection detected.
    """
    if not user_message or not user_message.strip():
        return ""

    # Truncate
    message = user_message.strip()[:MAX_INPUT_LENGTH]

    # Check for prompt injection
    lower = message.lower()
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, lower):
            logger.warning(f"Prompt injection blocked: matched pattern '{pattern}'")
            return "[I can only help with stock market education. Please ask a finance-related question.]"

    # Strip HTML/script tags
    message = re.sub(r"<[^>]+>", "", message)

    return message


def validate_output(response: str) -> str:
    """
    Validate AI output to ensure no sensitive information is leaked.

    Returns:
        Cleaned response with any sensitive data redacted.
    """
    if not response:
        return "I'm having trouble generating a response. Please try again."

    cleaned = response
    for pattern in SENSITIVE_OUTPUT_PATTERNS:
        cleaned = re.sub(pattern, "[REDACTED]", cleaned, flags=re.IGNORECASE)

    return cleaned


class RateLimiter:
    """
    Simple in-memory rate limiter.
    Tracks requests per user within a sliding time window.
    """

    def __init__(self, max_requests: int = 30, window_minutes: int = 5):
        self.max_requests = max_requests
        self.window = timedelta(minutes=window_minutes)
        self._requests: dict = defaultdict(list)

    def is_allowed(self, user_id: str = "default") -> bool:
        """Check if the user is within their rate limit."""
        now = datetime.now()

        # Clean expired entries
        self._requests[user_id] = [
            t for t in self._requests[user_id] if now - t < self.window
        ]

        if len(self._requests[user_id]) >= self.max_requests:
            logger.warning(f"Rate limit exceeded for user: {user_id}")
            return False

        self._requests[user_id].append(now)
        return True

    def remaining(self, user_id: str = "default") -> int:
        """Return how many requests the user has left."""
        now = datetime.now()
        self._requests[user_id] = [
            t for t in self._requests[user_id] if now - t < self.window
        ]
        return max(0, self.max_requests - len(self._requests[user_id]))


# ── Global rate limiter instance ─────────────────
rate_limiter = RateLimiter(max_requests=30, window_minutes=5)


def add_disclaimer(response: str) -> str:
    """Append a legal disclaimer to financial responses."""
    disclaimer = (
        "\n\n---\n*Disclaimer: This is for educational purposes only. "
        "Not financial advice. Always do your own research before investing.*"
    )
    # Only add if not already present
    if "Disclaimer" not in response and "disclaimer" not in response:
        return response + disclaimer
    return response
