"""Application configuration.

All provider/API configuration lives here so the agent logic never reads
environment variables directly. Keeping this in one place makes the agent
easy to test with fakes and easy to explain in an interview.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv

load_dotenv()


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or unsupported."""


@dataclass(frozen=True)
class Settings:
    """Values loaded from the environment (see .env.example)."""

    adzuna_app_id: str
    adzuna_app_key: str
    llm_provider: str
    llm_api_key: str
    llm_model: str
    llm_base_url: str
    jobs_timeout_seconds: float = 20.0
    jobs_results_per_page: int = 50
    jobs_max_pages: int = 2
    target_postings: int = 30
    min_postings: int = 10

    @property
    def has_adzuna_credentials(self) -> bool:
        return bool(self.adzuna_app_id and self.adzuna_app_key)

    @property
    def has_llm_credentials(self) -> bool:
        return bool(self.llm_provider and self.llm_model and self.llm_api_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings once per process."""
    return Settings(
        adzuna_app_id=os.getenv("ADZUNA_APP_ID", "").strip(),
        adzuna_app_key=os.getenv("ADZUNA_APP_KEY", "").strip(),
        llm_provider=os.getenv("LLM_PROVIDER", "").strip().lower(),
        llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
        llm_model=os.getenv("LLM_MODEL", "").strip(),
        llm_base_url=os.getenv("LLM_BASE_URL", "").strip(),
        jobs_timeout_seconds=float(os.getenv("JOBS_TIMEOUT_SECONDS", "20")),
        jobs_results_per_page=int(os.getenv("JOBS_RESULTS_PER_PAGE", "50")),
        jobs_max_pages=int(os.getenv("JOBS_MAX_PAGES", "2")),
        target_postings=int(os.getenv("TARGET_POSTINGS", "30")),
        min_postings=int(os.getenv("MIN_POSTINGS", "10")),
    )


# ---------------------------------------------------------------------------
# Adzuna country / currency helpers
# ---------------------------------------------------------------------------

SUPPORTED_ADZUNA_COUNTRIES: dict[str, str] = {
    "at": "Austria",
    "au": "Australia",
    "be": "Belgium",
    "br": "Brazil",
    "ca": "Canada",
    "ch": "Switzerland",
    "de": "Germany",
    "es": "Spain",
    "fr": "France",
    "gb": "United Kingdom",
    "in": "India",
    "it": "Italy",
    "mx": "Mexico",
    "nl": "Netherlands",
    "nz": "New Zealand",
    "pl": "Poland",
    "sg": "Singapore",
    "us": "United States",
    "za": "South Africa",
}

COUNTRY_CURRENCY: dict[str, str] = {
    "at": "EUR",
    "au": "AUD",
    "be": "EUR",
    "br": "BRL",
    "ca": "CAD",
    "ch": "CHF",
    "de": "EUR",
    "es": "EUR",
    "fr": "EUR",
    "gb": "GBP",
    "in": "INR",
    "it": "EUR",
    "mx": "MXN",
    "nl": "EUR",
    "nz": "NZD",
    "pl": "PLN",
    "sg": "SGD",
    "us": "USD",
    "za": "ZAR",
}

# Country names and common cities/states. Longest aliases are checked first.
_COUNTRY_ALIASES: list[tuple[str, str]] = sorted(
    [
        ("united states of america", "us"),
        ("united states", "us"),
        ("united kingdom", "gb"),
        ("great britain", "gb"),
        ("new zealand", "nz"),
        ("south africa", "za"),
        ("netherlands", "nl"),
        ("singapore", "sg"),
        ("australia", "au"),
        ("bangalore", "in"),
        ("bengaluru", "in"),
        ("hyderabad", "in"),
        ("ahmedabad", "in"),
        ("chandigarh", "in"),
        ("coimbatore", "in"),
        ("gurugram", "in"),
        ("gurgaon", "in"),
        ("kolkata", "in"),
        ("chennai", "in"),
        ("mumbai", "in"),
        ("pune", "in"),
        ("delhi", "in"),
        ("noida", "in"),
        ("india", "in"),
        ("california", "us"),
        ("new york", "us"),
        ("seattle", "us"),
        ("chicago", "us"),
        ("houston", "us"),
        ("austin", "us"),
        ("dallas", "us"),
        ("boston", "us"),
        ("denver", "us"),
        ("atlanta", "us"),
        ("texas", "us"),
        ("florida", "us"),
        ("usa", "us"),
        ("canada", "ca"),
        ("toronto", "ca"),
        ("vancouver", "ca"),
        ("montreal", "ca"),
        ("germany", "de"),
        ("berlin", "de"),
        ("munich", "de"),
        ("france", "fr"),
        ("paris", "fr"),
        ("spain", "es"),
        ("madrid", "es"),
        ("barcelona", "es"),
        ("italy", "it"),
        ("milan", "it"),
        ("amsterdam", "nl"),
        ("belgium", "be"),
        ("brussels", "be"),
        ("austria", "at"),
        ("vienna", "at"),
        ("switzerland", "ch"),
        ("zurich", "ch"),
        ("poland", "pl"),
        ("warsaw", "pl"),
        ("brazil", "br"),
        ("sao paulo", "br"),
        ("mexico", "mx"),
        ("mexico city", "mx"),
        ("johannesburg", "za"),
        ("cape town", "za"),
        ("london", "gb"),
        ("manchester", "gb"),
        ("edinburgh", "gb"),
        ("sydney", "au"),
        ("melbourne", "au"),
        ("brisbane", "au"),
        ("auckland", "nz"),
    ],
    key=lambda item: len(item[0]),
    reverse=True,
)


def _contains_alias(haystack: str, alias: str) -> bool:
    """Word-boundary match so 'us' does not match 'business'."""
    return re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", haystack) is not None


def infer_country(location: str | None) -> str | None:
    """Infer the Adzuna country code from a free-text location.

    Returns None when the country cannot be determined. The caller should ask
    the user for a more specific location instead of guessing.
    """
    if not location:
        return None
    text = location.lower().strip()
    for alias, code in _COUNTRY_ALIASES:
        if _contains_alias(text, alias):
            return code
    # An explicit two-letter country code, e.g. "Remote - IN".
    for token in re.findall(r"\b[a-z]{2}\b", text):
        if token in SUPPORTED_ADZUNA_COUNTRIES:
            return token
    return None


def infer_currency(location: str | None, explicit: str | None = None) -> str:
    """Return the requested currency or a country-based default."""
    if explicit:
        return explicit.upper()
    country = infer_country(location)
    if country and country in COUNTRY_CURRENCY:
        return COUNTRY_CURRENCY[country]
    return "USD"


# ---------------------------------------------------------------------------
# LLM construction
# ---------------------------------------------------------------------------

_PROVIDER_ALIASES = {
    "openai": "openai",
    "openai-compatible": "openai_compatible",
    "openai_compatible": "openai_compatible",
    "openrouter": "openrouter",
    "groq": "groq",
    "google": "google",
    "gemini": "google",
    "google-genai": "google",
    "anthropic": "anthropic",
    "claude": "anthropic",
    "ollama": "ollama",
}


def create_llm(temperature: float = 0.0, max_tokens: int | None = 1500) -> Any:
    """Create the configured LangChain chat model.

    Provider wiring is isolated here. Agent nodes simply call ``get_llm_or_none``
    and fall back to deterministic logic when no LLM is configured.
    """
    settings = get_settings()
    if not settings.llm_provider:
        raise ConfigError("LLM_PROVIDER is not set.")
    if not settings.llm_model:
        raise ConfigError("LLM_MODEL is not set.")
    if not settings.llm_api_key and settings.llm_provider not in {"ollama"}:
        raise ConfigError("LLM_API_KEY is not set.")

    provider = _PROVIDER_ALIASES.get(settings.llm_provider)
    if provider is None:
        supported = ", ".join(sorted(_PROVIDER_ALIASES))
        raise ConfigError(
            f"Unsupported LLM_PROVIDER '{settings.llm_provider}'. "
            f"Supported values: {supported}."
        )

    common: dict[str, Any] = {
        "model": settings.llm_model,
        "temperature": temperature,
    }
    if max_tokens is not None:
        common["max_tokens"] = max_tokens

    if provider in {"openai", "openai_compatible", "openrouter", "groq", "ollama"}:
        from langchain_openai import ChatOpenAI

        base_url = settings.llm_base_url or {
            "openrouter": "https://openrouter.ai/api/v1",
            "groq": "https://api.groq.com/openai/v1",
            "ollama": "http://localhost:11434/v1",
        }.get(provider)
        api_key = settings.llm_api_key or ("ollama" if provider == "ollama" else "")
        return ChatOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=settings.jobs_timeout_seconds * 3,
            **common,
        )

    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(api_key=settings.llm_api_key, **common)

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(api_key=settings.llm_api_key, **common)

    raise ConfigError(f"Unsupported LLM provider: {provider}")


def get_llm_or_none(temperature: float = 0.0, max_tokens: int | None = 1500) -> Any | None:
    """Return a chat model, or None when the LLM is not configured.

    A missing LLM must not crash the application: the graph uses deterministic
    fallbacks and records that limitation in the report.
    """
    try:
        return create_llm(temperature=temperature, max_tokens=max_tokens)
    except (ConfigError, ImportError):
        return None
