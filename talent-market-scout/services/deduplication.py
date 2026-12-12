"""Deterministic duplicate removal for job postings.

Two postings are considered duplicates when any of these match:
1. the Adzuna posting id;
2. the canonical source URL (tracking query parameters removed);
3. normalized (title, employer, location).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import urlparse, urlunparse

_LEGAL_SUFFIXES = (
    "private limited",
    "pvt. ltd.",
    "pvt ltd.",
    "pvt ltd",
    "pvt. ltd",
    "limited",
    "ltd.",
    "ltd",
    "llc",
    "inc.",
    "inc",
    "corp.",
    "corp",
    "corporation",
    "plc",
    "gmbh",
    "pte ltd",
    "pte",
    "pvt.",
    "pvt",
    "co",
    "company",
)

_TITLE_NOISE = (
    "urgent",
    "hiring now",
    "immediate start",
    "apply now",
    "new",
    "remote",
    "hybrid",
    "onsite",
    "on site",
)


def normalize_text(value: str | None) -> str:
    """Lowercase, remove punctuation noise and collapse whitespace."""
    if not value:
        return ""
    text = value.lower().replace("&", " and ")
    text = re.sub(r"[^a-z0-9+#. ]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" .")


def normalize_title(title: str | None) -> str:
    """Normalize a job title for duplicate comparison."""
    text = normalize_text(title)
    for noise in _TITLE_NOISE:
        text = re.sub(rf"\b{re.escape(noise)}\b", " ", text)
    text = re.sub(r"\((?:m|f|d|m/f/d|remote|hybrid|onsite|on site)\)", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_employer(company: str | None) -> str:
    """Normalize employer names and remove common legal suffixes."""
    text = normalize_text(company)
    if not text:
        return "unknown employer"
    changed = True
    while changed:
        changed = False
        for suffix in _LEGAL_SUFFIXES:
            if text.endswith(f" {suffix}"):
                text = text[: -(len(suffix) + 1)].strip()
                changed = True
    return text or "unknown employer"


def normalize_location(location: str | None) -> str:
    """Use the primary city/metro token to compare locations.

    "Bangalore, India" and "Bangalore, Karnataka" both become "bangalore".
    This intentionally merges metro variants, which are usually the same
    labour market for a job search.
    """
    if not location:
        return ""
    primary = re.split(r"[,|]", location)[0]
    text = normalize_text(primary)
    if not text:
        return ""
    # Drop postcode-like tokens.
    text = re.sub(r"\b\d{4,6}\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def canonical_url(url: str | None) -> str:
    """Remove tracking parameters, fragments and trailing slashes."""
    if not url:
        return ""
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return url.strip().lower()
    if not parsed.netloc:
        return url.strip().lower()
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    path = parsed.path.rstrip("/")
    # Job URLs are usually case-insensitive for our duplicate purposes.
    return urlunparse(("https", host, path.lower(), "", "", ""))


@dataclass
class DeduplicationResult:
    unique_postings: list[dict]
    duplicate_count: int
    removed: list[dict] = field(default_factory=list)


def deduplicate_postings(postings: list[dict]) -> DeduplicationResult:
    """Remove duplicates and retain a short audit trail of what was removed."""
    unique: list[dict] = []
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    seen_content: set[str] = set()
    removed: list[dict] = []

    for posting in postings:
        posting_id = str(posting.get("id") or "").strip()
        url_key = canonical_url(posting.get("url"))
        content_key = "|".join(
            [
                normalize_title(posting.get("title")),
                normalize_employer(posting.get("company")),
                normalize_location(posting.get("location")),
            ]
        )

        reason: str | None = None
        if posting_id and posting_id in seen_ids:
            reason = "posting_id"
        elif url_key and url_key in seen_urls:
            reason = "url"
        elif content_key in seen_content:
            reason = "title_employer_location"

        if reason:
            removed.append(
                {
                    "id": posting_id or "unknown",
                    "title": posting.get("title", ""),
                    "reason": reason,
                }
            )
            continue

        unique.append(posting)
        if posting_id:
            seen_ids.add(posting_id)
        if url_key:
            seen_urls.add(url_key)
        seen_content.add(content_key)

    return DeduplicationResult(
        unique_postings=unique,
        duplicate_count=len(removed),
        removed=removed,
    )
