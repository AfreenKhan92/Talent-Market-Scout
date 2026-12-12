"""Salary normalization and statistics.

Design decisions
----------------
* Adzuna's salary fields are treated as annual amounts in the posting's local
  currency (Adzuna's API documentation defines them as annual salary fields).
* Explicit periods (hour/day/month/year) are supported for other sources and
  for salary strings parsed from job descriptions. They are always annualized
  before comparison.
* Currencies are converted with a small *static* FX table. These are
  approximate planning rates, not live market rates, and the limitation is
  disclosed in every report that uses a conversion.
* Missing salary is never imputed. Predicted Adzuna salaries are excluded.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass
from typing import Literal

from agent.schemas import CompensationAnalysis, SalaryBucket

SalaryPeriod = Literal["annual", "monthly", "hourly", "daily"]

# Approximate USD value of one unit of each currency. Static by design: no
# external FX call is made during a report.
FX_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "INR": 0.012,
    "GBP": 1.27,
    "EUR": 1.08,
    "CAD": 0.74,
    "AUD": 0.66,
    "SGD": 0.74,
    "NZD": 0.61,
    "CHF": 1.12,
    "PLN": 0.25,
    "BRL": 0.18,
    "MXN": 0.058,
    "ZAR": 0.054,
}

CURRENCY_SYMBOLS: dict[str, str] = {
    "USD": "$",
    "INR": "₹",
    "GBP": "£",
    "EUR": "€",
    "CAD": "CA$",
    "AUD": "A$",
    "SGD": "S$",
    "NZD": "NZ$",
    "CHF": "CHF ",
    "PLN": "zł",
    "BRL": "R$",
    "MXN": "MX$",
    "ZAR": "R",
}

_SYMBOL_TO_CURRENCY = {
    "$": "USD",
    "US$": "USD",
    "₹": "INR",
    "£": "GBP",
    "€": "EUR",
    "CA$": "CAD",
    "A$": "AUD",
    "S$": "SGD",
    "NZ$": "NZD",
    "CHF": "CHF",
}

_PERIOD_WORDS: list[tuple[str, SalaryPeriod]] = [
    (r"per\s+hour|hourly|/hr|an\s+hour", "hourly"),
    (r"per\s+day|daily|day\s+rate", "daily"),
    (r"per\s+month|monthly|/month|a\s+month", "monthly"),
    (r"per\s+annum|per\s+year|annually|yearly|/year|a\s+year|p\.?a\.?\b", "annual"),
]


@dataclass(frozen=True)
class SalaryEntry:
    """A usable salary observation in the report's target currency."""

    posting_id: str
    amount: float
    currency: str
    period: SalaryPeriod = "annual"
    original_amount: float | None = None
    original_currency: str | None = None


@dataclass(frozen=True)
class ParsedSalary:
    amount: float
    currency: str | None
    period: SalaryPeriod
    raw_text: str


def detect_period(text: str) -> SalaryPeriod | None:
    """Find the first explicit salary period in a piece of text."""
    lowered = text.lower()
    for pattern, period in _PERIOD_WORDS:
        if re.search(pattern, lowered):
            return period
    return None


def annualize(amount: float, period: SalaryPeriod) -> float:
    """Convert an amount to an annual amount."""
    if period == "annual":
        return amount
    if period == "monthly":
        return amount * 12
    if period == "hourly":
        # Standard full-time assumption: 40 hours x 52 weeks.
        return amount * 2080
    if period == "daily":
        return amount * 260
    raise ValueError(f"Unsupported salary period: {period}")


def convert_currency(amount: float, from_currency: str, to_currency: str) -> float | None:
    """Convert using the static FX table. Return None for unknown currencies."""
    source = from_currency.upper()
    target = to_currency.upper()
    if source not in FX_TO_USD or target not in FX_TO_USD:
        return None
    return amount * FX_TO_USD[source] / FX_TO_USD[target]


def percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolation percentile (same method as numpy's default).

    ``q`` is between 0 and 1. Returns None for an empty list.
    """
    if not values:
        return None
    if not 0 <= q <= 1:
        raise ValueError("q must be between 0 and 1")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def median(values: list[float]) -> float | None:
    """Median salary with the same interpolation as ``statistics.median``."""
    if not values:
        return None
    return float(statistics.median(values))


def _parse_number(raw: str) -> float | None:
    cleaned = raw.replace(",", "").replace(" ", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None


def _currency_from_text(text: str) -> str | None:
    for symbol, currency in sorted(_SYMBOL_TO_CURRENCY.items(), key=lambda x: -len(x[0])):
        if symbol in text:
            return currency
    match = re.search(
        r"\b(USD|INR|GBP|EUR|CAD|AUD|SGD|NZD|CHF|PLN|BRL|MXN|ZAR)\b",
        text,
        flags=re.IGNORECASE,
    )
    return match.group(1).upper() if match else None


def parse_salary_text(text: str) -> ParsedSalary | None:
    """Extract one plausible salary range from free text.

    The parser is deliberately conservative: it requires a currency indicator
    and either an explicit period or an Indian "LPA" expression. This avoids
    treating arbitrary numbers (years of experience, job counts) as salaries.
    """
    if not text:
        return None
    sample = text[:6000]
    compact = re.sub(r"\s+", " ", sample)

    # Indian annual convention: "INR 8-12 LPA", "₹8–12 lakhs per annum".
    lpa_match = re.search(
        r"(?P<cur>INR|Rs\.?|₹)?\s*"
        r"(?P<low>\d+(?:\.\d+)?)\s*(?:-|–|to)\s*"
        r"(?P<high>\d+(?:\.\d+)?)\s*"
        r"(?:lpa|lakhs?\s+per\s+annum|lakhs?|lakh)",
        compact,
        flags=re.IGNORECASE,
    )
    if lpa_match:
        low = _parse_number(lpa_match.group("low"))
        high = _parse_number(lpa_match.group("high"))
        if low and high:
            amount = ((low + high) / 2) * 100_000
            return ParsedSalary(amount, "INR", "annual", lpa_match.group(0))

    period = detect_period(compact)
    if period is None:
        return None

    # Range with currency and optional "k" suffix: "$60,000 - $80,000 per year".
    range_match = re.search(
        r"(?P<cur>[$€£₹]|US\$|CA\$|A\$|S\$|NZ\$|USD|INR|GBP|EUR|CAD|AUD|SGD|NZD)\s*"
        r"(?P<low>\d[\d,]*(?:\.\d+)?)\s*(?P<lowk>[kK])?\s*"
        r"(?:-|–|to)\s*"
        r"(?P<cur2>[$€£₹]|US\$|CA\$|A\$|S\$|NZ\$|USD|INR|GBP|EUR|CAD|AUD|SGD|NZD)?\s*"
        r"(?P<high>\d[\d,]*(?:\.\d+)?)\s*(?P<highk>[kK])?",
        compact,
    )
    if range_match:
        low = _parse_number(range_match.group("low"))
        high = _parse_number(range_match.group("high"))
        if low is None or high is None:
            return None
        if range_match.group("lowk"):
            low *= 1_000
        if range_match.group("highk"):
            high *= 1_000
        currency = _currency_from_text(range_match.group(0)) or _currency_from_text(compact)
        return ParsedSalary((low + high) / 2, currency, period, range_match.group(0))

    # Single value with currency: "£55,000 per annum".
    single_match = re.search(
        r"(?P<cur>[$€£₹]|US\$|CA\$|A\$|S\$|NZ\$|USD|INR|GBP|EUR|CAD|AUD|SGD|NZD)\s*"
        r"(?P<amount>\d[\d,]*(?:\.\d+)?)\s*(?P<k>[kK])?",
        compact,
    )
    if single_match:
        amount = _parse_number(single_match.group("amount"))
        if amount is None:
            return None
        if single_match.group("k"):
            amount *= 1_000
        return ParsedSalary(
            amount,
            _currency_from_text(single_match.group(0)),
            period,
            single_match.group(0),
        )
    return None


def _histogram(values: list[float], currency: str) -> list[SalaryBucket]:
    """Create five readable buckets for the UI chart."""
    if not values:
        return []
    low, high = min(values), max(values)
    if low == high:
        return [SalaryBucket(label=format_money(low, currency), count=len(values))]
    width = (high - low) / 5
    buckets = [0] * 5
    for value in values:
        index = min(int((value - low) / width), 4)
        buckets[index] += 1
    return [
        SalaryBucket(
            label=(
                f"{format_money(low + index * width, currency, compact=True)}–"
                f"{format_money(low + (index + 1) * width, currency, compact=True)}"
            ),
            count=count,
        )
        for index, count in enumerate(buckets)
    ]


def build_salary_entries(
    postings: list[dict],
    target_currency: str,
) -> tuple[list[SalaryEntry], dict[str, int], list[str]]:
    """Extract usable salary observations from postings.

    Returns ``(entries, exclusion_counts, notes)``. Postings are expected to
    be dictionaries produced by ``JobPosting.model_dump()``.
    """
    entries: list[SalaryEntry] = []
    exclusions = {
        "missing": 0,
        "predicted": 0,
        "currency": 0,
        "unparseable": 0,
    }
    notes: list[str] = []
    converted = 0
    parsed_from_text = 0

    for posting in postings:
        posting_id = str(posting.get("id", ""))
        if posting.get("salary_is_predicted"):
            exclusions["predicted"] += 1
            continue

        currency = (posting.get("currency") or target_currency).upper()
        period_value = posting.get("salary_period") or "annual"
        if period_value not in {"annual", "monthly", "hourly", "daily"}:
            exclusions["unparseable"] += 1
            continue
        period: SalaryPeriod = period_value
        low = posting.get("salary_min")
        high = posting.get("salary_max")

        if low is None and high is None:
            parsed = parse_salary_text(str(posting.get("description", "")))
            if parsed is None:
                exclusions["missing"] += 1
                continue
            low = high = parsed.amount
            currency = (parsed.currency or currency).upper()
            period = parsed.period
            parsed_from_text += 1

        try:
            values = [float(v) for v in (low, high) if v is not None]
        except (TypeError, ValueError):
            exclusions["unparseable"] += 1
            continue
        if not values:
            exclusions["missing"] += 1
            continue
        amount = sum(values) / len(values)

        annual = annualize(amount, period)
        converted_amount = convert_currency(annual, currency, target_currency)
        if converted_amount is None:
            exclusions["currency"] += 1
            continue
        if converted_amount != annual or currency != target_currency.upper():
            converted += 1

        # Sanity bounds after conversion: reject obvious parsing errors.
        if not 1_000 <= converted_amount <= 100_000_000:
            exclusions["unparseable"] += 1
            continue

        entries.append(
            SalaryEntry(
                posting_id=posting_id,
                amount=round(converted_amount, 2),
                currency=target_currency.upper(),
                period="annual",
                original_amount=amount,
                original_currency=currency,
            )
        )

    if converted:
        notes.append(
            f"{converted} salary observation(s) were converted to "
            f"{target_currency.upper()} using static planning FX rates."
        )
    if parsed_from_text:
        notes.append(
            f"{parsed_from_text} salary observation(s) were parsed from job "
            "descriptions because the API did not provide a salary field."
        )
    return entries, exclusions, notes


def summarize_salaries(
    entries: list[SalaryEntry],
    *,
    target_currency: str,
    total_postings: int,
    exclusions: dict[str, int],
    notes: list[str] | None = None,
) -> CompensationAnalysis:
    """Calculate median, middle-50% range and disclosure rate."""
    values = [entry.amount for entry in entries]
    sample_size = len(values)
    disclosure_rate = (sample_size / total_postings) if total_postings else 0.0

    summary_notes = list(notes or [])
    if sample_size == 0:
        summary_notes.append("No usable, non-predicted salary observations were available.")
    elif sample_size < 5:
        summary_notes.append(
            f"Only {sample_size} salary observation(s) were available; salary "
            "figures are indicative, not a reliable market rate."
        )
    if exclusions.get("predicted", 0):
        summary_notes.append(
            f"Excluded {exclusions['predicted']} Adzuna predicted salary value(s) "
            "because they are not disclosed by the employer."
        )
    if exclusions.get("currency", 0):
        summary_notes.append(
            f"Excluded {exclusions['currency']} salary observation(s) in currencies "
            "not supported by the static FX table."
        )
    if exclusions.get("unparseable", 0):
        summary_notes.append(
            f"Excluded {exclusions['unparseable']} implausible or unparseable "
            "salary value(s)."
        )

    return CompensationAnalysis(
        target_currency=target_currency.upper(),
        sample_size=sample_size,
        total_postings=total_postings,
        disclosure_rate=round(disclosure_rate, 4),
        median=round(median(values), 2) if values else None,
        p25=round(percentile(values, 0.25), 2) if values else None,
        p75=round(percentile(values, 0.75), 2) if values else None,
        histogram=_histogram(values, target_currency),
        excluded_missing=exclusions.get("missing", 0),
        excluded_predicted=exclusions.get("predicted", 0),
        excluded_currency=exclusions.get("currency", 0),
        excluded_unparseable=exclusions.get("unparseable", 0),
        notes=summary_notes,
    )


def format_money(
    amount: float | None,
    currency: str,
    *,
    compact: bool = False,
    decimals: int = 0,
) -> str:
    """Format an annual salary for the UI and Markdown report."""
    if amount is None:
        return "Not available"
    currency = currency.upper()
    symbol = CURRENCY_SYMBOLS.get(currency, f"{currency} ")
    if compact:
        if currency == "INR":
            # Indian compact notation: 1 lakh = 100,000; 1 crore = 10,000,000.
            for threshold, suffix in ((10_000_000, "Cr"), (100_000, "L"), (1_000, "k")):
                if abs(amount) >= threshold:
                    return f"{symbol}{amount / threshold:.1f}{suffix}"
        else:
            for threshold, suffix in ((1_000_000_000, "B"), (1_000_000, "M"), (1_000, "k")):
                if abs(amount) >= threshold:
                    return f"{symbol}{amount / threshold:.1f}{suffix}"
    return f"{symbol}{amount:,.{decimals}f}"
