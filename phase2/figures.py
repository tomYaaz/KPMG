"""A number in the answer has to sit in the quote for the service being answered."""

from __future__ import annotations

import re


def figure_tokens(answer: str) -> list[str]:
    tokens: list[str] = []
    covered: set[int] = set()
    for match in re.finditer(r"(\d+(?:\.\d+)?)\s*%", answer):
        tokens.append(match.group(1))
        covered.update(range(match.start(), match.end()))
    for match in re.finditer(r"(\d+(?:\.\d+)?)\s*₪|₪\s*(\d+(?:\.\d+)?)", answer):
        tokens.append(match.group(1) or match.group(2))
        covered.update(range(match.start(), match.end()))
    for match in re.finditer(r"(?<!\d)(\d{2,})(?!\d)", answer):
        if match.start() not in covered:
            tokens.append(match.group(1))
    if "חינם" in answer:
        tokens.append("חינם")
    return tokens


def figures_supported(answer: str, citations: list[dict]) -> bool:
    tokens = figure_tokens(answer)
    if not tokens:
        return True
    pool = _pool(answer, citations)
    if not pool:
        return False
    return all(any(_in_quote(token, citation.get("quote", "")) for citation in pool) for token in tokens)


def quotes_from_passages(citations: list[dict], passages: list[dict]) -> bool:
    if not citations:
        return True
    blobs = [re.sub(r"\s+", "", passage.get("text", "")) for passage in passages]
    for citation in citations:
        quote = re.sub(r"\s+", "", str(citation.get("quote", "")))
        if not quote or not any(quote in blob for blob in blobs):
            return False
    return True


def _pool(answer: str, citations: list[dict]) -> list[dict]:
    named = [citation for citation in citations if citation.get("service") and citation["service"] in answer]
    if named:
        return named
    return citations[:1]


def _in_quote(token: str, quote: str) -> bool:
    if token == "חינם":
        return "חינם" in quote
    return token in re.sub(r"\s+", "", quote)
