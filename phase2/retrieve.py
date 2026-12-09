"""Choose passages from the member's fund and tier, then order that list."""

from __future__ import annotations

import math
import re

from phase2.catalog import Catalog, Record
from phase2.profile import TIER_ALIASES

DOMAIN_ALIASES = {
    "אופטומטריה": "אופטומטריה",
    "optometry": "אופטומטריה",
    "הריון": "הריון",
    "pregnancy": "הריון",
    "מרפאות שיניים": "מרפאות שיניים",
    "dental": "מרפאות שיניים",
    "סדנאות בריאות": "סדנאות בריאות",
    "workshops": "סדנאות בריאות",
    "workshop": "סדנאות בריאות",
    "רפואה משלימה": "רפואה משלימה",
    "alternative": "רפואה משלימה",
    "מרפאות תקשורת": "מרפאות תקשורת",
    "communication": "מרפאות תקשורת",
    "speech": "מרפאות תקשורת",
    "vision": "אופטומטריה",
    "eyes": "אופטומטריה",
}

# English words for the Hebrew service titles. The HTML stores only the Hebrew title.
SERVICE_ALIASES = (
    ("acupuncture", "דיקור סיני (אקופונקטורה)"),
    ("shiatsu", "שיאצו"),
    ("reflexology", "רפלקסולוגיה"),
    ("naturopathy", "נטורופתיה"),
    ("homeopathy", "הומאופתיה"),
    ("chiropractic", "כירופרקטיקה"),
    ("speech therapy", "אבחון הפרעות שפה ודיבור"),
    ("stutter", "טיפול בגמגום"),
    ("voice disorder", "טיפול בהפרעות קול"),
    ("swallow", "אבחון וטיפול בהפרעות בליעה"),
    ("developmental delay", "טיפול בעיכוב התפתחותי"),
    ("hearing", "שיקום שמיעה"),
    ("dental cleaning", "בדיקות וניקוי שיניים"),
    ("teeth cleaning", "בדיקות וניקוי שיניים"),
    ("filling", "סתימות"),
    ("fillings", "סתימות"),
    ("root canal", "טיפולי שורש"),
    ("crown", "כתרים ושתלים"),
    ("implant", "כתרים ושתלים"),
    ("orthodontic", "יישור שיניים"),
    ("braces", "יישור שיניים"),
    ("cosmetic", "טיפולים קוסמטיים"),
    ("vision test", "בדיקות ראייה"),
    ("vision exam", "בדיקות ראייה"),
    ("eye exam", "בדיקות ראייה"),
    ("eye test", "בדיקות ראייה"),
    ("glasses", "משקפי ראייה"),
    ("eyeglasses", "משקפי ראייה"),
    ("spectacles", "משקפי ראייה"),
    ("contact lens", "עדשות מגע"),
    ("contact lenses", "עדשות מגע"),
    ("laser", "טיפולים לתיקון ראייה"),
    ("low vision", "אביזרי ראייה מיוחדים"),
    ("children", "טיפול בילדים"),
    ("pregnancy monitoring", "מעקב הריון"),
    ("genetic", "בדיקות סקר גנטיות"),
    ("anatomy scan", "סקירות מערכות"),
    ("childbirth course", "קורס הכנה ללידה"),
    ("childbirth preparation", "קורס הכנה ללידה"),
    ("nutrition counseling", "ייעוץ תזונתי"),
    ("nutritional", "ייעוץ תזונתי"),
    ("pregnancy complication", "טיפול בסיבוכי הריון"),
    ("smoking", "הפסקת עישון"),
    ("nutrition", "תזונה נכונה"),
    ("exercise", "פעילות גופנית"),
    ("physical activity", "פעילות גופנית"),
    ("stress", "ניהול מתח"),
    ("diabetes", "סוכרת"),
    ("childbirth", "הריון ולידה"),
)


def select_passages(catalog: Catalog, question: str, fund: str, tier: str) -> tuple[list[Record], str]:
    """Return the member's passages and the mode: named, domain, or fallback.

    Another fund is never included. A named other tier of this fund is added
    and left marked with its own tier so the answer can say it is not the member's.
    """
    member = [record for record in catalog.benefits if record.fund == fund and record.tier == tier]
    extra_tier = _named_other_tier(question, tier)
    extra = []
    if extra_tier:
        extra = [record for record in catalog.benefits if record.fund == fund and record.tier == extra_tier]
    benefits = member + extra
    matched_services = _matching_services(catalog, question)
    domains = _matching_domains(catalog, question)
    chosen: list[Record] = []
    if domains:
        chosen.extend(
            record
            for record in catalog.records
            if record.domain in domains and record.kind in {"intro", "description"}
        )
        chosen.extend(record for record in benefits if record.domain in domains)
    if matched_services:
        chosen.extend(record for record in benefits if record.service in matched_services)
    chosen = _dedupe(chosen)
    if chosen and domains:
        return chosen, "domain"
    if chosen:
        return chosen, "named"
    return benefits, "fallback"


def _matching_services(catalog: Catalog, question: str) -> set[str]:
    folded = question.casefold()
    found: set[str] = set()
    names = {record.service for record in catalog.benefits}
    for name in names:
        if name and name.casefold() in folded:
            found.add(name)
            continue
        for token in re.findall(r"[\w\u0590-\u05FF]{4,}", question):
            if name.startswith(token):
                found.add(name)
    for alias, service in SERVICE_ALIASES:
        if _has_phrase(folded, alias):
            found.add(service)
    return found


def _has_phrase(question: str, phrase: str) -> bool:
    return re.search(rf"(?<![a-z]){re.escape(phrase)}(?![a-z])", question) is not None


def _matching_domains(catalog: Catalog, question: str) -> set[str]:
    folded = question.casefold()
    found: set[str] = set()
    domains = {record.domain for record in catalog.records}
    for domain in domains:
        head = domain.split("(")[0].strip()
        if head and head.casefold() in folded:
            found.add(domain)
        inner = re.findall(r"\(([^)]+)\)", domain)
        for part in inner:
            if part.strip().casefold() in folded:
                found.add(domain)
    for alias, head in DOMAIN_ALIASES.items():
        if alias.casefold() in folded:
            for domain in domains:
                if domain.startswith(head) or head in domain:
                    found.add(domain)
    return found


def _named_other_tier(question: str, tier: str) -> str:
    folded = question.casefold()
    for alias, canonical in TIER_ALIASES.items():
        if alias.casefold() in folded and canonical != tier:
            return canonical
    return ""


def add_service_context(catalog: Catalog, records: list[Record]) -> list[Record]:
    """The description of a named service, so an open question is not answered from the discount alone."""
    services = {record.service for record in records if record.service}
    extra = [
        record
        for record in catalog.records
        if record.kind == "description" and record.service in services
    ]
    return _dedupe([*extra, *records])


def _dedupe(records: list[Record]) -> list[Record]:
    seen = set()
    chosen = []
    for record in records:
        key = (record.kind, record.file, record.service, record.fund, record.tier, record.text)
        if key in seen:
            continue
        seen.add(key)
        chosen.append(record)
    return chosen


_WEAK_NORM = 0.5
_NEAREST_COSINE = 0.55
_NEAREST_MARGIN = 0.07
_QUESTION_STOPS = {
    "about",
    "after",
    "again",
    "could",
    "please",
    "question",
    "their",
    "there",
    "these",
    "those",
    "what",
    "when",
    "where",
    "which",
    "would",
    "your",
}


async def nearest_member_service(catalog: Catalog, question: str, fund: str, tier: str, embedder, catalog_vectors: dict, remember=None) -> list[Record] | None:
    """When the alias list misses, take one member service if its title is clearly nearest.

    A weak question vector stays on the full member list. The question vector is not stored.
    """
    words = re.findall(r"[A-Za-z\u0590-\u05FF]{5,}", question or "")
    if not any(word.casefold() not in _QUESTION_STOPS for word in words):
        return None
    prototypes: list[Record] = []
    seen: set[str] = set()
    for record in catalog.benefits:
        if record.fund != fund or record.tier != tier or not record.service or record.service in seen:
            continue
        seen.add(record.service)
        prototypes.append(record)
    if len(prototypes) < 2:
        return None
    try:
        query = (await _embed_batch(embedder, [question]))[0]
    except Exception:
        return None
    if _norm(query) < _WEAK_NORM:
        return None
    missing = [record.sentence() for record in prototypes if record.sentence() not in catalog_vectors]
    if missing:
        try:
            vectors = await _embed_batch(embedder, missing)
        except Exception:
            return None
        for sentence, vector in zip(missing, vectors):
            catalog_vectors[sentence] = vector
            if remember is not None:
                remember(sentence, vector)
    scored = sorted(
        ((cosine(query, catalog_vectors[record.sentence()]), record) for record in prototypes),
        key=lambda item: item[0],
        reverse=True,
    )
    best, runner = scored[0][0], scored[1][0]
    if best < _NEAREST_COSINE or best - runner < _NEAREST_MARGIN:
        return None
    service = scored[0][1].service
    return [record for record in catalog.benefits if record.fund == fund and record.tier == tier and record.service == service]


def _norm(vector: list[float]) -> float:
    return math.sqrt(sum(item * item for item in vector))


async def order_passages(records: list[Record], question: str, embedder, catalog_vectors: dict, remember=None) -> list[Record]:
    """Order catalog sentences. Missing sentences are embedded together. The question vector is not stored."""
    if len(records) < 2:
        return list(records)
    missing: list[str] = []
    seen: set[str] = set()
    for record in records:
        sentence = record.sentence()
        if sentence in catalog_vectors or sentence in seen:
            continue
        seen.add(sentence)
        missing.append(sentence)
    positions = {question: 0}
    batch = [question]
    for sentence in missing:
        if sentence in positions:
            continue
        positions[sentence] = len(batch)
        batch.append(sentence)
    vectors = await _embed_batch(embedder, batch)
    query = vectors[0]
    for sentence in missing:
        vector = vectors[positions[sentence]]
        catalog_vectors[sentence] = vector
        if remember is not None:
            remember(sentence, vector)
    scored = [(cosine(query, catalog_vectors[record.sentence()]), record) for record in records]
    scored.sort(key=lambda item: item[0], reverse=True)
    return [record for _, record in scored]


async def _embed_batch(embedder, texts: list[str]) -> list[list[float]]:
    """One embeddings call when the client accepts a list. Otherwise one call per text."""
    embed_many = getattr(embedder, "embed_many", None)
    if embed_many is not None:
        return await embed_many(texts)
    return [await embedder.embed(text) for text in texts]


def cosine(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)
