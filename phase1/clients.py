"""Azure clients. Imported only when a live call is made."""

from __future__ import annotations

import json

from phase1.credentials import AzureCredentials
from phase1.errors import UpstreamFailure
from phase1.redact import public_error
from phase1.layout_types import LayoutDocument, OcrWord, SelectionMark


class DocumentIntelligenceReader:
    def __init__(self, credentials: AzureCredentials):
        self._credentials = credentials
        self._client = None

    def _sdk_client(self):
        if self._client is not None:
            return self._client
        from azure.ai.documentintelligence import DocumentIntelligenceClient
        from azure.core.credentials import AzureKeyCredential

        self._client = DocumentIntelligenceClient(
            endpoint=self._credentials.document_intelligence_endpoint,
            credential=AzureKeyCredential(self._credentials.document_intelligence_key),
        )
        return self._client

    def analyze(
        self,
        file_bytes: bytes,
        *,
        high_resolution: bool,
        locale: str | None,
        content_type: str,
        scope: str = "page",
    ) -> LayoutDocument:
        try:
            from azure.ai.documentintelligence.models import (
                AnalyzeDocumentRequest,
                DocumentAnalysisFeature,
                DocumentContentFormat,
            )

            client = self._sdk_client()
        except ImportError as exc:
            raise UpstreamFailure(
                "missing_sdk",
                "Install azure-ai-documentintelligence to read documents.",
            ) from exc

        features = [DocumentAnalysisFeature.LANGUAGES]
        if high_resolution:
            features.append(DocumentAnalysisFeature.OCR_HIGH_RESOLUTION)
        kwargs = {
            "output_content_format": DocumentContentFormat.MARKDOWN,
            "features": features,
        }
        if locale:
            kwargs["locale"] = locale
        del content_type  # The JSON request body carries the bytes; the file type was checked earlier.
        del scope  # The trace records the call. The service reads the whole file.
        try:
            poller = client.begin_analyze_document(
                "prebuilt-layout",
                AnalyzeDocumentRequest(bytes_source=file_bytes),
                **kwargs,
            )
            return layout_from_sdk(poller.result())
        except UpstreamFailure:
            raise
        except Exception as exc:
            raise UpstreamFailure(
                "document_intelligence",
                "Document Intelligence could not read this file.",
                details=public_error(exc),
            ) from exc


class AzureChat:
    def __init__(self, credentials: AzureCredentials):
        self._credentials = credentials
        self._client = None

    def _sdk_client(self):
        if self._client is not None:
            return self._client
        from openai import AzureOpenAI

        self._client = AzureOpenAI(
            azure_endpoint=self._credentials.openai_endpoint,
            api_key=self._credentials.openai_key,
            api_version=self._credentials.openai_api_version or "2024-10-21",
        )
        return self._client

    def complete(self, messages: list[dict]) -> dict:
        try:
            client = self._sdk_client()
        except ImportError as exc:
            raise UpstreamFailure("missing_sdk", "Install the openai package.") from exc
        try:
            response = client.chat.completions.create(
                model=self._credentials.gpt_deployment,
                temperature=0,
                response_format={"type": "json_object"},
                messages=messages,
            )
            content = response.choices[0].message.content or ""
        except Exception as exc:
            raise UpstreamFailure(
                "openai",
                "Azure OpenAI did not return JSON for this document.",
                details=public_error(exc),
            ) from exc
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError("Azure OpenAI returned a non-JSON body.") from exc
        if not isinstance(parsed, dict):
            raise UpstreamFailure("openai", "Azure OpenAI did not return JSON for this document.")
        return parsed


def layout_from_sdk(result) -> LayoutDocument:
    words: list[OcrWord] = []
    marks: list[SelectionMark] = []
    for page in getattr(result, "pages", None) or []:
        page_number = getattr(page, "page_number", 1) or 1
        page_words: list[OcrWord] = []
        for word in getattr(page, "words", None) or []:
            polygon = getattr(word, "polygon", None)
            center_x, center_y = _center(polygon)
            x0, y0, x1, y1 = _bounds(polygon)
            item = OcrWord(
                text=getattr(word, "content", "") or "",
                confidence=float(getattr(word, "confidence", 0.0) or 0.0),
                page=page_number,
                x=center_x,
                y=center_y,
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
            )
            page_words.append(item)
        words.extend(page_words)
        for mark in getattr(page, "selection_marks", None) or []:
            state = str(getattr(mark, "state", "") or "").lower()
            if "unselected" in state:
                state = "unselected"
            elif "selected" in state:
                state = "selected"
            center_x, center_y = _center(getattr(mark, "polygon", None))
            nearby = _nearby(center_x, center_y, page_number, page_words)
            marks.append(
                SelectionMark(
                    state=state,
                    confidence=float(getattr(mark, "confidence", 0.0) or 0.0),
                    nearby_text=nearby,
                    page=page_number,
                    x=center_x,
                    y=center_y,
                )
            )
    pages = []
    for page in getattr(result, "pages", None) or []:
        pages.append(
            {
                "number": getattr(page, "page_number", 1) or 1,
                "width": float(getattr(page, "width", 0.0) or 0.0),
                "height": float(getattr(page, "height", 0.0) or 0.0),
                "unit": str(getattr(page, "unit", "") or "inch"),
            }
        )
    languages = []
    for language in getattr(result, "languages", None) or []:
        locale = getattr(language, "locale", "") or ""
        if locale:
            languages.append(locale)
    return LayoutDocument(
        markdown=getattr(result, "content", "") or "",
        words=words,
        selection_marks=marks,
        languages=languages,
        pages=pages,
    )


def _center(polygon) -> tuple[float, float]:
    if not polygon:
        return 0.0, 0.0
    first = polygon[0]
    if hasattr(first, "x"):
        xs = [point.x for point in polygon]
        ys = [point.y for point in polygon]
    else:
        values = list(polygon)
        xs = values[0::2]
        ys = values[1::2]
    if not xs or not ys:
        return 0.0, 0.0
    return sum(xs) / len(xs), sum(ys) / len(ys)


def _bounds(polygon) -> tuple[float, float, float, float]:
    if not polygon:
        return 0.0, 0.0, 0.0, 0.0
    first = polygon[0]
    if hasattr(first, "x"):
        xs = [point.x for point in polygon]
        ys = [point.y for point in polygon]
    else:
        values = list(polygon)
        xs = values[0::2]
        ys = values[1::2]
    if not xs or not ys:
        return 0.0, 0.0, 0.0, 0.0
    return min(xs), min(ys), max(xs), max(ys)


def _nearby(x: float, y: float, page: int, words: list[OcrWord]) -> str:
    ranked = sorted(
        (word for word in words if word.page == page and word.text.strip()),
        key=lambda word: (word.x - x) ** 2 + (word.y - y) ** 2,
    )
    return " ".join(word.text for word in ranked[:4])
