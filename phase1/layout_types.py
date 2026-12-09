"""The transcription Document Intelligence returns. Field names are not part of it."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class OcrWord:
    text: str
    confidence: float
    page: int = 1
    x: float = 0.0
    y: float = 0.0
    x0: float = 0.0
    y0: float = 0.0
    x1: float = 0.0
    y1: float = 0.0
    synthetic: bool = False

    @property
    def has_box(self) -> bool:
        return self.x1 > self.x0 and self.y1 > self.y0


@dataclass
class SelectionMark:
    state: str
    confidence: float
    nearby_text: str
    page: int = 1
    x: float = 0.0
    y: float = 0.0


@dataclass
class LayoutDocument:
    markdown: str
    words: list[OcrWord] = field(default_factory=list)
    selection_marks: list[SelectionMark] = field(default_factory=list)
    languages: list[str] = field(default_factory=list)
    pages: list[dict] = field(default_factory=list)
    dropped_digits: list[OcrWord] = field(default_factory=list)

    @property
    def readable(self) -> bool:
        return len([word for word in self.words if word.text.strip()]) >= 8
