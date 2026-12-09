"""Parse the six HTML files into one benefit record per fund and tier."""

from __future__ import annotations

import re
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "assignment" / "phase2_data"
TIERS = ("זהב", "כסף", "ארד")
FUNDS = ("מכבי", "מאוחדת", "כללית")
HEADER_LABELS = {"שם הטיפול", "שם השירות", "שם הסדנה"}


@dataclass(frozen=True)
class Record:
    kind: str
    file: str
    domain: str
    service: str
    fund: str
    tier: str
    text: str

    def sentence(self) -> str:
        bits = [self.domain, self.service, self.fund, self.tier, self.text]
        return " | ".join(bit for bit in bits if bit)


@dataclass
class Catalog:
    records: list[Record]

    @property
    def benefits(self) -> list[Record]:
        return [record for record in self.records if record.kind == "benefit"]


class _PageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.skip = 0
        self.capture: str | None = None
        self.buf: list[str] = []
        self.h2 = ""
        self.paragraphs: list[str] = []
        self.items: list[str] = []
        self.rows: list[list[str]] = []
        self.row: list[str] = []
        self.in_table = False

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in {"script", "style"}:
            self.skip += 1
            return
        if tag == "table":
            self.in_table = True
        if tag in {"h2", "p", "li"}:
            self.capture = tag
            self.buf = []
        if tag in {"td", "th"} and self.in_table:
            self.capture = "cell"
            self.buf = []
        if tag == "br" and self.capture == "cell":
            self.buf.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self.skip:
            self.skip -= 1
            return
        if tag == "table":
            self.in_table = False
        if tag == self.capture and tag in {"h2", "p", "li"}:
            text = _clean(" ".join(self.buf))
            if tag == "h2" and text:
                self.h2 = text
            elif tag == "p" and text:
                self.paragraphs.append(text)
            elif tag == "li" and text:
                self.items.append(text)
            self.capture = None
        if tag in {"td", "th"} and self.capture == "cell":
            self.row.append(_clean("".join(self.buf)))
            self.capture = None
        if tag == "tr" and self.row:
            self.rows.append(self.row)
            self.row = []

    def handle_data(self, data: str) -> None:
        if self.skip or self.capture is None:
            return
        self.buf.append(data)


def load_catalog(directory: Path | None = None) -> Catalog:
    root = directory or DATA_DIR
    records: list[Record] = []
    for path in sorted(root.glob("*.html")):
        records.extend(_file_records(path))
    return Catalog(records)


def _file_records(path: Path) -> list[Record]:
    parser = _PageParser()
    parser.feed(path.read_text(encoding="utf-8"))
    domain = parser.h2 or path.stem
    records: list[Record] = []
    intro = parser.paragraphs[0] if parser.paragraphs else ""
    if intro:
        records.append(Record("intro", path.name, domain, "", "", "", intro))
    descriptions = {}
    for item in parser.items:
        name, _, description = item.partition(":")
        name = _clean(name)
        descriptions[name] = _clean(description) or _clean(item)
        records.append(Record("description", path.name, domain, name, "", "", descriptions[name]))
    if not parser.rows:
        return records
    headers = [_clean(cell) for cell in parser.rows[0]]
    for row in parser.rows[1:]:
        if not row or _clean(row[0]) in HEADER_LABELS:
            continue
        service = _clean(row[0])
        for index, header in enumerate(headers[1:], start=1):
            if header not in FUNDS or index >= len(row):
                continue
            for tier, benefit in _tiers(row[index]):
                records.append(Record("benefit", path.name, domain, service, header, tier, benefit))
    return records


def _tiers(cell: str) -> list[tuple[str, str]]:
    parts = re.split(r"(?=זהב:|כסף:|ארד:)", cell)
    found: list[tuple[str, str]] = []
    for part in parts:
        match = re.match(r"(זהב|כסף|ארד):\s*(.*)", part, flags=re.S)
        if not match:
            continue
        benefit = _clean(match.group(2).replace("\n", " "))
        if benefit:
            found.append((match.group(1), benefit))
    return found


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()
