"""Split data/raw/*.md pages into chunks for embedding.

The scraper saved plain text, so HTML headings are gone. We recognise
headings with simple, explainable rules (see is_heading) and also accept
markdown "#" headings, in case the data is ever saved with them.
"""
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

MAX_CHARS = 1000      # a text chunk is cut at line boundaries above this size
MIN_BODY_CHARS = 150  # a section with less text is merged into the next one
TERMINAL = (".", ",", ";", ":", "!", "%", "₾")
IMAGE_COMMENT = re.compile(r"<!--\s*transcribed from image:\s*(\S+)\s*-->")


@dataclass
class Chunk:
    doc_id: str          # file name without .md, e.g. "deposit_term"
    position: int        # order inside the document
    title: str
    url: str
    category: str
    section: str         # nearest heading(s), e.g. "პირობები"
    content: str         # the text we show and give to the LLM
    from_image: bool = False
    image_url: str | None = None

    @property
    def embed_text(self) -> str:
        # Title and section help retrieval: a lone "100 ერთეული" means
        # nothing, "ვადიანი ანაბარი — პირობები\n100 ერთეული" does.
        return f"{self.title} — {self.section}\n{self.content}"

    @property
    def id(self) -> str:
        # Content-addressed id: same text -> same id, so re-running
        # ingestion does not create duplicates.
        key = f"{self.doc_id}|{self.section}|{self.content}"
        return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


@dataclass
class Section:
    headings: list[str]
    lines: list[str] = field(default_factory=list)
    rows: list[str] = field(default_factory=list)   # transcribed table rows
    image_url: str | None = None

    @property
    def label(self) -> str:
        return " > ".join(self.headings[-2:])

    def body_chars(self) -> int:
        return sum(len(line) for line in self.lines)


def parse_front_matter(raw: str) -> tuple[dict, str]:
    """'---\\nkey: value\\n---\\nbody' -> ({key: value}, body)."""
    _, header, body = raw.split("---", 2)
    meta = {}
    for line in header.strip().splitlines():
        key, value = line.split(":", 1)
        meta[key.strip()] = value.strip()
    return meta, body


def is_heading(line: str) -> bool:
    if line.startswith("#"):
        return True
    if line.endswith("?") and len(line) <= 150:   # FAQ questions, "როგორ...?"
        return True
    # short title-like line: no sentence punctuation, no "key: value", no numbers
    return (len(line) <= 45 and not line.endswith(TERMINAL)
            and ":" not in line and not re.search(r"\d", line))


def split_sections(body: str, title: str) -> list[Section]:
    sections = [Section(headings=[title])]
    in_table = False
    for raw_line in body.splitlines():
        line = raw_line.strip().lstrip("﻿")
        if not line:
            in_table = False          # a blank line ends a transcribed table
            continue
        match = IMAGE_COMMENT.fullmatch(line)
        if match:                     # table starts: rows get their own section
            sections.append(Section(headings=list(sections[-1].headings),
                                    image_url=match.group(1)))
            in_table = True
            continue
        if in_table:
            sections[-1].rows.append(line)
        elif is_heading(line):
            sections.append(Section(headings=[line.lstrip("# ").strip()]))
        else:
            sections[-1].lines.append(line)
    return merge_short(sections)


def merge_short(sections: list[Section]) -> list[Section]:
    """Carry tiny sections forward, so a heading is never a chunk alone."""
    merged, carry = [], None
    for sec in sections:
        if carry:
            # a table section already copied its heading; don't repeat it
            sec.headings = carry.headings + [h for h in sec.headings
                                             if h not in carry.headings]
            sec.lines = carry.lines + sec.lines
            carry = None
        if not sec.rows and sec.body_chars() < MIN_BODY_CHARS:
            carry = sec
        else:
            merged.append(sec)
    if carry and carry.lines:
        merged.append(carry)
    return merged


def pack_lines(lines: list[str]) -> list[str]:
    """Join lines into pieces of at most MAX_CHARS, never cutting a line."""
    pieces, current = [], []
    for line in lines:
        if current and len("\n".join(current + [line])) > MAX_CHARS:
            pieces.append("\n".join(current))
            current = []
        current.append(line)
    if current:
        pieces.append("\n".join(current))
    return pieces


def chunk_document(path: Path) -> list[Chunk]:
    meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
    base = dict(doc_id=path.stem, title=meta["title"], url=meta["url"],
                category=meta["category"])
    chunks = []
    for sec in split_sections(body, meta["title"]):
        for text in pack_lines(sec.lines):
            chunks.append(Chunk(position=len(chunks), section=sec.label,
                                content=text, **base))
        for row in sec.rows:   # each table row is already self-contained
            chunks.append(Chunk(position=len(chunks), section=sec.label,
                                content=row, from_image=True,
                                image_url=sec.image_url, **base))
    return chunks


def chunk_folder(folder: Path = Path("data/raw")) -> list[Chunk]:
    return [c for p in sorted(folder.glob("*.md")) for c in chunk_document(p)]
