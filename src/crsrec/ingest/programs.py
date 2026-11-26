"""Parse Grainger degree-program pages into requirement sections.

The catalog marks requirement headings with ``<p><strong>Name</strong></p>``,
not ``<h2>``/``<h3>`` — the real headings on these pages are things like
"Sample Sequence" and school names, while the seven requirement labels sit in
bold paragraphs immediately above each ``<table class="sc_courselist">``.

Section classification drives everything downstream, so it is deliberately
conservative:

* codes + prose  -> ``minimum_count`` (the prose states a count; the codes are
  the pool it is drawn from — Technical Electives is 189 codes plus a
  "minimum of six" rule)
* codes only     -> ``specific``
* prose only     -> ``prose`` (kept verbatim, never evaluated)
"""

from __future__ import annotations

import html as html_lib
import re
from dataclasses import dataclass, field

_LABEL_RE = re.compile(r"<p>\s*<strong>(?P<name>.*?)</strong>\s*</p>", re.DOTALL)
_TABLE_RE = re.compile(
    r'<table class="sc_courselist"(?P<body>.*?)</table>', re.DOTALL
)
_ROW_RE = re.compile(r"<tr\b.*?</tr>", re.DOTALL)
_CODECOL_RE = re.compile(r'<td class="codecol">(.*?)</td>', re.DOTALL)
_COMMENT_RE = re.compile(
    r'<span class="courselistcomment[^"]*"[^>]*>(.*?)</span>', re.DOTALL
)
_BUBBLE_RE = re.compile(
    r'class="bubblelink code"[^>]*>(?P<code>[^<]+)</a>', re.DOTALL
)
_TAG_RE = re.compile(r"<[^>]+>")
_NBSP_RE = re.compile(r"[\s\u00a0\u2007\u202f]+")

_MIN_HOURS_RE = re.compile(r"Minimum hours required for graduation:\s*(\d+)")
_UPPER_DIV_RE = re.compile(r"Minimum of\s*(\d+)\s*hours of upper-division")
_TOTAL_HOURS_RE = re.compile(r"Total Hours of Curriculum to Graduate")


def _clean(text: str) -> str:
    """Strip tags, decode entities, and collapse every space variant."""
    text = _TAG_RE.sub(" ", text)
    text = html_lib.unescape(text)
    return _NBSP_RE.sub(" ", text).strip()


def _normalise_code(raw: str) -> str:
    """``CS\\xa0124`` -> ``CS 124``."""
    code = _clean(raw).upper()
    match = re.match(r"^([A-Z]{2,5})\s*(\d{3})$", code)
    if not match:
        return code
    return f"{match.group(1)} {match.group(2)}"


@dataclass
class Section:
    name: str
    kind: str  # "specific" | "minimum_count" | "prose"
    hours: int | None = None
    codes: tuple[str, ...] = ()
    text: str = ""


@dataclass
class ProgramMeta:
    min_hours: int | None = None
    upper_div_min: int | None = None
    sections: list[Section] = field(default_factory=list)


def _parse_table(body: str, name: str) -> Section:
    codes: list[str] = []
    seen: set[str] = set()
    prose: list[str] = []
    hours: int | None = None

    for row in _ROW_RE.finditer(body):
        row_html = row.group(0)

        comment_match = _COMMENT_RE.search(row_html)
        comment_text = _clean(comment_match.group(1)) if comment_match else ""

        code_cells = _CODECOL_RE.findall(row_html)
        row_codes: list[str] = []
        for cell in code_cells:
            for bubble in _BUBBLE_RE.finditer(cell):
                code = _normalise_code(bubble.group("code"))
                if code not in seen:
                    seen.add(code)
                    row_codes.append(code)
            if not row_codes:
                # A code cell with no bubble link still names a course.
                plain = _clean(cell)
                if re.match(r"^[A-Z]{2,5}\s*\d{3}$", plain):
                    code = _normalise_code(plain)
                    if code not in seen:
                        seen.add(code)
                        row_codes.append(code)
        codes.extend(row_codes)

        if comment_text:
            prose.append(comment_text)
            if _TOTAL_HOURS_RE.search(comment_text) and hours is None:
                hours_match = re.search(
                    r'<td class="hourscol">\s*(\d+)\s*</td>', row_html
                )
                if hours_match:
                    hours = int(hours_match.group(1))

    if codes and prose:
        kind = "minimum_count"
    elif codes:
        kind = "specific"
    else:
        kind = "prose"

    text = "\n".join([name, *prose]).strip()
    return Section(name=name, kind=kind, hours=hours, codes=tuple(codes), text=text)


def parse_program_page(page_html: str) -> ProgramMeta:
    """Parse a degree-program page into graduation minimums and sections."""
    meta = ProgramMeta()

    min_match = _MIN_HOURS_RE.search(page_html)
    if min_match:
        meta.min_hours = int(min_match.group(1))
    upper_match = _UPPER_DIV_RE.search(page_html)
    if upper_match:
        meta.upper_div_min = int(upper_match.group(1))

    # Record every label position so each table can claim the nearest one above.
    labels = [(m.start(), _clean(m.group("name"))) for m in _LABEL_RE.finditer(page_html)]

    for table in _TABLE_RE.finditer(page_html):
        preceding = [name for pos, name in labels if pos < table.start()]
        if not preceding:
            continue
        name = preceding[-1]
        meta.sections.append(_parse_table(table.group("body"), name))

    return meta