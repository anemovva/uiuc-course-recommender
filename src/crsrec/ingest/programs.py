"""Parse degree program pages into requirement sections.

The catalog's program pages carry their requirement structure in ashape that
is easy to misread: section labels are bold *Paragraphs* rather than headings,
and a section's prose rules sit in ``couselistcomment`` spans interleaved with
the course list they govern. Getting this wrong silently turns "pick six
technical electives from this pool" into "take all 189 of them".

Sections are therefore classified by what they actually contain:

* codes only           -> ``specific``      every listed course is required
* codes **and** prose  -> ``minimum_count`` prose states a count; codes are the pool
* prose only           -> ``prose``         kept verbatim, never machine-evaluated
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Requirement section labels are bold paragraphs, not <h2>/<h3>.
_LABEL_RE = re.compile(r"<p>\s*<strong>(?P<name>.*?)</strong>\s*</p>", re.DOTALL)
_TABLE_RE = re.compile(r'<table class="sc_courselist".*?</table>', re.DOTALL)
_ROW_RE = re.compile(r"<tr[^>]*>(?P<body>.*?)</tr>", re.DOTALL)
_CODE_RE = re.compile(r'class="bubblelink code"[^>]*>(?P<code>.*?)</a>', re.DOTALL)
_COMMENT_RE = re.compile(
    r'<span class="courselistcomment[^"]*"[^>]*>(?P<text>.*?)</span>', re.DOTALL
)
_HOURS_CELL_RE = re.compile(r'<td class="hourscol"[^>]*>(?P<value>.*?)</td>', re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
_NSP_RE = re.compile(r"(?:&#160;|&nbsp;|\xa0)")

_MIN_HOURS_RE = re.compile(r"Minimum hours required for graduation:\s*(\d+)", re.I)
_UPPER_DIV_RE = re.compile(r"Minimum of\s*(\d+)\s*hours of upper-division", re.I)
_TOTAL_HOURS_RE = re.compile(r"total hours", re.I)
_PLAIN_INT_RE = re.compile(r"^\d+$")


@dataclass
class Section:
    name: str
    kind: str  # "specific" | "minimum_count" | "prose"
    hours: int | None
    codes: tuple[str, ...]
    text: str


@dataclass
class ProgramMeta:
    min_hours: int
    upper_div_min: int
    sections: list[Section] = field(default_factory=list)


def _clean(fragment: str) -> str:
    """Strip tags and normalise the non-breaking spaces the catalog uses."""
    text = _TAG_RE.sub(" ", fragment)
    text = _NSP_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def _parse_table(table_html: str) -> tuple[list[str], list[str], int | None]:
    codes: list[str] = []
    comments: list[str] = []
    hours: int | None = None

    for row in _ROW_RE.finditer(table_html):
        body = row.group("body")

        for match in _CODE_RE.finditer(body):
            code = _clean(match.group("code"))
            if code:
                codes.append(code)

        row_comments = [_clean(m.group("text")) for m in _COMMENT_RE.finditer(body)]
        comments.extend(c for c in row_comments if c)

        hours_cell = _HOURS_CELL_RE.search(body)
        if hours_cell and any(_TOTAL_HOURS_RE.search(c) for c in row_comments):
            value = _clean(hours_cell.group("value"))
            if _PLAIN_INT_RE.match(value):
                hours = int(value)

    return codes, comments, hours


def parse_program_page(html: str) -> ProgramMeta:
    """Parse a degree program page into graduation minimums and sections."""
    plain = _clean(html)

    min_match = _MIN_HOURS_RE.search(plain)
    upper_match = _UPPER_DIV_RE.search(plain)

    labels = [(m.start(), _clean(m.group("name"))) for m in _LABEL_RE.finditer(html)]
    tables = [(m.start(), m.group(0)) for m in _TABLE_RE.finditer(html)]

    sections: list[Section] = []
    for table_pos, table_html in tables:
        preceding = [name for pos, name in labels if pos < table_pos]
        name = preceding[-1] if preceding else "Untitled"

        codes, comments, hours = _parse_table(table_html)

        if codes and comments:
            kind = "minimum_count"
        elif codes:
            kind = "specific"
        else:
            kind = "prose"

        # The name leads the text so a section can always be identified from
        # its text alone, which is what the verbatim-prose requirement needs.
        text = "\n".join([name, *comments]).strip()

        sections.append(
            Section(
                name=name,
                kind=kind,
                hours=hours,
                codes=tuple(codes),
                text=text,
            )
        )

    return ProgramMeta(
        min_hours=int(min_match.group(1)) if min_match else 0,
        upper_div_min=int(upper_match.group(1)) if upper_match else 0,
        sections=sections,
    )