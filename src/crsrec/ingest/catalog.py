"""Parse catalog.illinois.edu subject pages into course rows.

The markup is stable, so this uses ``re`` rather than a full HTML parser:
it keeps the dependency surface small and the fixtures readable.

Credit values keep both bounds. The catalog writes "3 or 4 Hours", "2 to 4
Hours" and "0 to 4 Hours"; collapsing a range to its low bound silently
miscounts every credit budget the planner builds.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass

_BLOCK_SPLIT = re.compile(r'<div class="courseblock">')
_TITLE_RE = re.compile(
    r'<p class="courseblocktitle">.*?href="[^"]*?/terms/(?P<subj>[A-Z]+)/(\d+)"[^>]*>'
    r'(?P<body>.*?)</a>',
    re.DOTALL,
)
_DESC_RE = re.compile(r'<p class="courseblockdesc">(?P<body>.*?)</p>', re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_IAI_RE = re.compile(r"^\s*\[IAI Code:[^\]]*\]\s*")
_GENED_MARKER = "This course satisfies the General Education Criteria for:"
_PREREQ_RE = re.compile(r"\b(Prerequisites?:)", re.IGNORECASE)
_CREDIT_RE = re.compile(r"(\d+)\s*(?:or|to)\s*(\d+)", re.IGNORECASE)
_SINGLE_CREDIT_RE = re.compile(r"(\d+)")
# The catalog separates the three title fields with an en space entity and
# writes course codes with a non-breaking space.
_FIELD_SEP = re.compile(r"\s*(?:&#8194;|&emsp;|\u2003)\s*")


@dataclass(frozen=True)
class RawCourse:
    code: str
    subject: str
    number: str
    title: str
    credits_min: int | None
    credits_max: int | None
    level: int | None
    description: str
    gen_ed: tuple[str, ...]
    prereq_text: str


def parse_credits(text: str) -> tuple[int, int]:
    """Return the (min, max) hour range for a catalog credit string.

    "3 Hours." -> (3, 3); "3 or 4 Hours." -> (3, 4); "0 to 4 Hours." -> (0, 4).
    Raises ValueError when no hour value is present.
    """
    if not text:
        raise ValueError("empty credit text")
    match = _CREDIT_RE.search(text)
    if match:
        lo, hi = int(match.group(1)), int(match.group(2))
        return (min(lo, hi), max(lo, hi))
    single = _SINGLE_CREDIT_RE.search(text)
    if single:
        value = int(single.group(1))
        return (value, value)
    raise ValueError(f"no credit value in {text!r}")


def _clean(text: str) -> str:
    """Strip tags, decode entities, and collapse whitespace."""
    text = _BR_RE.sub(" ", text)
    text = _TAG_RE.sub("", text)
    text = html.unescape(text)
    text = text.replace("\xa0", " ").replace("\u2003", " ").replace("\u2002", " ")
    return re.sub(r"\s+", " ", text).strip()


def _split_gen_ed(desc_html: str) -> tuple[str, tuple[str, ...]]:
    """Split a description into (prose, gen-ed tags).

    The GenEd sentence is a tag, not prose: it must not remain in the
    description that gets embedded and shown to the LLM.
    """
    if _GENED_MARKER not in desc_html:
        return desc_html, ()
    prose_html, _, tags_html = desc_html.partition(_GENED_MARKER)
    # Each criterion sits on its own <br/>-separated line after the marker.
    lines = [line.strip() for line in _BR_RE.split(tags_html)]
    tags = tuple(_clean(line) for line in lines if _clean(line))
    return prose_html, tags


def _split_prereq(description: str) -> str:
    """Return the prerequisite sentence, or "" when there is none."""
    match = _PREREQ_RE.search(description)
    if not match:
        return ""
    return description[match.start() :].strip()


def parse_subject_page(html_text: str, subject: str) -> list[RawCourse]:
    """Parse one catalog subject page into RawCourse values."""
    courses: list[RawCourse] = []
    for block in _BLOCK_SPLIT.split(html_text)[1:]:
        title_match = _TITLE_RE.search(block)
        desc_match = _DESC_RE.search(block)
        if not title_match:
            continue

        raw_title = title_match.group("body")
        # "CS 173 <ensp> Discrete Structures <ensp> credit: 3 Hours."
        fields = [part.strip() for part in _FIELD_SEP.split(raw_title)]
        code = _clean(fields[0]) if fields else ""
        title = _clean(fields[1]) if len(fields) > 1 else ""
        credit_field = next((f for f in fields if f.lower().startswith("credit")), "")

        credits_min = credits_max = None
        if credit_field:
            try:
                credits_min, credits_max = parse_credits(credit_field)
            except ValueError:
                credits_min = credits_max = None

        number = title_match.group(2)
        level = int(number) if number.isdigit() else None

        desc_html = desc_match.group("body") if desc_match else ""
        prose_html, gen_ed = _split_gen_ed(desc_html)
        description = _clean(prose_html)
        description = _IAI_RE.sub("", description).strip()

        courses.append(
            RawCourse(
                code=code,
                subject=subject,
                number=number,
                title=title,
                credits_min=credits_min,
                credits_max=credits_max,
                level=level,
                description=description,
                gen_ed=gen_ed,
                prereq_text=_split_prereq(description),
            )
        )
    return courses