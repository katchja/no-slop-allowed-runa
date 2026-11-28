"""Brief parsing (Requirement 1)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional
from urllib.parse import urlparse


class BriefError(Exception):
    pass


@dataclass
class Brief:
    path: str
    name: str
    title: Optional[str]
    url: Optional[str]
    description: str
    title_source: str = "brief"

    def text(self) -> str:
        parts = [p for p in (self.title, self.description) if p]
        return "\n".join(parts)

    def host(self) -> Optional[str]:
        if not self.url:
            return None
        host = urlparse(self.url).netloc
        return host[4:] if host.startswith("www.") else host


_URL_RE = re.compile(r"https?://[^\s<>\"')\]]+", re.I)


def parse_brief(path: str) -> Brief:
    p = Path(path)
    name = p.stem
    try:
        raw = p.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise BriefError("cannot read the Brief file %s: %s" % (path, exc))
    lines = [ln.rstrip() for ln in raw.splitlines()]
    title: Optional[str] = None
    title_source = "brief"
    url: Optional[str] = None
    body: List[str] = []
    for ln in lines:
        stripped = ln.strip()
        if stripped in ("---", "***", "___"):
            continue
        heading = re.match(r"^#{1,3}\s+(.+?)\s*#*$", stripped)
        if heading and title is None:
            title = heading.group(1).strip()
            continue
        field = re.match(r"(?i)^title:\s*(.+)$", stripped)
        if field and title is None:
            title = field.group(1).strip()
            title_source = "brief_field"
            continue
        url_field = re.match(r"(?i)^(?:url|link|website):\s*(\S+)\s*$", stripped)
        if url_field and url is None:
            url = url_field.group(1).rstrip(".,;")
            continue
        bare = _URL_RE.fullmatch(stripped)
        if bare and url is None:
            url = stripped.rstrip(".,;")
            continue
        body.append(stripped)
    if url is None:
        found = _URL_RE.search(raw)
        if found:
            url = found.group(0).rstrip(".,;")
    # Collapse blank-line runs and join description text.
    description = re.sub(r"\n{2,}", "\n", "\n".join(body)).strip()
    description = re.sub(r"[ \t]+", " ", description)
    if not (title and re.search(r"\w", title)) and not re.search(r"\w", description):
        raise BriefError("the Brief has neither a title nor a description")
    return Brief(path=str(path), name=name, title=title, url=url, description=description, title_source=title_source)
