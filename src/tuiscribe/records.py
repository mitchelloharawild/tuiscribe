"""Transcript records: what goes into the `.jsonl` sidecar and gets rendered.

Times are session offsets in seconds; `Header.started_at` anchors them to wall
time. The sidecar is the source of truth; the Markdown is derived from it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from typing import Any

SPEAKER_FOR_CHANNEL = {"mic": "You", "system": "Remote"}


@dataclass(frozen=True)
class Header:
    started_at: datetime
    sources: dict[str, str]  # channel -> device description
    model: str
    type: str = field(default="header", init=False)


@dataclass(frozen=True)
class Segment:
    channel: str
    start: float
    end: float
    text: str
    speaker: str | None = None  # None -> derived from channel
    no_speech_prob: float | None = None
    avg_logprob: float | None = None
    # (start, end, word) in session seconds, each word with its leading space;
    # used to split the text where the speaker changes. None if not known.
    words: tuple[tuple[float, float, str], ...] | None = None
    type: str = field(default="segment", init=False)

    @property
    def label(self) -> str:
        return self.speaker or SPEAKER_FOR_CHANNEL.get(self.channel, self.channel)


Turn = tuple[float, float, str]  # (start, end, speaker)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def split_segment(seg: Segment, turns: Sequence[Turn]) -> list[Segment]:
    """Split `seg` into one segment per speaker turn, cutting its text between
    words (a word goes to the turn holding its midpoint). Returns [seg] when it
    can't be split: no word times, words that don't match the text, or every
    word in one turn (then that turn's speaker is used)."""
    if not turns:
        return [seg]
    if not seg.words or _norm("".join(w for _, _, w in seg.words)) != _norm(seg.text):
        return [seg]

    def speaker_at(t: float) -> str:
        for a, b, name in turns:
            if t < b:
                return name
        return turns[-1][2]

    parts: list[tuple[str, list[tuple[float, float, str]]]] = []
    for w in seg.words:
        name = speaker_at((w[0] + w[1]) / 2)
        if parts and parts[-1][0] == name:
            parts[-1][1].append(w)
        else:
            parts.append((name, [w]))
    if len(parts) == 1:
        return [replace(seg, speaker=parts[0][0])]
    out = []
    for i, (name, words) in enumerate(parts):
        start = seg.start if i == 0 else round((parts[i - 1][1][-1][1] + words[0][0]) / 2, 3)
        end = seg.end if i == len(parts) - 1 else round((words[-1][1] + parts[i + 1][1][0][0]) / 2, 3)
        out.append(replace(seg, start=start, end=max(end, start), text=_norm("".join(w for _, _, w in words)),
                           speaker=name, words=tuple(words)))  # fmt: skip
    return out


def apply_speakers(
    items: Iterable[Any],
    speakers: Mapping[tuple[str, float], str | None],
    turns: Mapping[tuple[str, float], Sequence[Turn]] | None = None,
) -> tuple[list[Any], int]:
    """Set the speaker of each segment keyed (channel, start) in `speakers`, and
    split those in `turns` where the speaker changes. Other records pass through.
    Returns the new records and how many segments changed."""
    turns = turns or {}
    out: list[Any] = []
    changed = 0
    for rec in items:
        key = (rec.channel, rec.start) if isinstance(rec, Segment) else None
        if key is None or key not in speakers:
            out.append(rec)
            continue
        new = replace(rec, speaker=speakers[key])
        parts = split_segment(new, turns[key]) if key in turns and speakers[key] is not None else [new]
        changed += parts != [rec]
        out += parts
    return out, changed


@dataclass(frozen=True)
class Note:
    """Manual note or heading inserted from the UI; `text` is raw Markdown."""

    at: float
    text: str
    type: str = field(default="note", init=False)

    @property
    def start(self) -> float:
        return self.at


@dataclass(frozen=True)
class Footer:
    ended_at: datetime
    duration: float
    segments: int
    type: str = field(default="footer", init=False)


Record = Header | Segment | Note | Footer
Item = Segment | Note  # things ordered on the timeline


def to_json(rec: Record) -> str:
    d = asdict(rec)
    if isinstance(rec, Segment) and rec.words is None:
        del d["words"]
    for k, v in d.items():
        if isinstance(v, datetime):
            d[k] = v.isoformat()
    return json.dumps(d, ensure_ascii=False)


def from_json(line: str) -> Record:
    d: dict[str, Any] = json.loads(line)
    kind = d.pop("type")
    if kind == "header":
        return Header(started_at=datetime.fromisoformat(d["started_at"]), sources=d["sources"], model=d["model"])
    if kind == "segment":
        if d.get("words") is not None:
            d["words"] = tuple((float(a), float(b), str(w)) for a, b, w in d["words"])
        return Segment(**d)
    if kind == "note":
        return Note(**d)
    if kind == "footer":
        return Footer(ended_at=datetime.fromisoformat(d["ended_at"]), duration=d["duration"], segments=d["segments"])
    raise ValueError(f"unknown record type {kind!r}")
