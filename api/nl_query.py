"""Rule-based natural-language query layer (no LLM).

Supported intents
-----------------
* summary:       "what changed on my desk in the last 30 minutes"
* moved:         "did the laptop move", "where did the cup go"
* disappeared:   "which object disappeared", "is the phone gone"
* appeared:      "what appeared", "was anything added"
* where:         "where is the laptop", "where was the bottle last seen"

The parser extracts a time window, an object label (with synonyms) and an
intent, then queries the changes table.  Answers are short structured facts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from memory.object_memory import ObjectMemory
from spatial.scene_graph import direction_name
from versioning import history

SYNONYMS: dict[str, list[str]] = {
    "laptop": ["laptop", "macbook", "notebook computer", "computer", "pc"],
    "cell phone": ["cell phone", "phone", "iphone", "mobile", "smartphone"],
    "cup": ["cup", "mug", "coffee cup", "teacup"],
    "bottle": ["bottle", "water bottle", "flask"],
    "book": ["book", "notebook", "textbook"],
    "keyboard": ["keyboard"],
    "mouse": ["mouse"],
    "backpack": ["backpack", "bag", "rucksack"],
    "vase": ["vase"],
    "potted plant": ["plant", "potted plant"],
    "scissors": ["scissors"],
    "remote": ["remote", "remote control"],
    "tv": ["monitor", "screen", "tv", "display"],
    "banana": ["banana"],
    "apple": ["apple"],
    "bowl": ["bowl"],
    "chair": ["chair"],
    "bottle opener": ["opener"],
}

TIME_UNITS = {
    "minute": 1 / 60.0,
    "minutes": 1 / 60.0,
    "min": 1 / 60.0,
    "mins": 1 / 60.0,
    "hour": 1.0,
    "hours": 1.0,
    "hr": 1.0,
    "hrs": 1.0,
    "day": 24.0,
    "days": 24.0,
    "week": 24.0 * 7,
    "weeks": 24.0 * 7,
}

SUMMARY_RE = re.compile(r"\b(what|which).*(chang|happen|different)|\bany changes\b|\bchanges\b")
MOVE_RE = re.compile(r"\b(move|moved|moving|shift|shifted|reposition|relocat|go|went)\b")
GONE_RE = re.compile(r"\b(disappear|disappeared|gone|missing|removed|remove|taken|vanished|no longer)\b")
NEW_RE = re.compile(r"\b(appear|appeared|added|add|new|showed up|show up)\b")
WHERE_RE = re.compile(r"\bwhere\b")


@dataclass
class ParsedQuery:
    question: str
    intent: str
    label: str | None = None
    since: datetime | None = None
    until: datetime | None = None
    window_minutes: int | None = None
    raw_label: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class QueryAnswer:
    question: str
    intent: str
    answer: str
    filters: dict[str, Any]
    changes: list[dict[str, Any]]
    counts: dict[str, int]
    objects: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "intent": self.intent,
            "answer": self.answer,
            "filters": self.filters,
            "changes": self.changes,
            "counts": self.counts,
            "objects": self.objects,
        }


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().strip())


def extract_label(question: str) -> tuple[str | None, str | None]:
    q = _normalize(question)
    # Longest synonym first prevents "phone" matching inside "headphone".
    options: list[tuple[str, str]] = []
    for canonical, synonyms in SYNONYMS.items():
        for syn in synonyms + [canonical]:
            options.append((syn, canonical))
    for syn, canonical in sorted(options, key=lambda x: len(x[0]), reverse=True):
        if re.search(rf"\b{re.escape(syn)}\b", q):
            return canonical, syn
    return None, None


def extract_window(question: str, now: datetime | None = None, default_minutes: int = 60) -> tuple[datetime | None, datetime | None, int | None]:
    q = _normalize(question)
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    m = re.search(
        r"(?:last|past|within|previous)\s+(\d+)\s*(minute|minutes|min|mins|hour|hours|hr|hrs|day|days|week|weeks)",
        q,
    )
    if m:
        amount = int(m.group(1))
        hours = amount * TIME_UNITS[m.group(2)]
        return now - timedelta(hours=hours), now, int(round(hours * 60))
    if re.search(r"\b(last|past)\s+(hour|hr)\b", q):
        return now - timedelta(hours=1), now, 60
    if re.search(r"\b(last|past)\s+(day|24 hours)\b", q):
        return now - timedelta(days=1), now, 1440
    if re.search(r"\btoday\b", q):
        start = now.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        return start, now, int((now - start).total_seconds() // 60)
    if re.search(r"\byesterday\b", q):
        end = now.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        return end - timedelta(days=1), end, 1440
    if re.search(r"\b(this week|last week|past week)\b", q):
        return now - timedelta(days=7), now, 7 * 1440
    if re.search(r"\b(since|after)\b", q):
        # "since 14:30" -> today at that time
        tm = re.search(r"(\d{1,2}):(\d{2})", q)
        if tm:
            start = now.astimezone(timezone.utc).replace(
                hour=int(tm.group(1)) % 24, minute=int(tm.group(2)) % 60, second=0, microsecond=0
            )
            if start > now:
                start -= timedelta(days=1)
            return start, now, int((now - start).total_seconds() // 60)
    if re.search(r"\b(all|ever|history|full)\b", q):
        return None, now, None
    # Most change questions implicitly mean the recent past.
    if re.search(r"\b(chang|move|disappear|appear|gone|missing|added|removed)\b", q):
        return now - timedelta(minutes=default_minutes), now, default_minutes
    return None, now, None


def parse_query(question: str, now: datetime | None = None, default_window_minutes: int = 60) -> ParsedQuery:
    q = _normalize(question)
    label, raw_label = extract_label(q)
    since, until, window = extract_window(q, now=now, default_minutes=default_window_minutes)

    if WHERE_RE.search(q):
        intent = "where"
    elif MOVE_RE.search(q) and label:
        intent = "moved"
    elif GONE_RE.search(q):
        intent = "disappeared"
    elif NEW_RE.search(q):
        intent = "appeared"
    elif MOVE_RE.search(q):
        intent = "moved"
    elif SUMMARY_RE.search(q):
        intent = "summary"
    else:
        intent = "summary"

    return ParsedQuery(
        question=question,
        intent=intent,
        label=label,
        since=since,
        until=until,
        window_minutes=window,
        raw_label=raw_label,
    )


def _position_words(xy: list[float] | None) -> str:
    if not xy:
        return "unknown position"
    x, y = float(xy[0]), float(xy[1])
    h = "left" if x < 0.33 else ("right" if x > 0.67 else "center")
    v = "top" if y < 0.33 else ("bottom" if y > 0.67 else "middle")
    return f"{v}-{h} of the frame ({x:.0%}, {y:.0%})"


def _describe(change: dict[str, Any]) -> str:
    label = change.get("object_label", "object")
    delta = change.get("delta") or {}
    ctype = change["change_type"]
    if ctype == "moved":
        direction = delta.get("direction") or direction_name(
            float(delta.get("dx_px", 0)), float(delta.get("dy_px", 0))
        )
        dist = delta.get("distance_px")
        dist_text = f" {float(dist):.0f}px" if dist is not None else ""
        return f"{label} moved {direction}{dist_text}"
    if ctype == "added":
        xy = delta.get("scene_xy")
        return f"{label} appeared at the {_position_words(xy)}"
    if ctype == "removed":
        return f"{label} disappeared"
    return f"{label}: {ctype}"


def answer_question(
    conn,
    question: str,
    *,
    now: datetime | None = None,
    default_window_minutes: int = 60,
    memory: ObjectMemory | None = None,
) -> QueryAnswer:
    parsed = parse_query(question, now=now, default_window_minutes=default_window_minutes)
    rows = history.query_changes(
        conn,
        since=parsed.since,
        until=parsed.until,
        label=parsed.label,
        limit=500,
    )
    if parsed.intent == "moved":
        rows = [r for r in rows if r["change_type"] == "moved"]
    elif parsed.intent == "disappeared":
        rows = [r for r in rows if r["change_type"] == "removed"]
    elif parsed.intent == "appeared":
        rows = [r for r in rows if r["change_type"] == "added"]

    counts = {"added": 0, "removed": 0, "moved": 0}
    for row in rows:
        counts[row["change_type"]] = counts.get(row["change_type"], 0) + 1

    objects: list[dict[str, Any]] = []
    answer = _compose_answer(parsed, rows, counts, conn, memory)

    filters = {
        "label": parsed.label,
        "since": parsed.since.isoformat() if parsed.since else None,
        "until": parsed.until.isoformat() if parsed.until else None,
        "window_minutes": parsed.window_minutes,
    }
    return QueryAnswer(
        question=question,
        intent=parsed.intent,
        answer=answer,
        filters=filters,
        changes=[_public_change(r) for r in rows],
        counts=counts,
        objects=objects,
    )


def _public_change(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row.get("id"),
        "change_type": row.get("change_type"),
        "object_label": row.get("object_label"),
        "track_id": row.get("track_id"),
        "delta": row.get("delta") or {},
        "confidence": row.get("confidence"),
        "evidence_frame": row.get("evidence_frame"),
        "to_snapshot": row.get("to_snapshot"),
        "ts": row.get("to_ts"),
    }


def _compose_answer(parsed: ParsedQuery, rows: list[dict[str, Any]], counts: dict[str, int], conn, memory: ObjectMemory | None) -> str:
    label = parsed.label
    window = f" in the last {parsed.window_minutes} minutes" if parsed.window_minutes else ""
    subject = f" for {label}" if label else ""

    if parsed.intent == "where":
        if not label:
            return "Tell me which object you are looking for (for example: where is the laptop?)."
        latest = history.latest_snapshot(conn)
        if latest is not None:
            objects = history.get_objects(conn, int(latest["id"]))
            matches = [o for o in objects if o["label"].lower() == label]
            if matches:
                obj = matches[0]
                xy = obj.get("scene_xy") or [0.0, 0.0]
                return f"{label} is at the {_position_words(xy)} in snapshot {latest['id']} ({latest['ts']})."
        mem = memory or ObjectMemory().load_from_db(conn)
        entry = mem.last_known(label)
        if entry:
            return f"{label} is not in the latest snapshot; last seen at {_position_words(entry.scene_xy)} in snapshot {entry.last_snapshot_id} ({entry.last_seen})."
        return f"I have no record of a {label} in any snapshot."

    if not rows:
        if parsed.intent == "moved" and label:
            return f"No{subject} movement was recorded{window}. I cannot confirm that the {label} moved."
        if parsed.intent == "disappeared":
            return f"No{subject} removal was recorded{window}."
        if parsed.intent == "appeared":
            return f"No{subject} addition was recorded{window}."
        return f"No changes{subject} were recorded{window}."

    if parsed.intent == "moved":
        latest = rows[0]
        delta = latest.get("delta") or {}
        direction = delta.get("direction", "somewhere")
        distance = delta.get("distance_px")
        suffix = f" by about {float(distance):.0f}px" if distance is not None else ""
        return f"Yes, the {label} moved {direction}{suffix} (snapshot {latest['from_snapshot']} -> {latest['to_snapshot']})."

    if parsed.intent == "disappeared":
        labels = _unique_labels(rows)
        return f"{len(rows)} removal event(s){subject}{window}: {', '.join(labels)}."

    if parsed.intent == "appeared":
        labels = _unique_labels(rows)
        return f"{len(rows)} addition event(s){subject}{window}: {', '.join(labels)}."

    sentences = [_describe(r) for r in rows[:8]]
    tail = f" (+{len(rows) - 8} more)" if len(rows) > 8 else ""
    return f"{len(rows)} change(s){subject}{window}: " + "; ".join(sentences) + tail


def _unique_labels(rows: list[dict[str, Any]]) -> list[str]:
    seen: list[str] = []
    for row in rows:
        label = row.get("object_label", "object")
        if label not in seen:
            seen.append(label)
    return seen
