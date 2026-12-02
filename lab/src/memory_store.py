from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_NOISE_MARKERS = (
    "câu đùa",
    "đùa thôi",
    "nói đùa",
    "nơi đi họp",
    "đi họp",
    "chỉ là họp",
    "công tác",
    "ghé qua",
    "tạm thời",
    "giả sử",
    "nếu ai đó",
)

_QUESTION_PREFIXES = (
    "cho mình hỏi",
    "mình hỏi",
    "bạn cho hỏi",
    "có phải",
    "liệu",
)


def estimate_tokens(text: str) -> int:
    """Estimate token count from character length (~4 chars/token)."""

    cleaned = normalize_text(text)
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        """Map a user_id safely to `<root_dir>/<safe_user_id>/User.md`."""

        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string")
        raw = user_id.strip()
        if ".." in raw or "/" in raw or "\\" in raw or "\x00" in raw:
            raise ValueError(f"Unsafe user_id: {user_id!r}")

        slug = re.sub(r"[^a-zA-Z0-9._-]", "_", raw)
        if slug != raw:
            digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
            folder = f"{slug}_{digest}"
        else:
            folder = slug

        target = (self.root_dir / folder / "User.md").resolve()
        root_resolved = self.root_dir.resolve()
        if root_resolved not in target.parents:
            raise ValueError(f"Resolved path escapes root_dir: {target}")
        return self.root_dir / folder / "User.md"

    def read_text(self, user_id: str) -> str:
        """Return `User.md` content or empty string if not created yet."""

        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        """Write markdown content to `User.md` and return its path."""

        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        """Replace one occurrence of `search_text` in `User.md`."""

        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        """Return the current `User.md` file size in bytes."""

        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def read_facts(self, user_id: str) -> dict[str, str]:
        """Parse `- **key**: value` lines from `User.md`."""

        facts: dict[str, str] = {}
        for line in self.read_text(user_id).splitlines():
            match = re.match(r"^\s*-\s*\*\*([a-zA-Z0-9_]+)\*\*:\s*(.+?)\s*$", line)
            if match:
                facts[match.group(1)] = match.group(2)
        return facts

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path:
        """Merge new facts into `User.md` and persist."""

        facts = self.read_facts(user_id)
        for key, value in updates.items():
            cleaned = normalize_text(value)
            if cleaned:
                facts[key] = cleaned
        lines = ["# User Profile", ""]
        for key, value in facts.items():
            lines.append(f"- **{key}**: {value}")
        return self.write_text(user_id, "\n".join(lines) + "\n")


def _is_noise_or_question(sentence: str) -> bool:
    lowered = sentence.casefold()
    if sentence.endswith("?"):
        return True
    if any(lowered.startswith(prefix) for prefix in _QUESTION_PREFIXES):
        return True
    if any(marker in lowered for marker in _NOISE_MARKERS):
        return True
    return False


def _clean_value(value: str) -> str:
    cleaned = normalize_text(value).strip(" .!?;:,\"'")
    cleaned = re.split(r"\s+(?:chứ không|không còn|thay vì|nhưng)\b", cleaned, maxsplit=1, flags=re.IGNORECASE)[0]
    return cleaned.strip(" .!?;:,\"'")


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts."""

    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        if _is_noise_or_question(sentence):
            continue

        # Name
        name_match = re.search(
            r"(?:mình tên là|tên mình là|mình tên|tên là|gọi mình là)\s+([^,.!?;]+)",
            sentence,
            flags=re.IGNORECASE,
        )
        if name_match:
            val = _clean_value(name_match.group(1))
            if val:
                updates["name"] = val

        # Location (use known locations, preferring the last positive mention if corrected)
        loc_matches = find_known_locations(sentence)
        if loc_matches and re.search(
            r"\b(?:ở|sống tại|chuyển về|chuyển sang|chuyển vào|chuyển ra|định cư|hiện tại)\b",
            sentence,
            flags=re.IGNORECASE,
        ):
            # If sentence has a correction like "ở X chứ không còn ở Y", X is before "chứ không"
            positive_part = re.split(r"\b(?:chứ không|không còn)\b", sentence, maxsplit=1, flags=re.IGNORECASE)[0]
            pos_locs = find_known_locations(positive_part)
            if pos_locs:
                updates["location"] = pos_locs[-1][0]
            else:
                updates["location"] = loc_matches[-1][0]

        # Profession
        prof_match = re.search(
            r"(?:hiện tại mình làm|mình làm nghề|mình đang làm|chuyển sang làm|nghề nghiệp(?: hiện tại)? là|mình làm|mình là)\s+([^,.!?;]+)",
            sentence,
            flags=re.IGNORECASE,
        )
        if prof_match:
            val = _clean_value(prof_match.group(1))
            if val and not any(w in val.casefold() for w in ("người", "bạn", "đùa")):
                updates["profession"] = val

        # Response style
        style_match = re.search(
            r"(?:style trả lời(?: mình thích)?|trả lời theo kiểu|trả lời giúp mình|thích câu trả lời|muốn trả lời)\s*(?:là|:)?\s*([^.!?;]+)",
            sentence,
            flags=re.IGNORECASE,
        )
        if style_match:
            val = _clean_value(style_match.group(1))
            if val:
                updates["response_style"] = val

        # Interests
        int_match = re.search(
            r"(?:quan tâm(?: đến| tới)?|đang tìm hiểu(?: về)?|hứng thú với)\s+([^.!?;]+)",
            sentence,
            flags=re.IGNORECASE,
        )
        if int_match:
            val = _clean_value(int_match.group(1))
            if val:
                updates["interests"] = val

        # Favorite drink
        drink_match = re.search(
            r"(?:đồ uống yêu thích(?: là)?|thích uống)\s+([^,.!?;]+)",
            sentence,
            flags=re.IGNORECASE,
        )
        if drink_match:
            val = _clean_value(drink_match.group(1))
            if val:
                updates["favorite_drink"] = val

        # Favorite food
        food_match = re.search(
            r"(?:món ăn yêu thích(?: là)?|thích ăn)\s+([^,.!?;]+)",
            sentence,
            flags=re.IGNORECASE,
        )
        if food_match:
            val = _clean_value(food_match.group(1))
            if val:
                updates["favorite_food"] = val

        # Pet
        pet_match = re.search(
            r"(?:nuôi một|nuôi|thú cưng(?: là)?)\s+([^,.!?;]+)",
            sentence,
            flags=re.IGNORECASE,
        )
        if pet_match:
            val = _clean_value(pet_match.group(1))
            if val:
                updates["pet"] = val

    return updates


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages."""

    if not messages:
        return ""
    selected = messages[-max_items:] if len(messages) > max_items else messages
    parts: list[str] = []
    for msg in selected:
        role = msg.get("role", "user")
        content = normalize_text(msg.get("content", ""))
        if not content:
            continue
        snippet = content[:100] + ("..." if len(content) > 100 else "")
        parts.append(f"{role}: {snippet}")
    return " | ".join(parts)


@dataclass
class CompactMemoryManager:
    """Compact memory for long threads."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, Any]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, Any]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def append(self, thread_id: str, role: str, content: str) -> None:
        """Append a message and compact older messages if over threshold."""

        thread = self._ensure_thread(thread_id)
        thread["messages"].append({"role": role, "content": content})

        total_tokens = estimate_tokens(thread["summary"]) + sum(
            estimate_tokens(m["content"]) for m in thread["messages"]
        )
        if total_tokens > self.threshold_tokens and len(thread["messages"]) > self.keep_messages:
            cutoff = len(thread["messages"]) - self.keep_messages
            older = thread["messages"][:cutoff]
            recent = thread["messages"][cutoff:]
            new_summary = summarize_messages(older)
            if thread["summary"]:
                combined = f"{thread['summary']} || {new_summary}" if new_summary else thread["summary"]
            else:
                combined = new_summary
            thread["summary"] = combined[:600]
            thread["messages"] = recent
            thread["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, Any]:
        """Return per-thread state with keys `messages`, `summary`, `compactions`."""

        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        thread = self.state[thread_id]
        return {
            "messages": list(thread["messages"]),
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        """Return number of compactions for this thread."""

        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])
