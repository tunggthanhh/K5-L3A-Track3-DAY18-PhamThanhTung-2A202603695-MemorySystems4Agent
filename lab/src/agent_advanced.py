from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B / Advanced Agent with within-session, persistent User.md, and compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between offline mode and live mode."""

        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic advanced path with persistent User.md and compact memory."""

        updates = extract_profile_updates(message)
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        self.compact_memory.append(thread_id, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

        response = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(thread_id, "assistant", response)

        turn_tokens = estimate_tokens(message) + estimate_tokens(response)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens

        return {
            "response": response,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate the context carried into one turn: User.md + summary + recent messages."""

        ctx = self.compact_memory.context(thread_id)
        profile_text = self.profile_store.read_text(user_id)
        summary_text = str(ctx.get("summary", ""))
        recent_tokens = sum(estimate_tokens(m.get("content", "")) for m in ctx.get("messages", []))
        return estimate_tokens(profile_text) + estimate_tokens(summary_text) + recent_tokens

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Return a deterministic answer using persisted memory."""

        facts = self.profile_store.read_facts(user_id)
        lowered = message.casefold()

        is_question = "?" in message or any(
            kw in lowered
            for kw in ("nhắc lại", "là gì", "tên gì", "ở đâu", "nghề gì", "thích", "đâu mới là")
        )

        if is_question and facts:
            parts: list[str] = []
            if "tên" in lowered and "name" in facts:
                parts.append(f"Tên: {facts['name']}")
            if any(k in lowered for k in ("nghề", "làm gì", "công việc")) and "profession" in facts:
                parts.append(f"Nghề nghiệp hiện tại: {facts['profession']}")
            if any(k in lowered for k in ("ở đâu", "nơi ở", "sống", "thành phố")) and "location" in facts:
                parts.append(f"Nơi ở hiện tại: {facts['location']}")
            if any(k in lowered for k in ("style", "phong cách", "kiểu trả lời")) and "response_style" in facts:
                parts.append(f"Style trả lời: {facts['response_style']}")
            if any(k in lowered for k in ("đồ uống", "uống")) and "favorite_drink" in facts:
                parts.append(f"Đồ uống yêu thích: {facts['favorite_drink']}")
            if any(k in lowered for k in ("món ăn", "ăn")) and "favorite_food" in facts:
                parts.append(f"Món ăn yêu thích: {facts['favorite_food']}")
            if any(k in lowered for k in ("quan tâm", "kỹ thuật", "lĩnh vực")) and "interests" in facts:
                parts.append(f"Mối quan tâm: {facts['interests']}")
            if any(k in lowered for k in ("thú cưng", "nuôi")) and "pet" in facts:
                parts.append(f"Thú cưng: {facts['pet']}")

            if not parts:
                parts = [f"{k}: {v}" for k, v in facts.items()]
            return " | ".join(parts)

        if facts:
            return f"Đã cập nhật và ghi nhớ hồ sơ ({len(facts)} mục)."
        return f"Đã ghi nhận: {message[:80]}"

    def _maybe_build_langchain_agent(self):
        return build_chat_model(self.config.model)
