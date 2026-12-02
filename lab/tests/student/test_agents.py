from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import UserProfileStore


def make_config(tmp_path: Path):
    """Build an isolated config for tests with a low compact threshold."""

    base = load_config()
    return replace(
        base,
        state_dir=tmp_path,
        compact_threshold_tokens=60,
        compact_keep_messages=2,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, updated, and edited."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("user_a") == ""
    assert store.file_size("user_a") == 0

    store.write_text("user_a", "# User Profile\n- **location**: Hà Nội\n")
    assert "Hà Nội" in store.read_text("user_a")
    assert store.file_size("user_a") > 0

    changed = store.edit_text("user_a", "Hà Nội", "Đà Nẵng")
    assert changed is True
    assert "Đà Nẵng" in store.read_text("user_a")
    assert "Hà Nội" not in store.read_text("user_a")
    assert store.edit_text("user_a", "Không tồn tại", "Huế") is False


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(config=cfg, force_offline=True)
    for i in range(6):
        agent.reply("u1", "thread_long", f"Đây là tin nhắn số {i} có nội dung khá dài để kích hoạt nén ngữ cảnh.")

    assert agent.compaction_count("thread_long") >= 1
    ctx = agent.compact_memory.context("thread_long")
    assert len(ctx["messages"]) == cfg.compact_keep_messages
    assert ctx["summary"] != ""


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify advanced remembers across sessions and baseline does not."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(config=cfg, force_offline=True)
    advanced = AdvancedAgent(config=cfg, force_offline=True)

    intro = "Mình tên là Minh. Hiện tại mình ở Đà Nẵng và thích uống cà phê sữa đá."
    baseline.reply("u_minh", "t1", intro)
    advanced.reply("u_minh", "t1", intro)

    b_ans = baseline.reply("u_minh", "t2", "Mình tên gì và ở đâu?")["response"]
    a_ans = advanced.reply("u_minh", "t2", "Mình tên gì và ở đâu?")["response"]

    assert "Minh" not in b_ans
    assert "Minh" in a_ans
    assert "Đà Nẵng" in a_ans


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare prompt load of baseline vs advanced on a long thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(config=cfg, force_offline=True)
    advanced = AdvancedAgent(config=cfg, force_offline=True)

    for i in range(10):
        msg = f"Lượt {i}: mình đang kiểm tra khả năng nén lịch sử hội thoại dài của hệ thống memory."
        baseline.reply("u_load", "t_load", msg)
        advanced.reply("u_load", "t_load", msg)

    assert advanced.compaction_count("t_load") >= 1
    assert advanced.prompt_token_usage("t_load") < baseline.prompt_token_usage("t_load")
