from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""

    return json.loads(path.read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0.0 / 0.5 / 1.0 depending on how many expected facts appear."""

    if not expected:
        return 0.0
    norm_answer = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight offline quality score in [0.0, 5.0]."""

    if not answer.strip():
        return 0.0
    score = 1.0 + 3.5 * recall_points(answer, expected)
    if len(answer.strip()) >= 15:
        score += 0.5
    return min(5.0, round(score, 2))


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over a list of conversations."""

    user_ids = {conv["user_id"] for conv in conversations}
    before_bytes = sum(agent.memory_file_size(uid) for uid in user_ids)

    total_agent_tokens = 0
    total_prompt_tokens = 0
    total_compactions = 0
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv in conversations:
        user_id = conv["user_id"]
        train_thread = f"{conv['id']}_train"
        for turn in conv["turns"]:
            agent.reply(user_id, train_thread, turn)

        total_agent_tokens += agent.token_usage(train_thread)
        total_prompt_tokens += agent.prompt_token_usage(train_thread)
        total_compactions += agent.compaction_count(train_thread)

        for idx, rq in enumerate(conv["recall_questions"]):
            recall_thread = f"{conv['id']}_recall_{idx}"
            result = agent.reply(user_id, recall_thread, rq["question"])
            answer = result["response"]
            expected = rq.get("expected_contains", [])

            total_agent_tokens += agent.token_usage(recall_thread)
            total_prompt_tokens += agent.prompt_token_usage(recall_thread)
            total_compactions += agent.compaction_count(recall_thread)

            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    after_bytes = sum(agent.memory_file_size(uid) for uid in user_ids)
    avg_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
    avg_quality = sum(quality_scores) / len(quality_scores) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=total_agent_tokens,
        prompt_tokens_processed=total_prompt_tokens,
        recall_score=round(avg_recall, 4),
        response_quality=round(avg_quality, 2),
        memory_growth_bytes=after_bytes - before_bytes,
        compactions=total_compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a markdown table."""

    header = (
        "| Agent | Agent tokens only | Prompt tokens processed | "
        "Cross-session recall | Response quality | Memory growth (bytes) | Compactions |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for row in rows:
        lines.append(
            f"| {row.agent_name} | {row.agent_tokens_only} | {row.prompt_tokens_processed} | "
            f"{row.recall_score:.2f} | {row.response_quality:.2f} | "
            f"{row.memory_growth_bytes} | {row.compactions} |"
        )
    return "\n".join(lines)


def _run_suite(title: str, dataset_path: Path, base_config) -> None:
    conversations = load_conversations(dataset_path)
    rows: list[BenchmarkRow] = []
    for name, cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        with tempfile.TemporaryDirectory() as tmp_dir:
            suite_config = replace(base_config, state_dir=Path(tmp_dir))
            agent = cls(config=suite_config, force_offline=True)
            rows.append(run_agent_benchmark(name, agent, conversations, suite_config))
    print(f"\n### {title}\n")
    print(format_rows(rows))


def main() -> None:
    """Run both Standard and Long-Context Stress benchmark suites."""

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    _run_suite("Standard Benchmark", root / "lab" / "raw-data" / "conversations.json", config)
    _run_suite("Long-Context Stress Benchmark", root / "lab" / "raw-data" / "advanced_long_context.json", config)


if __name__ == "__main__":
    main()
