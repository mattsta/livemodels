"""Erasing a conversation removes every derived copy of its text."""

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from livemodels.core.conversation import Conversation
from livemodels.storage.conversations import ConversationRepository
from livemodels.storage.privacy import purge_conversations
from livemodels.storage.training_data import TrainingDataRepository
from livemodels.training.formatter import TrainingFormatter
from livemodels.training.preference import PreferencePairGenerator
from livemodels.training.queue import SQLiteTrainingQueue


async def _seed(db: str) -> tuple[str, str]:
    repo, queue, pairs = (
        ConversationRepository(db),
        SQLiteTrainingQueue(db),
        TrainingDataRepository(db),
    )
    for r in (repo, queue, pairs):
        await r.initialize()
    ids = []
    for text in ("secret alpha", "keep beta"):
        conv = Conversation()
        conv.add_message("user", f"question {text}")
        reply = conv.add_message("assistant", f"answer {text}")
        reply.correction = f"better {text}"
        await repo.save(conv)
        for ex in TrainingFormatter().format_conversation(conv):
            await queue.enqueue(ex)
        await pairs.save_preference_pairs(
            PreferencePairGenerator(TrainingFormatter()).generate_from_corrections(conv)
        )
        ids.append(conv.id)
    for r in (repo, queue, pairs):
        await r.close()
    return ids[0], ids[1]


@pytest.mark.asyncio
async def test_purge_removes_all_copies(tmp_path: Path) -> None:
    db = f"sqlite+aiosqlite:///{tmp_path / 'p.db'}"
    gone, kept = await _seed(db)
    report = await purge_conversations(db, [gone, "nope"])
    assert (report.conversations, report.messages, report.queue_items) == (1, 2, 1)
    assert report.preference_rows == 2 and report.missing == ["nope"]

    repo, queue = ConversationRepository(db), SQLiteTrainingQueue(db)
    await repo.initialize()
    await queue.initialize()
    assert await repo.get(gone) is None and await repo.get(kept) is not None
    remaining = [ex.conversation_id for ex in await queue.peek(10)]
    assert remaining == [kept]
    await repo.close()
    await queue.close()


def test_cli_delete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    from livemodels.cli.main import cli

    monkeypatch.setenv("LIVEMODELS_STORAGE__DATA_DIR", str(tmp_path))
    db = f"sqlite+aiosqlite:///{tmp_path / 'livemodels.db'}"
    gone, _ = asyncio.run(_seed(db))
    result = CliRunner().invoke(cli, ["-y", "conversations", "delete", gone, "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["conversations"] == 1
