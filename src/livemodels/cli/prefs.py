"""
Preference pair management commands.

Provides CLI tools to sync, review, approve, and reject preference pairs
for DPO training.
"""

import json
from datetime import datetime
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from livemodels.cli.common import run_async
from livemodels.config import Config
from livemodels.storage.conversations import ConversationRepository
from livemodels.storage.training_data import (
    PreferencePairBundle,
    StoredPreferencePair,
    TrainingDataRepository,
)
from livemodels.training.formatter import ChatFormat, TrainingFormatter
from livemodels.training.preference import PreferencePairGenerator

console = Console()


@click.group()
def prefs() -> None:
    """Manage preference pairs for DPO training."""
    pass


@prefs.command("sync")
@click.option(
    "--since",
    type=click.DateTime(formats=["%Y-%m-%d"]),
    help="Only use conversations since this date",
)
@click.option(
    "--auto-approve",
    is_flag=True,
    help="Mark synced pairs as approved",
)
@click.pass_context
def prefs_sync(
    ctx: click.Context,
    since: datetime | None,
    auto_approve: bool,
) -> None:
    """Generate preference pairs from conversations and store them."""
    config: Config = ctx.obj["config"]

    async def run_sync() -> None:
        storage = ConversationRepository(config.storage.db_url)
        repo = TrainingDataRepository(config.storage.db_url)
        await storage.initialize()
        await repo.initialize()

        try:
            conversations = await storage.list_for_training(since=since)
            formatter = TrainingFormatter(format=ChatFormat(config.training.chat_format))
            from livemodels.training.embedding import SimilarityConfig, create_similarity_scorer

            similarity_config = SimilarityConfig(
                backend=config.training.preference_similarity_backend,
                model_path=config.training.preference_embedding_model,
                embedding_dim=config.training.preference_embedding_dim,
                device=config.training.preference_embedding_device,
            )
            similarity_scorer = create_similarity_scorer(similarity_config)
            generator = PreferencePairGenerator(
                formatter,
                min_similarity=config.training.preference_min_similarity,
                max_pairs_per_context=config.training.preference_max_pairs_per_context,
                similarity_scorer=similarity_scorer,
            )

            pairs = generator.generate_all(conversations)
            if not pairs:
                console.print("[yellow]No preference pairs found.[/yellow]")
                return

            from livemodels.training.safety import SafetyAction, build_safety_processor

            safety_processor = build_safety_processor(config)
            if safety_processor:
                safe_pairs = []
                blocked = 0
                redacted = 0
                for pair in pairs:
                    action, prompt, chosen, rejected, meta, _ = (
                        safety_processor.process_preference_pair(
                            pair.prompt, pair.chosen, pair.rejected, pair.metadata
                        )
                    )
                    if action == SafetyAction.BLOCK:
                        blocked += 1
                        continue
                    if action == SafetyAction.REDACT:
                        redacted += 1
                        pair.prompt = prompt
                        pair.chosen = chosen
                        pair.rejected = rejected
                    pair.metadata = meta
                    safe_pairs.append(pair)

                pairs = safe_pairs
                if blocked:
                    console.print(
                        f"[yellow]Blocked {blocked} preference pairs by safety policy.[/yellow]"
                    )
                if redacted:
                    console.print(f"[yellow]Redacted {redacted} preference pairs for PII.[/yellow]")

                if not pairs:
                    console.print("[yellow]All preference pairs blocked by safety.[/yellow]")
                    return

            status = "approved" if auto_approve else "pending"
            pair_ids = await repo.save_preference_pairs(pairs, status=status)

            console.print(
                f"[green]Synced {len(pair_ids)} preference pairs[/green] (status: {status})"
            )
        finally:
            await storage.close()
            await repo.close()

    console.print(Panel.fit("[bold blue]Sync Preference Pairs[/bold blue]"))
    run_async(run_sync())


@prefs.command("list")
@click.option(
    "--status",
    type=click.Choice(["pending", "approved", "rejected", "mixed", "all"]),
    default="pending",
    help="Filter by approval status",
)
@click.option(
    "--tag",
    "include_tags",
    multiple=True,
    help="Filter by tag (repeatable)",
)
@click.option(
    "--exclude-tag",
    "exclude_tags",
    multiple=True,
    help="Exclude tag (repeatable)",
)
@click.option(
    "--match-all-tags",
    is_flag=True,
    help="Require all tags to match",
)
@click.option(
    "--limit",
    "-n",
    type=int,
    default=10,
    help="Number of pairs to show",
)
@click.pass_context
def prefs_list(
    ctx: click.Context,
    status: str,
    include_tags: tuple[str, ...],
    exclude_tags: tuple[str, ...],
    match_all_tags: bool,
    limit: int,
) -> None:
    """List stored preference pairs."""
    config: Config = ctx.obj["config"]

    async def run_list() -> None:
        repo = TrainingDataRepository(config.storage.db_url)
        await repo.initialize()
        try:
            status_filter = None if status == "all" else status
            pairs = await repo.list_preference_pairs(status=status_filter, limit=limit)
        finally:
            await repo.close()

        if include_tags or exclude_tags:
            pairs = _filter_pairs(
                pairs,
                status,
                None,
                (),
                include_tags,
                exclude_tags,
                match_all_tags,
                limit,
            )

        if not pairs:
            console.print("[yellow]No preference pairs found.[/yellow]")
            return

        table = Table(title=f"Preference Pairs ({status})")
        table.add_column("Pair ID", style="cyan")
        table.add_column("Type", style="green")
        table.add_column("Confidence", style="yellow")
        table.add_column("Similarity", style="blue")
        table.add_column("Tags", style="white")
        table.add_column("Status", style="magenta")
        table.add_column("Prompt", style="white")

        for pair in pairs:
            similarity = "-"
            if pair.metadata and "similarity_score" in pair.metadata:
                try:
                    similarity = f"{float(pair.metadata['similarity_score']):.2f}"
                except (TypeError, ValueError):
                    similarity = str(pair.metadata["similarity_score"])
            tags = ""
            if pair.metadata and pair.metadata.get("tags"):
                tags = ",".join(pair.metadata.get("tags", []))
            table.add_row(
                pair.pair_id,
                pair.pair_type,
                f"{pair.confidence:.2f}",
                similarity,
                tags,
                pair.status,
                (pair.prompt[:60] + "...") if len(pair.prompt) > 60 else pair.prompt,
            )

        console.print(table)

    console.print(Panel.fit("[bold blue]Preference Pairs[/bold blue]"))
    run_async(run_list())


@prefs.command("approve")
@click.argument("pair_ids", nargs=-1)
@click.pass_context
def prefs_approve(ctx: click.Context, pair_ids: tuple[str, ...]) -> None:
    """Approve one or more preference pairs by ID."""
    config: Config = ctx.obj["config"]

    if not pair_ids:
        console.print("[yellow]Provide at least one pair ID[/yellow]")
        return

    async def run_update() -> None:
        repo = TrainingDataRepository(config.storage.db_url)
        await repo.initialize()
        try:
            updated = await repo.update_pair_status(list(pair_ids), "approved")
            console.print(f"[green]Approved {updated} records[/green]")
        finally:
            await repo.close()

    run_async(run_update())


@prefs.command("reject")
@click.argument("pair_ids", nargs=-1)
@click.pass_context
def prefs_reject(ctx: click.Context, pair_ids: tuple[str, ...]) -> None:
    """Reject one or more preference pairs by ID."""
    config: Config = ctx.obj["config"]

    if not pair_ids:
        console.print("[yellow]Provide at least one pair ID[/yellow]")
        return

    async def run_update() -> None:
        repo = TrainingDataRepository(config.storage.db_url)
        await repo.initialize()
        try:
            updated = await repo.update_pair_status(list(pair_ids), "rejected")
            console.print(f"[green]Rejected {updated} records[/green]")
        finally:
            await repo.close()

    run_async(run_update())


@prefs.command("show")
@click.argument("pair_id")
@click.pass_context
def prefs_show(ctx: click.Context, pair_id: str) -> None:
    """Show full details for a preference pair."""
    config: Config = ctx.obj["config"]

    async def run_show() -> None:
        repo = TrainingDataRepository(config.storage.db_url)
        await repo.initialize()
        try:
            pair = await repo.get_preference_pair(pair_id)
        finally:
            await repo.close()

        if not pair:
            console.print("[yellow]Preference pair not found.[/yellow]")
            return

        panel = Panel.fit(
            f"[bold]Pair ID:[/bold] {pair.pair_id}\n"
            f"[bold]Type:[/bold] {pair.pair_type}\n"
            f"[bold]Confidence:[/bold] {pair.confidence:.2f}\n"
            f"[bold]Status:[/bold] {pair.status}\n"
            f"[bold]Created:[/bold] {pair.created_at.strftime('%Y-%m-%d %H:%M:%S')}"
        )
        console.print(panel)
        console.print("[bold]Prompt:[/bold]")
        console.print(pair.prompt)
        console.print()
        console.print("[bold]Chosen:[/bold]")
        console.print(pair.chosen)
        console.print()
        console.print("[bold]Rejected:[/bold]")
        console.print(pair.rejected)
        if pair.metadata:
            table = Table(title="Metadata")
            table.add_column("Key", style="cyan")
            table.add_column("Value", style="white")
            for key, value in sorted(pair.metadata.items()):
                table.add_row(str(key), str(value))
            console.print()
            console.print(table)

    run_async(run_show())


@prefs.command("diff")
@click.argument("pair_id")
@click.option(
    "--context",
    type=int,
    default=3,
    help="Number of context lines in diff",
)
@click.pass_context
def prefs_diff(ctx: click.Context, pair_id: str, context: int) -> None:
    """Show a unified diff between rejected and chosen responses."""
    config: Config = ctx.obj["config"]

    async def run_diff() -> None:
        repo = TrainingDataRepository(config.storage.db_url)
        await repo.initialize()
        try:
            pair = await repo.get_preference_pair(pair_id)
        finally:
            await repo.close()

        if not pair:
            console.print("[yellow]Preference pair not found.[/yellow]")
            return

        from difflib import unified_diff

        diff = unified_diff(
            pair.rejected.splitlines(),
            pair.chosen.splitlines(),
            fromfile="rejected",
            tofile="chosen",
            lineterm="",
            n=context,
        )

        output = list(diff)
        if not output:
            console.print("[green]No differences.[/green]")
            return

        console.print("\n".join(output))

    run_async(run_diff())


@prefs.command("review")
@click.option(
    "--status",
    type=click.Choice(["pending", "mixed", "all"]),
    default="pending",
    help="Which status to review",
)
@click.option(
    "--min-confidence",
    type=float,
    default=None,
    help="Only review pairs above this confidence",
)
@click.option(
    "--pair-type",
    "pair_types",
    multiple=True,
    help="Filter by pair type (repeatable)",
)
@click.option(
    "--tag",
    "include_tags",
    multiple=True,
    help="Filter by tag (repeatable)",
)
@click.option(
    "--exclude-tag",
    "exclude_tags",
    multiple=True,
    help="Exclude tag (repeatable)",
)
@click.option(
    "--match-all-tags",
    is_flag=True,
    help="Require all tags to match",
)
@click.option(
    "--limit",
    type=int,
    default=10,
    help="Limit number of pairs to review",
)
@click.option(
    "--cluster/--no-cluster",
    "cluster",
    default=False,
    help="Group similar prompts into clusters for faster bulk review",
)
@click.option(
    "--cluster-threshold",
    type=float,
    default=0.92,
    help="Similarity threshold for clustering (0-1)",
)
@click.option(
    "--diff/--no-diff",
    "show_diff",
    default=True,
    help="Show a diff between rejected and chosen responses",
)
@click.option(
    "--context",
    type=int,
    default=3,
    help="Number of context lines in diff",
)
@click.pass_context
def prefs_review(
    ctx: click.Context,
    status: str,
    min_confidence: float | None,
    pair_types: tuple[str, ...],
    include_tags: tuple[str, ...],
    exclude_tags: tuple[str, ...],
    match_all_tags: bool,
    limit: int,
    cluster: bool,
    cluster_threshold: float,
    show_diff: bool,
    context: int,
) -> None:
    """Interactively review preference pairs and resolve conflicts."""
    config: Config = ctx.obj["config"]

    def preview(text: str, max_chars: int = 400) -> str:
        cleaned = " ".join((text or "").split())
        if len(cleaned) <= max_chars:
            return cleaned
        return cleaned[: max_chars - 1] + "…"

    def format_counts(counts: dict[str, int]) -> str:
        if not counts:
            return "-"
        parts = [f"{key}:{value}" for key, value in sorted(counts.items())]
        return ", ".join(parts)

    async def run_review() -> None:
        repo = TrainingDataRepository(config.storage.db_url)
        await repo.initialize()
        try:
            pairs = await repo.list_preference_pairs(status=None, limit=limit or 1000)
            filtered = _filter_pairs(
                pairs,
                status,
                min_confidence,
                pair_types,
                include_tags,
                exclude_tags,
                match_all_tags,
                limit,
            )
            if not filtered:
                console.print("[yellow]No preference pairs to review.[/yellow]")
                return

            approved = 0
            rejected = 0
            skipped = 0

            pair_by_id = {pair.pair_id: pair for pair in filtered}

            async def review_one(pair: StoredPreferencePair) -> str:
                while True:
                    similarity_line = ""
                    if pair.metadata and "similarity_score" in pair.metadata:
                        try:
                            similarity = float(pair.metadata["similarity_score"])
                            similarity_line = f"\n[bold]Similarity:[/bold] {similarity:.2f}"
                        except (TypeError, ValueError):
                            similarity_line = (
                                f"\n[bold]Similarity:[/bold] {pair.metadata['similarity_score']}"
                            )
                    tags_line = ""
                    if pair.metadata and pair.metadata.get("tags"):
                        tags_line = f"\n[bold]Tags:[/bold] {', '.join(pair.metadata['tags'])}"
                    header = (
                        f"[bold]Pair ID:[/bold] {pair.pair_id}\n"
                        f"[bold]Type:[/bold] {pair.pair_type}\n"
                        f"[bold]Confidence:[/bold] {pair.confidence:.2f}\n"
                        f"[bold]Status:[/bold] {pair.status}"
                        f"{similarity_line}"
                        f"{tags_line}"
                    )
                    console.print(Panel.fit(header))
                    console.print("[bold]Prompt:[/bold]")
                    console.print(pair.prompt)
                    console.print()
                    console.print("[bold]Chosen:[/bold]")
                    console.print(pair.chosen)
                    console.print()
                    console.print("[bold]Rejected:[/bold]")
                    console.print(pair.rejected)
                    console.print()

                    if show_diff:
                        from difflib import unified_diff

                        diff = unified_diff(
                            pair.rejected.splitlines(),
                            pair.chosen.splitlines(),
                            fromfile="rejected",
                            tofile="chosen",
                            lineterm="",
                            n=context,
                        )
                        diff_output = list(diff)
                        if diff_output:
                            console.print("[bold]Diff:[/bold]")
                            console.print("\n".join(diff_output))
                            console.print()

                    action = Prompt.ask(
                        "Action [a]pprove/[r]eject/[s]kip/[t]ag/[q]uit",
                        choices=["a", "r", "s", "t", "q"],
                        default="s",
                    )

                    if action == "t":
                        raw = Prompt.ask("Tags to add (comma-separated)", default="")
                        tags = [tag.strip() for tag in raw.split(",") if tag.strip()]
                        if not tags:
                            console.print("[yellow]No tags provided.[/yellow]")
                            continue
                        await repo.update_pair_tags([pair.pair_id], tags, mode="add")
                        existing = set((pair.metadata or {}).get("tags", []))
                        existing.update(tags)
                        pair.metadata["tags"] = sorted(existing)
                        continue

                    return action

            async def review_one_in_cluster(pair: StoredPreferencePair) -> str:
                while True:
                    similarity_line = ""
                    if pair.metadata and "similarity_score" in pair.metadata:
                        try:
                            similarity = float(pair.metadata["similarity_score"])
                            similarity_line = f"\n[bold]Similarity:[/bold] {similarity:.2f}"
                        except (TypeError, ValueError):
                            similarity_line = (
                                f"\n[bold]Similarity:[/bold] {pair.metadata['similarity_score']}"
                            )
                    tags_line = ""
                    if pair.metadata and pair.metadata.get("tags"):
                        tags_line = f"\n[bold]Tags:[/bold] {', '.join(pair.metadata['tags'])}"
                    header = (
                        f"[bold]Pair ID:[/bold] {pair.pair_id}\n"
                        f"[bold]Type:[/bold] {pair.pair_type}\n"
                        f"[bold]Confidence:[/bold] {pair.confidence:.2f}\n"
                        f"[bold]Status:[/bold] {pair.status}"
                        f"{similarity_line}"
                        f"{tags_line}"
                    )
                    console.print(Panel.fit(header))
                    console.print("[bold]Prompt:[/bold]")
                    console.print(pair.prompt)
                    console.print()
                    console.print("[bold]Chosen:[/bold]")
                    console.print(pair.chosen)
                    console.print()
                    console.print("[bold]Rejected:[/bold]")
                    console.print(pair.rejected)
                    console.print()

                    if show_diff:
                        from difflib import unified_diff

                        diff = unified_diff(
                            pair.rejected.splitlines(),
                            pair.chosen.splitlines(),
                            fromfile="rejected",
                            tofile="chosen",
                            lineterm="",
                            n=context,
                        )
                        diff_output = list(diff)
                        if diff_output:
                            console.print("[bold]Diff:[/bold]")
                            console.print("\n".join(diff_output))
                            console.print()

                    action = Prompt.ask(
                        "Action [a]pprove/[r]eject/[s]kip/[t]ag/[aa]pprove-rest/[rr]eject-rest/[b]ack/[q]uit",
                        choices=["a", "r", "s", "t", "aa", "rr", "b", "q"],
                        default="s",
                    )

                    if action == "t":
                        raw = Prompt.ask("Tags to add (comma-separated)", default="")
                        tags = [tag.strip() for tag in raw.split(",") if tag.strip()]
                        if not tags:
                            console.print("[yellow]No tags provided.[/yellow]")
                            continue
                        await repo.update_pair_tags([pair.pair_id], tags, mode="add")
                        existing = set((pair.metadata or {}).get("tags", []))
                        existing.update(tags)
                        pair.metadata["tags"] = sorted(existing)
                        continue

                    return action

            quit_all = False

            if not cluster:
                for pair in filtered:
                    action = await review_one(pair)
                    if action == "q":
                        break
                    if action == "s":
                        skipped += 1
                        continue
                    if action == "a":
                        await repo.update_pair_status([pair.pair_id], "approved")
                        pair.status = "approved"
                        approved += 1
                    elif action == "r":
                        await repo.update_pair_status([pair.pair_id], "rejected")
                        pair.status = "rejected"
                        rejected += 1
            else:
                from livemodels.training.embedding import SimilarityConfig, create_similarity_scorer
                from livemodels.training.review import cluster_preference_pairs

                similarity_config = SimilarityConfig(
                    backend=config.training.preference_similarity_backend,
                    model_path=config.training.preference_embedding_model,
                    embedding_dim=config.training.preference_embedding_dim,
                    device=config.training.preference_embedding_device,
                )
                similarity_scorer = create_similarity_scorer(similarity_config)
                clusters = cluster_preference_pairs(
                    filtered,
                    similarity_scorer,
                    threshold=cluster_threshold,
                )

                for cluster_item in clusters:
                    if quit_all:
                        break

                    items = [pair_by_id[pair_id] for pair_id in cluster_item.pair_ids]
                    cluster_header = (
                        f"[bold]Cluster:[/bold] {cluster_item.cluster_id}/{len(clusters)}\n"
                        f"[bold]Pairs:[/bold] {cluster_item.size}\n"
                        f"[bold]Avg confidence:[/bold] {cluster_item.avg_confidence:.2f}\n"
                        f"[bold]Statuses:[/bold] {format_counts(cluster_item.status_counts)}\n"
                        f"[bold]Types:[/bold] {format_counts(cluster_item.type_counts)}"
                    )
                    if cluster_item.tag_counts:
                        cluster_header += (
                            f"\n[bold]Tags:[/bold] {format_counts(cluster_item.tag_counts)}"
                        )

                    console.print(Panel.fit(cluster_header))
                    console.print("[bold]Representative prompt:[/bold]")
                    console.print(preview(cluster_item.representative_prompt))
                    console.print()

                    table = Table(title="Cluster Items")
                    table.add_column("#", justify="right")
                    table.add_column("Pair", style="cyan")
                    table.add_column("Type", style="magenta")
                    table.add_column("Conf", justify="right")
                    table.add_column("Status", style="green")
                    table.add_column("Tags", style="white")
                    for idx, pair in enumerate(items, start=1):
                        tags = ", ".join((pair.metadata or {}).get("tags", []))
                        table.add_row(
                            str(idx),
                            pair.pair_id,
                            pair.pair_type,
                            f"{pair.confidence:.2f}",
                            pair.status,
                            tags,
                        )
                    console.print(table)
                    console.print()

                    cluster_action = Prompt.ask(
                        "Cluster action [o]pen/[a]pprove-all/[r]eject-all/[s]kip/[q]uit",
                        choices=["o", "a", "r", "s", "q"],
                        default="o",
                    )

                    if cluster_action == "q":
                        break
                    if cluster_action == "s":
                        skipped += len(items)
                        continue
                    if cluster_action == "a":
                        await repo.update_pair_status(cluster_item.pair_ids, "approved")
                        for pair in items:
                            pair.status = "approved"
                        approved += len(items)
                        continue
                    if cluster_action == "r":
                        await repo.update_pair_status(cluster_item.pair_ids, "rejected")
                        for pair in items:
                            pair.status = "rejected"
                        rejected += len(items)
                        continue

                    # Open cluster: review pairs one-by-one with cluster-local bulk options.
                    cluster_idx = 0
                    while cluster_idx < len(items):
                        pair = items[cluster_idx]
                        action = await review_one_in_cluster(pair)

                        if action == "q":
                            quit_all = True
                            break
                        if action == "b":
                            break
                        if action == "aa":
                            remaining_ids = [p.pair_id for p in items[cluster_idx:]]
                            await repo.update_pair_status(remaining_ids, "approved")
                            for remaining_pair in items[cluster_idx:]:
                                remaining_pair.status = "approved"
                            approved += len(remaining_ids)
                            break
                        if action == "rr":
                            remaining_ids = [p.pair_id for p in items[cluster_idx:]]
                            await repo.update_pair_status(remaining_ids, "rejected")
                            for remaining_pair in items[cluster_idx:]:
                                remaining_pair.status = "rejected"
                            rejected += len(remaining_ids)
                            break
                        if action == "s":
                            skipped += 1
                            cluster_idx += 1
                            continue
                        if action == "a":
                            await repo.update_pair_status([pair.pair_id], "approved")
                            pair.status = "approved"
                            approved += 1
                            cluster_idx += 1
                            continue
                        if action == "r":
                            await repo.update_pair_status([pair.pair_id], "rejected")
                            pair.status = "rejected"
                            rejected += 1
                            cluster_idx += 1
                            continue

                        cluster_idx += 1

            console.print(
                f"[green]Review complete.[/green] Approved: {approved}, "
                f"Rejected: {rejected}, Skipped: {skipped}"
            )
        finally:
            await repo.close()

    console.print(Panel.fit("[bold blue]Review Preference Pairs[/bold blue]"))
    run_async(run_review())


def _filter_pairs(
    pairs: list[StoredPreferencePair],
    status: str,
    min_confidence: float | None,
    pair_types: tuple[str, ...],
    include_tags: tuple[str, ...],
    exclude_tags: tuple[str, ...],
    match_all_tags: bool,
    limit: int | None,
) -> list[StoredPreferencePair]:
    filtered = pairs
    if status != "all":
        filtered = [pair for pair in filtered if pair.status == status]
    if min_confidence is not None:
        filtered = [pair for pair in filtered if pair.confidence >= min_confidence]
    if pair_types:
        filtered = [pair for pair in filtered if pair.pair_type in pair_types]
    if include_tags:
        include_set = set(include_tags)
        if match_all_tags:
            filtered = [
                pair
                for pair in filtered
                if include_set.issubset(set(pair.metadata.get("tags", [])))
            ]
        else:
            filtered = [
                pair
                for pair in filtered
                if not set(pair.metadata.get("tags", [])).isdisjoint(include_set)
            ]
    if exclude_tags:
        exclude_set = set(exclude_tags)
        filtered = [
            pair for pair in filtered if set(pair.metadata.get("tags", [])).isdisjoint(exclude_set)
        ]
    if limit:
        filtered = filtered[:limit]
    return filtered


@prefs.command("bulk-approve")
@click.option(
    "--status",
    type=click.Choice(["pending", "mixed", "all"]),
    default="pending",
    help="Which status to approve",
)
@click.option(
    "--min-confidence",
    type=float,
    default=None,
    help="Only approve pairs above this confidence",
)
@click.option(
    "--pair-type",
    "pair_types",
    multiple=True,
    help="Filter by pair type (repeatable)",
)
@click.option(
    "--tag",
    "include_tags",
    multiple=True,
    help="Filter by tag (repeatable)",
)
@click.option(
    "--exclude-tag",
    "exclude_tags",
    multiple=True,
    help="Exclude tag (repeatable)",
)
@click.option(
    "--match-all-tags",
    is_flag=True,
    help="Require all tags to match",
)
@click.option(
    "--limit",
    type=int,
    default=None,
    help="Limit number of pairs",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Preview how many pairs would be approved",
)
@click.pass_context
def prefs_bulk_approve(
    ctx: click.Context,
    status: str,
    min_confidence: float | None,
    pair_types: tuple[str, ...],
    include_tags: tuple[str, ...],
    exclude_tags: tuple[str, ...],
    match_all_tags: bool,
    limit: int | None,
    dry_run: bool,
) -> None:
    """Approve many preference pairs at once."""
    config: Config = ctx.obj["config"]

    async def run_bulk() -> None:
        repo = TrainingDataRepository(config.storage.db_url)
        await repo.initialize()
        try:
            pairs = await repo.list_preference_pairs(status=None, limit=limit or 1000)
            filtered = _filter_pairs(
                pairs,
                status,
                min_confidence,
                pair_types,
                include_tags,
                exclude_tags,
                match_all_tags,
                limit,
            )
            if dry_run:
                console.print(f"[yellow]Would approve {len(filtered)} pairs[/yellow]")
                return
            updated = await repo.update_pair_status([pair.pair_id for pair in filtered], "approved")
            console.print(f"[green]Approved {updated} records[/green]")
        finally:
            await repo.close()

    run_async(run_bulk())


@prefs.command("bulk-reject")
@click.option(
    "--status",
    type=click.Choice(["pending", "mixed", "all"]),
    default="pending",
    help="Which status to reject",
)
@click.option(
    "--min-confidence",
    type=float,
    default=None,
    help="Only reject pairs above this confidence",
)
@click.option(
    "--pair-type",
    "pair_types",
    multiple=True,
    help="Filter by pair type (repeatable)",
)
@click.option(
    "--tag",
    "include_tags",
    multiple=True,
    help="Filter by tag (repeatable)",
)
@click.option(
    "--exclude-tag",
    "exclude_tags",
    multiple=True,
    help="Exclude tag (repeatable)",
)
@click.option(
    "--match-all-tags",
    is_flag=True,
    help="Require all tags to match",
)
@click.option(
    "--limit",
    type=int,
    default=None,
    help="Limit number of pairs",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Preview how many pairs would be rejected",
)
@click.pass_context
def prefs_bulk_reject(
    ctx: click.Context,
    status: str,
    min_confidence: float | None,
    pair_types: tuple[str, ...],
    include_tags: tuple[str, ...],
    exclude_tags: tuple[str, ...],
    match_all_tags: bool,
    limit: int | None,
    dry_run: bool,
) -> None:
    """Reject many preference pairs at once."""
    config: Config = ctx.obj["config"]

    async def run_bulk() -> None:
        repo = TrainingDataRepository(config.storage.db_url)
        await repo.initialize()
        try:
            pairs = await repo.list_preference_pairs(status=None, limit=limit or 1000)
            filtered = _filter_pairs(
                pairs,
                status,
                min_confidence,
                pair_types,
                include_tags,
                exclude_tags,
                match_all_tags,
                limit,
            )
            if dry_run:
                console.print(f"[yellow]Would reject {len(filtered)} pairs[/yellow]")
                return
            updated = await repo.update_pair_status([pair.pair_id for pair in filtered], "rejected")
            console.print(f"[green]Rejected {updated} records[/green]")
        finally:
            await repo.close()

    run_async(run_bulk())


@prefs.command("tag")
@click.option(
    "--mode",
    type=click.Choice(["add", "remove", "set"]),
    default="add",
    help="Tag update mode",
)
@click.option(
    "--tag",
    "tags",
    multiple=True,
    required=True,
    help="Tag value (repeatable)",
)
@click.argument("pair_ids", nargs=-1)
@click.pass_context
def prefs_tag(
    ctx: click.Context,
    mode: str,
    tags: tuple[str, ...],
    pair_ids: tuple[str, ...],
) -> None:
    """Add, remove, or set tags on preference pairs."""
    config: Config = ctx.obj["config"]

    if not pair_ids:
        console.print("[yellow]Provide at least one pair ID[/yellow]")
        return

    async def run_tag() -> None:
        repo = TrainingDataRepository(config.storage.db_url)
        await repo.initialize()
        try:
            updated = await repo.update_pair_tags(list(pair_ids), list(tags), mode=mode)
            console.print(f"[green]Updated {updated} records[/green]")
        finally:
            await repo.close()

    run_async(run_tag())


@prefs.command("export")
@click.option(
    "--output",
    "-o",
    type=click.Path(path_type=Path),
    required=True,
    help="Output JSONL file",
)
@click.option(
    "--status",
    type=click.Choice(["pending", "approved", "rejected", "mixed", "all"]),
    default="pending",
    help="Filter by status",
)
@click.option(
    "--tag",
    "include_tags",
    multiple=True,
    help="Filter by tag (repeatable)",
)
@click.option(
    "--exclude-tag",
    "exclude_tags",
    multiple=True,
    help="Exclude tag (repeatable)",
)
@click.option(
    "--match-all-tags",
    is_flag=True,
    help="Require all tags to match",
)
@click.option(
    "--limit",
    type=int,
    default=None,
    help="Limit number of pairs",
)
@click.pass_context
def prefs_export(
    ctx: click.Context,
    output: Path,
    status: str,
    include_tags: tuple[str, ...],
    exclude_tags: tuple[str, ...],
    match_all_tags: bool,
    limit: int | None,
) -> None:
    """Export preference pairs to a JSONL file."""
    config: Config = ctx.obj["config"]

    async def run_export() -> None:
        repo = TrainingDataRepository(config.storage.db_url)
        await repo.initialize()
        try:
            status_filter = None if status == "all" else status
            collected: list[StoredPreferencePair] = []
            batch_size = min(limit or 1000, 1000)
            offset = 0
            while True:
                batch = await repo.list_preference_pairs(
                    status=status_filter,
                    limit=batch_size,
                    offset=offset,
                )
                if not batch:
                    break
                collected.extend(batch)
                offset += batch_size
                if limit and len(collected) >= limit:
                    collected = collected[:limit]
                    break

            filtered = _filter_pairs(
                collected,
                status,
                None,
                (),
                include_tags,
                exclude_tags,
                match_all_tags,
                limit,
            )
        finally:
            await repo.close()

        if not filtered:
            console.print("[yellow]No preference pairs to export.[/yellow]")
            return

        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as handle:
            for pair in filtered:
                payload = {
                    "pair_id": pair.pair_id,
                    "prompt": pair.prompt,
                    "chosen": pair.chosen,
                    "rejected": pair.rejected,
                    "pair_type": pair.pair_type,
                    "confidence": pair.confidence,
                    "status": pair.status,
                    "created_at": pair.created_at.isoformat(),
                    "metadata": pair.metadata,
                }
                handle.write(json.dumps(payload) + "\n")

        console.print(f"[green]Exported {len(filtered)} pairs to {output}[/green]")

    run_async(run_export())


@prefs.command("import")
@click.option(
    "--input",
    "-i",
    "input_path",
    type=click.Path(path_type=Path),
    required=True,
    help="Input JSONL file",
)
@click.option(
    "--default-status",
    type=click.Choice(["pending", "approved", "rejected"]),
    default=None,
    help="Fallback status when missing",
)
@click.pass_context
def prefs_import(ctx: click.Context, input_path: Path, default_status: str | None) -> None:
    """Import preference pairs from a JSONL file."""
    config: Config = ctx.obj["config"]

    if not input_path.exists():
        console.print("[red]Input file not found.[/red]")
        return

    async def run_import() -> None:
        repo = TrainingDataRepository(config.storage.db_url)
        await repo.initialize()
        try:
            bundles = []
            skipped = 0
            with input_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        skipped += 1
                        continue

                    status = payload.get("status") or default_status or "pending"
                    pair_id = payload.get("pair_id")
                    prompt = payload.get("prompt")
                    chosen = payload.get("chosen")
                    rejected = payload.get("rejected")
                    pair_type = payload.get("pair_type", "unknown")
                    confidence = float(payload.get("confidence", 0.0))
                    metadata = payload.get("metadata") or {}

                    if not pair_id or not prompt or chosen is None or rejected is None:
                        skipped += 1
                        continue

                    bundles.append(
                        PreferencePairBundle(
                            pair_id=pair_id,
                            prompt=prompt,
                            chosen=chosen,
                            rejected=rejected,
                            pair_type=pair_type,
                            confidence=confidence,
                            status=status,
                            metadata=metadata,
                        )
                    )

            if not bundles:
                console.print("[yellow]No valid preference pairs found in file.[/yellow]")
                return

            result = await repo.upsert_preference_pairs(bundles)
            console.print(
                "[green]Import complete.[/green] "
                f"Created: {result['created']}, Updated: {result['updated']}, "
                f"Skipped: {result['skipped'] + skipped}"
            )
        finally:
            await repo.close()

    run_async(run_import())
