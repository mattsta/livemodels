"""``livemodels chat``: interactive chat with inline feedback."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import click
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt

from livemodels.cli.common import console, friendly_errors, get_config, run_async
from livemodels.config import Config
from livemodels.core.conversation import Conversation, Message
from livemodels.inference.engine import GenerationConfig

HELP = """
**Commands**

* `!good` / `!bad`: rate the last reply
* `!correct <text>`: replace the last reply with what it *should* have said (used for training)
* `!id`: show the conversation id (resume later with `--resume <id>`)
* `!new`: save this conversation and start a new one
* `!save`: save now
* `!quit`: save and exit (also Ctrl-D)
* `!help`: this help
"""


@click.command()
@click.option("--model", "-m", help="Model ID or path (overrides model.model_path).")
@click.option(
    "--engine", type=click.Choice(["transformers", "vllm"]), help="Override model.engine."
)
@click.option(
    "--lora",
    "-l",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Adapter to use (default: the promoted adapter).",
)
@click.option(
    "--base",
    "use_base",
    is_flag=True,
    help="Ignore promoted/config adapters; chat with the base model.",
)
@click.option("--resume", "-r", help="Resume a conversation by id.")
@click.option("--no-save", is_flag=True, help="Don't persist this conversation.")
@click.option(
    "--auto-enqueue/--no-auto-enqueue", default=None, help="Queue replies for background training."
)
@click.option(
    "--auto-train/--no-auto-train", default=None, help="Run the training worker in this session."
)
@click.option("--persona", help="Named persona (system prompt + generation settings).")
@click.option(
    "--persona-file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Extra personas (YAML).",
)
@click.option("--persona-experiment", help="Experiment id: route between --persona-variant values.")
@click.option(
    "--persona-experiment-strategy",
    type=click.Choice(["bandit", "split"]),
    default="bandit",
    show_default=True,
)
@click.option(
    "--persona-experiment-key", help="Cohort key for split routing (default: conversation id)."
)
@click.option(
    "--persona-variant",
    "persona_variants",
    multiple=True,
    help="Persona for the experiment (repeatable).",
)
@click.option(
    "--lora-file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Named LoRA variants (YAML).",
)
@click.option("--lora-experiment", help="Experiment id: route between --lora-variant values.")
@click.option(
    "--lora-experiment-strategy",
    type=click.Choice(["bandit", "split"]),
    default="bandit",
    show_default=True,
)
@click.option(
    "--lora-experiment-key", help="Cohort key for split routing (default: conversation id)."
)
@click.option(
    "--lora-variant",
    "lora_variants",
    multiple=True,
    help="LoRA variant name (one to select, 2+ with --lora-experiment).",
)
@click.pass_context
@friendly_errors
def chat(
    ctx: click.Context,
    model: str | None,
    engine: str | None,
    lora: Path | None,
    use_base: bool,
    resume: str | None,
    no_save: bool,
    auto_enqueue: bool | None,
    auto_train: bool | None,
    persona: str | None,
    persona_file: Path | None,
    persona_experiment: str | None,
    persona_experiment_strategy: str,
    persona_experiment_key: str | None,
    persona_variants: tuple[str, ...],
    lora_file: Path | None,
    lora_experiment: str | None,
    lora_experiment_strategy: str,
    lora_experiment_key: str | None,
    lora_variants: tuple[str, ...],
) -> None:
    """
    Chat with the model. Conversations and feedback are saved for training.

    \b
    In-chat commands: !good  !bad  !correct <text>  !id  !new  !save  !quit  !help

    \b
    Examples:
      livemodels chat
      livemodels chat --lora ./my-lora
      livemodels chat --resume 3f2a...
      livemodels chat --persona concise
      livemodels chat --auto-train          # learn in the background as you chat
    """
    config = get_config(ctx)
    if model:
        config.model.model_path = model
    if engine:
        config.model.engine = engine  # type: ignore[assignment]
    if lora and (lora_experiment or lora_variants):
        raise click.UsageError("--lora cannot be combined with --lora-experiment/--lora-variant")
    if (lora_experiment or lora_variants) and not lora_file:
        raise click.UsageError("--lora-experiment/--lora-variant need --lora-file")
    if lora_variants and not lora_experiment and len(lora_variants) != 1:
        raise click.UsageError("use one --lora-variant, or --lora-experiment with two or more")

    train = config.training.auto_train if auto_train is None else auto_train
    enqueue = train or (config.training.auto_enqueue if auto_enqueue is None else auto_enqueue)
    options = {
        "lora": str(lora) if lora else None,
        "use_base": use_base,
        "resume": resume,
        "no_save": no_save,
        "auto_enqueue": enqueue,
        "auto_train": train,
        "persona": persona,
        "persona_file": persona_file,
        "persona_experiment": persona_experiment,
        "persona_experiment_strategy": persona_experiment_strategy,
        "persona_experiment_key": persona_experiment_key,
        "persona_variants": list(persona_variants),
        "lora_file": lora_file,
        "lora_experiment": lora_experiment,
        "lora_experiment_strategy": lora_experiment_strategy,
        "lora_experiment_key": lora_experiment_key,
        "lora_variants": list(lora_variants),
    }
    run_async(ChatSession(config, options).run())


class ChatSession:
    """State and lifecycle of one interactive chat."""

    def __init__(self, config: Config, options: dict[str, Any]) -> None:
        self.config = config
        self.o = options
        self.engine: Any = None
        self.storage: Any = None
        self.state_repo: Any = None
        self.stack: Any = None
        self.worker_task: asyncio.Task[None] | None = None
        self.conversation = Conversation()
        self.generation = GenerationConfig()
        self.label = ""

    async def run(self) -> None:
        from livemodels.inference.factory import create_engine
        from livemodels.storage.conversations import ConversationRepository
        from livemodels.storage.training_state import TrainingStateRepository

        console.print("[dim]Loading model...[/dim]")
        self.engine = create_engine(self.config)
        self.storage = ConversationRepository(self.config.storage.db_url)
        self.state_repo = TrainingStateRepository(self.config.storage.db_url)
        await self.storage.initialize()
        await self.state_repo.initialize()
        try:
            if self.o["resume"]:
                found = await self.storage.get(self.o["resume"])
                if found is None:
                    raise click.ClickException(f"Conversation {self.o['resume']} not found")
                self.conversation = found
            await self._configure_conversation()
            await self.engine.warmup()
            if self.o["auto_enqueue"]:
                await self._start_training_stack()
            self._banner()
            await self._loop()
        finally:
            await self._shutdown()

    # ----------------------------------------------------------------- setup

    async def _configure_conversation(self) -> None:
        from livemodels.server.loras import load_lora_registry, persist_lora_metadata, select_lora
        from livemodels.server.personas import (
            ensure_conversation_system_prompt,
            load_personality_registry,
            persist_persona_metadata,
            select_persona,
        )
        from livemodels.training.adapters import AdapterRegistry, apply_startup_adapter

        o, conv = self.o, self.conversation
        lora_registry = load_lora_registry(o["lora_file"])
        try:
            lora_sel = await select_lora(
                conversation=conv,
                registry=lora_registry,
                lora=o["lora_variants"][0]
                if o["lora_variants"] and not o["lora_experiment"]
                else None,
                lora_experiment=o["lora_experiment"],
                lora_variants=o["lora_variants"] or None,
                lora_experiment_strategy=o["lora_experiment_strategy"],
                lora_experiment_key=o["lora_experiment_key"],
                state_store=self.state_repo,
            )
        except KeyError as exc:
            raise click.ClickException(
                f"Unknown LoRA variant {exc}; available: {', '.join(lora_registry.list_names())}"
            ) from exc
        persist_lora_metadata(conv, selection=lora_sel)

        if lora_sel.variant is not None:
            path = str(lora_sel.variant.path)
            await self.engine.load_lora(path)
            self.label = f"{lora_sel.variant.name} ({path})"
        elif o["lora"] or (conv.metadata or {}).get("lora_path"):
            path = o["lora"] or str(conv.metadata["lora_path"])
            await self.engine.load_lora(path)
            conv.metadata["lora_path"] = path
            self.label = path
        elif not o["use_base"]:
            reason = await apply_startup_adapter(
                self.engine,
                AdapterRegistry(self.state_repo),
                configured=self.config.model.lora_path,
            )
            self.label = (
                f"{self.engine.current_lora} [{reason}]"
                if self.engine.current_lora
                else "none (base model)"
            )
        else:
            self.label = "none (base model)"

        personas = load_personality_registry(o["persona_file"])
        try:
            persona_sel = await select_persona(
                conversation=conv,
                registry=personas,
                persona=o["persona"],
                persona_experiment=o["persona_experiment"],
                persona_variants=o["persona_variants"] or None,
                persona_experiment_strategy=o["persona_experiment_strategy"],
                persona_experiment_key=o["persona_experiment_key"],
                state_store=self.state_repo,
            )
        except KeyError as exc:
            raise click.ClickException(
                f"Unknown persona {exc}; available: {', '.join(personas.list_names())}"
            ) from exc
        persist_persona_metadata(conv, selection=persona_sel)
        ensure_conversation_system_prompt(conv, personality=persona_sel.personality)

        gen = persona_sel.personality.generation
        m = self.config.model
        self.persona_name = persona_sel.personality.name
        self.generation = GenerationConfig(
            max_tokens=gen.max_tokens or m.max_tokens,
            temperature=gen.temperature if gen.temperature is not None else m.temperature,
            top_p=gen.top_p if gen.top_p is not None else m.top_p,
            top_k=gen.top_k,
            stop_sequences=list(gen.stop_sequences or []),
        )

    async def _start_training_stack(self) -> None:
        from livemodels.training.runtime import build_training_stack

        self.stack = await build_training_stack(
            config=self.config,
            engine=self.engine,
            storage=self.storage,
            save_conversation=not self.o["no_save"],
            auto_enqueue=True,
        )
        if self.o["auto_train"]:
            self.worker_task = asyncio.create_task(self.stack.worker.start())
            console.print("[dim]training worker started (trains when the scheduler triggers)[/dim]")

    def _banner(self) -> None:
        console.print(
            Panel.fit(
                f"[bold]LiveModels chat[/bold]\n"
                f"model:   {self.config.model.model_path}\n"
                f"adapter: {self.label}\n"
                f"persona: {self.persona_name}\n"
                f"id:      {self.conversation.id}",
                border_style="blue",
            )
        )
        console.print("[dim]!good  !bad  !correct <text>  !help  !quit[/dim]\n")

    # ------------------------------------------------------------------ loop

    async def _save(self) -> None:
        if not self.o["no_save"] and self.stack is None:
            await self.storage.save(self.conversation)

    async def _on_message(self, message: Message) -> None:
        if self.stack is not None:
            await self.stack.handler.on_message_added(self.conversation, message)
        else:
            await self._save()

    async def _on_feedback(self, message: Message) -> None:
        from livemodels.experiments.feedback import record_experiment_feedback

        if self.stack is not None:
            await self.stack.handler.on_message_updated(self.conversation, message)
        else:
            await self._save()
        await record_experiment_feedback(self.conversation, message, self.state_repo)

    async def _loop(self) -> None:
        while True:
            try:
                text = await asyncio.to_thread(Prompt.ask, "[bold blue]You[/bold blue]")
            except (KeyboardInterrupt, EOFError):
                console.print()
                return
            if not text.strip():
                continue
            if text.startswith("!"):
                action = await handle_command(
                    text, self.conversation, on_feedback=self._on_feedback, save=self._save
                )
                if action == "quit":
                    return
                if action == "new":
                    await self._save()
                    console.print(
                        f"[dim]saved {self.conversation.id}; starting a new conversation[/dim]"
                    )
                    self.conversation = Conversation()
                    await self._configure_conversation()
                continue

            user = self.conversation.add_message("user", text)
            await self._on_message(user)
            console.print("[bold green]Assistant[/bold green]: ", end="")
            sink: dict[str, Any] = {}
            config = GenerationConfig(**{**self.generation.__dict__, "metadata_sink": sink})
            reply = ""
            try:
                async for chunk in self.engine.generate_stream(
                    self.conversation.to_messages_list(), config
                ):
                    console.print(chunk, end="", markup=False, highlight=False)
                    reply += chunk
            except Exception as exc:
                console.print(f"\n[red]generation failed:[/red] {exc}")
                continue
            console.print("\n")
            assistant = self.conversation.add_message("assistant", reply)
            for key in ("policy", "multistream"):
                if sink.get(key):
                    assistant.metadata[key] = sink[key]
            if sink.get("synthetic"):
                assistant.metadata["synthetic"] = True
            await self._on_message(assistant)

    async def _shutdown(self) -> None:
        try:
            if self.conversation.messages and not self.o["no_save"]:
                await self._save()
                console.print(f"[dim]conversation saved: {self.conversation.id}[/dim]")
        finally:
            if self.stack is not None:
                await self.stack.worker.stop()
                if self.worker_task is not None:
                    self.worker_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await self.worker_task
                await self.stack.close()
            if self.engine is not None:
                await self.engine.close()
            if self.state_repo is not None:
                await self.state_repo.close()
            if self.storage is not None:
                await self.storage.close()


async def handle_command(
    cmd: str,
    conversation: Conversation,
    *,
    on_feedback: Callable[[Message], Awaitable[None]],
    save: Callable[[], Awaitable[None]],
) -> str | None:
    """Handle an in-chat ``!command``. Returns "quit", "new", or None."""
    name, _, arg = cmd.strip().partition(" ")
    if name in ("!quit", "!exit"):
        return "quit"
    if name == "!new":
        return "new"
    if name == "!save":
        await save()
        console.print("[green]saved[/green]")
        return None
    if name == "!id":
        console.print(conversation.id)
        return None
    if name == "!help":
        console.print(Markdown(HELP))
        return None
    if name in ("!good", "!bad", "!correct"):
        last = conversation.get_last_assistant_message()
        if last is None:
            console.print("[yellow]No assistant reply yet[/yellow]")
            return None
        if name == "!correct":
            correction = arg.strip()
            if not correction:
                console.print("[yellow]Usage: !correct <what the reply should have been>[/yellow]")
                return None
            last.correction = correction
            last.feedback = "negative"
            console.print("[yellow]✏ correction recorded (it will be the training target)[/yellow]")
        else:
            last.feedback = "positive" if name == "!good" else "negative"
            console.print(
                "[green]✓ helpful[/green]" if name == "!good" else "[red]✗ unhelpful[/red]"
            )
        await on_feedback(last)
        return None
    console.print(f"[yellow]Unknown command {name}[/yellow] (try !help)")
    return None
