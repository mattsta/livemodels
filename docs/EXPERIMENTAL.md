# Experimental features

These features are **off by default**. They work as described below but are
research-grade: they have known limitations, aren't covered by the
end-to-end tests, and may change incompatibly. LiveModels logs a warning at
startup and `livemodels doctor` lists them when any is enabled.

`configs/examples/experimental.yaml` shows how to turn them on.

## Memory chains (`memory`, `memory_training`)

**What it does:** keeps a per-conversation chain of _blocks_:

- Messages accumulate in an active block.
- The block is sealed after `max_tokens_per_block` / `max_seconds_per_block`, at a turn boundary.
- Older sealed blocks are consolidated in groups of `consolidation_factor` and optionally pruned.

With `memory_training.enabled`, consolidated blocks are replayed into training
batches to reinforce older material.

**Guarantees:**

- User/assistant pairs are never split across blocks.
- Feedback updates a message in place (no duplicates or double-counted tokens).
- Writes for a conversation are serialized within a process.
- Replayed blocks are marked as used only after a training run succeeds.
- Replay never emits a reply without its user prompt.
- Replay examples go through the same safety and filters as queue examples,
  jointly deduplicated with them.

**Limitations:**

- Token counts are approximate (word-based).
- Locking is per process: run one API server per database with memory enabled.
- Memory only accumulates when the training stack is active (`auto_enqueue` or
  `auto_train`); `memory.enabled` alone does nothing.
- `consolidation_strategy: newest` discards older blocks' content; prefer `merge`.
- Memory isn't injected into prompts. It only affects what is (re)trained on.

**Inspect:** `livemodels memory list|show|export|delete`.

The earlier "rehearsal" feature was removed. It generated text from block
metadata rather than block content and stored the result as training data.

## Policy layer (`policy`, `sambear`)

**What it does:** a small policy model looks at the conversation and decides
`speak`, `think` or `clarify`.

- `mode: compat` records the decision in each reply's metadata
  (`message.metadata.policy`) without changing behaviour.
- `mode: full` acts on it. `clarify` returns `sambear.clarify_response`, tagged
  `synthetic` and never trained on. `think` runs up to `max_think_steps`
  internal generations and adds their notes to a leading system message.

**Limitations:**

- **LiveModels ships no trained policy weights.** An untrained policy's decisions
  are arbitrary, so `mode: full` requires `sambear.checkpoint_path` (config
  validation enforces this). `compat` mode without a checkpoint only produces
  metadata, flagged `policy_trained: false`.
- The policy's suggested temperature/top-p are recorded but not applied.
- `think` multiplies generation cost by `1 + max_think_steps`.
- `filter.policy_min_confidence` / `policy_blocked_actions` gate training data
  on policy metadata; only meaningful with a trained policy.

A custom policy can be plugged in via `extensions.policy_engine` (see
[EXTENDING.md](EXTENDING.md)).

## Multi-stream generation (`multistream`)

**What it does:** generates `max_streams` candidate replies per request, using
the profiles in `stream_profiles` (prompt suffix/prefix, sampling overrides,
adapter). It then picks one by weight × diversity. A failing stream is skipped;
if all fail, the base engine answers. The trace is stored in
`message.metadata.multistream`.

**Limitations:**

- Every request costs `max_streams` generations. With the Transformers engine
  these run one after another; with vLLM, concurrently.
- `stream: true` can't stream tokens: the winner is known only after all
  candidates finish, so the reply arrives as one chunk.
- Selection rewards _difference_, not quality. With two profiles the
  higher-weight one always wins, so the second generation is wasted. It's
  useful for collecting diverse candidates (e.g. for preference data), not for
  improving answers.

## Policy replay report (`experiments replay-policy`, `GET /v1/experiments/replay/policy`)

Summarizes logged policy decisions against feedback-derived rewards, and
compares a "candidate" filter (minimum confidence, allowed or blocked actions).
This is a **descriptive scorecard over subsets of logged data**, not an
off-policy estimate: a candidate that keeps only confident turns will look
better simply because those turns were easier. Use it to explore logs, not to
choose policies.

## Extensions

Plugin contracts (inference engine, policy, quality filter, training selector)
are stable at version 1.0, but the `extensions register` / `registry`
commands only affect the current process. Configure plugins in YAML or install
them as entry points instead. See [EXTENDING.md](EXTENDING.md).
