"""
Personality and routing primitives.

This package provides a lightweight, pluggable way to:
- apply system-prompt "personalities" to conversations
- optionally run simple experiments (A/B or multi-variant) over personalities

The goal is to keep these concerns decoupled from:
- inference backends (transformers vs vLLM)
- training pipelines (SFT/DPO)
- storage (SQLite/Postgres)
"""
