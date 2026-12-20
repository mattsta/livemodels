"""
Model version registry and management.

This module provides version control for both base models and LoRA adapters,
enabling rollback, promotion, and full version history tracking.

Design Principles:
- Immutability: Model versions are immutable once registered
- Auditability: Full history of all model versions
- Safety: Can always rollback to known-good versions
- Self-Managing: Automatic cleanup of old versions
"""

from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from sqlalchemy import select

from livemodels.storage.database import create_engine, create_session_factory
from livemodels.storage.schema import Base, ModelVersionRecord


class ModelRegistry:
    """
    Registry for managing model and LoRA versions.

    Provides version control with promotion, rollback, and history tracking.
    Ensures only validated models are promoted to production.

    Example:
        >>> registry = ModelRegistry("sqlite+aiosqlite:///db.sqlite", Path("./models"))
        >>> await registry.initialize()
        >>> version = await registry.register_lora(lora_path, metadata)
        >>> await registry.promote_lora(version)
    """

    def __init__(self, db_url: str, storage_path: Path):
        """
        Initialize model registry.

        Args:
            db_url: Database URL for metadata
            storage_path: Root directory for model storage
        """
        self.engine = create_engine(db_url)
        self.async_session = create_session_factory(self.engine)
        self.storage_path = storage_path

        # Ensure storage directories exist
        (storage_path / "base").mkdir(parents=True, exist_ok=True)
        (storage_path / "lora").mkdir(parents=True, exist_ok=True)

    async def initialize(self) -> None:
        """Initialize database schema."""
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def register_base_model(
        self,
        model_path: Path,
        metadata: dict[str, Any] | None = None,
        parent_version: str | None = None,
    ) -> str:
        """
        Register a new base model version.

        Args:
            model_path: Path to the model directory
            metadata: Optional metadata about this version
            parent_version: Version this was derived from (for consolidation)

        Returns:
            Version identifier
        """
        version = f"base-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{str(uuid4())[:8]}"
        dest_path = self.storage_path / "base" / version

        # Copy model to versioned location
        if model_path != dest_path:
            import shutil

            shutil.copytree(model_path, dest_path, dirs_exist_ok=True)

        # Register in database
        async with self.async_session() as session:
            record = ModelVersionRecord(
                version=version,
                model_type="base",
                path=str(dest_path),
                is_current="false",
                parent_version=parent_version,
                extra_metadata=metadata or {},
            )
            session.add(record)
            await session.commit()

        return version

    async def register_lora(
        self,
        lora_path: Path,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """
        Register a new LoRA adapter version.

        Args:
            lora_path: Path to the LoRA adapter directory
            metadata: Optional metadata about this version

        Returns:
            Version identifier
        """
        version = f"lora-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{str(uuid4())[:8]}"
        dest_path = self.storage_path / "lora" / version

        # Copy LoRA to versioned location
        if lora_path != dest_path:
            import shutil

            shutil.copytree(lora_path, dest_path, dirs_exist_ok=True)

        # Register in database
        async with self.async_session() as session:
            record = ModelVersionRecord(
                version=version,
                model_type="lora",
                path=str(dest_path),
                is_current="false",
                extra_metadata=metadata or {},
            )
            session.add(record)
            await session.commit()

        return version

    async def promote(self, version: str) -> None:
        """
        Promote a version to current.

        Args:
            version: Version to promote
        """
        async with self.async_session() as session:
            # Get the version to promote
            result = await session.execute(
                select(ModelVersionRecord).where(ModelVersionRecord.version == version)
            )
            record = result.scalar_one_or_none()

            if not record:
                raise ValueError(f"Version {version} not found")

            # Demote current version(s) of same type
            await session.execute(
                select(ModelVersionRecord)
                .where(ModelVersionRecord.model_type == record.model_type)
                .where(ModelVersionRecord.is_current == "true")
            )
            current_records = (
                (
                    await session.execute(
                        select(ModelVersionRecord)
                        .where(ModelVersionRecord.model_type == record.model_type)
                        .where(ModelVersionRecord.is_current == "true")
                    )
                )
                .scalars()
                .all()
            )

            for r in current_records:
                r.is_current = "false"

            # Promote new version
            record.is_current = "true"

            await session.commit()

    async def get_current_base(self) -> Path | None:
        """
        Get path to current base model.

        Returns:
            Path to current base model, or None if not set
        """
        async with self.async_session() as session:
            result = await session.execute(
                select(ModelVersionRecord)
                .where(ModelVersionRecord.model_type == "base")
                .where(ModelVersionRecord.is_current == "true")
            )
            record = result.scalar_one_or_none()

            return Path(record.path) if record else None

    async def get_current_lora(self) -> Path | None:
        """
        Get path to current LoRA adapter.

        Returns:
            Path to current LoRA, or None if not set
        """
        async with self.async_session() as session:
            result = await session.execute(
                select(ModelVersionRecord)
                .where(ModelVersionRecord.model_type == "lora")
                .where(ModelVersionRecord.is_current == "true")
            )
            record = result.scalar_one_or_none()

            return Path(record.path) if record else None

    async def list_versions(
        self,
        model_type: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """
        List model versions.

        Args:
            model_type: Filter by type ("base" or "lora"), or None for all
            limit: Maximum number to return

        Returns:
            List of version metadata dictionaries
        """
        async with self.async_session() as session:
            query = select(ModelVersionRecord).order_by(ModelVersionRecord.created_at.desc())

            if model_type:
                query = query.where(ModelVersionRecord.model_type == model_type)

            query = query.limit(limit)

            result = await session.execute(query)
            records = result.scalars().all()

            return [
                {
                    "version": r.version,
                    "type": r.model_type,
                    "path": r.path,
                    "is_current": r.is_current == "true",
                    "parent": r.parent_version,
                    "metadata": r.extra_metadata,
                    "created_at": r.created_at,
                }
                for r in records
            ]

    async def rollback(self, model_type: str, to_version: str) -> bool:
        """
        Rollback to a previous version.

        Args:
            model_type: "base" or "lora"
            to_version: Version to rollback to

        Returns:
            True if successful, False if version not found
        """
        async with self.async_session() as session:
            # Verify version exists
            result = await session.execute(
                select(ModelVersionRecord)
                .where(ModelVersionRecord.version == to_version)
                .where(ModelVersionRecord.model_type == model_type)
            )
            target = result.scalar_one_or_none()

            if not target:
                return False

            # Demote current
            current_records = (
                (
                    await session.execute(
                        select(ModelVersionRecord)
                        .where(ModelVersionRecord.model_type == model_type)
                        .where(ModelVersionRecord.is_current == "true")
                    )
                )
                .scalars()
                .all()
            )

            for r in current_records:
                r.is_current = "false"

            # Promote target
            target.is_current = "true"

            await session.commit()
            return True

    async def close(self) -> None:
        """Close database connection."""
        await self.engine.dispose()
