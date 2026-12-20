"""
Registry for multi-stream profiles.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from livemodels.multistream.stream import StreamProfile


@dataclass
class StreamRegistry:
    """Stores stream profiles and manages their lifecycle."""

    streams: dict[str, StreamProfile] = field(default_factory=dict)

    @classmethod
    def from_profiles(cls, profiles: list[StreamProfile]) -> StreamRegistry:
        return cls({profile.name: profile for profile in profiles})

    def list(self, enabled_only: bool = True) -> list[StreamProfile]:
        profiles = list(self.streams.values())
        if enabled_only:
            profiles = [p for p in profiles if p.enabled]
        return profiles

    def get(self, name: str) -> StreamProfile | None:
        return self.streams.get(name)

    def add(self, profile: StreamProfile) -> None:
        self.streams[profile.name] = profile

    def disable(self, name: str) -> None:
        profile = self.streams.get(name)
        if profile:
            profile.enabled = False

    def enable(self, name: str) -> None:
        profile = self.streams.get(name)
        if profile:
            profile.enabled = True
