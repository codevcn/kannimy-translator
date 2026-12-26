"""Plugin registry for local AI agent adapters."""

from __future__ import annotations

from typing import Callable

from .base import LocalAgentAdapter


class AgentRegistry:
    """Register and resolve LocalAgentAdapter implementations by name."""

    def __init__(self) -> None:
        self._factories: dict[str, Callable[[], LocalAgentAdapter]] = {}

    def register(self, name: str, factory: Callable[[], LocalAgentAdapter]) -> None:
        self._factories[name.lower().strip()] = factory

    def get(self, name: str) -> LocalAgentAdapter:
        key = name.lower().strip()
        if key not in self._factories:
            raise KeyError(f"Unknown local agent adapter: {name!r}. Registered: {sorted(self._factories)}")
        return self._factories[key]()

    def available(self) -> list[str]:
        return sorted(self._factories)


def build_default_agent_registry() -> AgentRegistry:
    from .adapters.antigravity_handoff import AntigravityHandoffAdapter
    from .adapters.codex_cli import CodexCliAdapterStub
    from .adapters.generic_cmd import GenericCmdAdapterStub

    reg = AgentRegistry()
    reg.register("antigravity_handoff", AntigravityHandoffAdapter)
    reg.register("codex_cli", CodexCliAdapterStub)
    reg.register("generic_cmd", GenericCmdAdapterStub)
    return reg
