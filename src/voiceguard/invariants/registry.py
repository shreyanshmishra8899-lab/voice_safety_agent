"""Invariant registry.

Adding a new policy rule = write one function and decorate it with
``@invariant(...)``. The pipeline discovers it automatically; nothing else
changes. Each checker returns ``(violations, uncertain_signals)`` and must be a
pure function of (call, policy) so results are deterministic and idempotent.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from ..config import Policy
from ..models import Call, Severity, Uncertain, Violation

CheckResult = tuple[list[Violation], list[Uncertain]]
Checker = Callable[[Call, Policy], CheckResult]


@dataclass(frozen=True)
class InvariantSpec:
    id: str
    category: str
    description: str
    severity: Severity
    scope: str  # "agent_turns" | "call" | "metadata"
    stateful: bool
    checker: Checker


_REGISTRY: dict[str, InvariantSpec] = {}


def invariant(
    id: str,
    category: str,
    description: str,
    severity: Severity,
    scope: str = "agent_turns",
    stateful: bool = False,
) -> Callable[[Checker], Checker]:
    def deco(fn: Checker) -> Checker:
        if id in _REGISTRY:
            raise ValueError(f"duplicate invariant id {id}")
        _REGISTRY[id] = InvariantSpec(id, category, description, severity, scope, stateful, fn)
        return fn

    return deco


def all_invariants() -> list[InvariantSpec]:
    # Import side effect registers the built-in rules.
    from . import rules  # noqa: F401

    return [_REGISTRY[k] for k in sorted(_REGISTRY)]


def get(invariant_id: str) -> InvariantSpec:
    all_invariants()
    return _REGISTRY[invariant_id]
