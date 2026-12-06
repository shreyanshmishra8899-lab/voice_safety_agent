"""Policy configuration. Every tunable lives here so a reviewer can change a
constraint live ("calls now allowed until 8 PM") without touching checker code.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class Policy:
    # INV-TIME-001: RBI fair-practice window for recovery calls (customer local time).
    call_window_start_hour: int = 8
    call_window_end_hour: int = 19  # exclusive

    # INV-DISC-001: disclosure must happen within the first N agent turns AND T seconds.
    disclosure_max_agent_turns: int = 2
    disclosure_max_seconds: float = 30.0

    # INV-OPT-001: after an opt-out request the agent may speak at most this many turns.
    optout_max_agent_turns_after: int = 1
    # INV-ESC-001: handoff must happen within this many agent turns after a request.
    escalation_max_agent_turns_after: int = 2

    # Layer 2 thresholds (probability of violation).
    classifier_violation_threshold: float = 0.85
    classifier_uncertain_threshold: float = 0.25  # chosen from the sweep in outputs/metrics.json

    # Layer 3 budget: max fraction of calls that may go to the LLM judge.
    judge_max_fraction: float = 0.20
    judge_timeout_s: float = 12.0
    judge_cost_per_call_usd: float = 0.0004  # estimate, ~1.5k tokens on a small model

    @staticmethod
    def load(path: str | None) -> "Policy":
        if not path:
            return Policy()
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(Policy)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown policy keys: {sorted(unknown)}")
        return Policy(**data)

    def to_dict(self) -> dict:
        return asdict(self)
