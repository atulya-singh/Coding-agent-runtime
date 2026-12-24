"""Strategy F: throw the conversation away, keep the files, and start again.

The last resort, for a run nothing else can save. A long conversation full of
failed attempts pulls the next attempt towards the same mistakes; the same model
reading the same files without it may well see what it missed.

Three endings lead here:

    agent_loop          stuck, with no stronger model to hand over to (Strategy D
                        goes first when there is one)
    max_output_tokens   a reply was cut off, so its last tool call may be half
                        written and the conversation cannot be continued
    failed_checks       it finished, and its work still fails a check after every
                        repair Strategy E allows

Running out of turns or money is not one of them. Those limits cover the whole
attempt, so there would be nothing to restart with.

The new agent gets the task, the files as they were left, and a short summary of
what happened. Agent/run.py does the restarting; this module holds the policy,
the record, and what the new agent is told.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional

from .escalation import summarize_attempt

DEFAULT_MAX_RESTARTS = 1

AGENT_LOOP = "agent_loop"
MAX_OUTPUT_TOKENS = "max_output_tokens"
FAILED_CHECKS = "failed_checks"

#: How the summary for the new agent opens, by reason.
OPENINGS = {
    AGENT_LOOP: "A previous attempt got stuck repeating itself and was stopped.",
    MAX_OUTPUT_TOKENS: (
        "A previous attempt was stopped because one of its replies was too long and was "
        "cut off. Work in smaller steps: edit part of a file rather than rewriting it."
    ),
    FAILED_CHECKS: "A previous attempt said it was done, but its work still fails a check.",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class RestartPolicy:
    """How often a task is started over. Configuration, not code."""

    #: Off gives the control arm: a run nothing else can save ends there.
    enabled: bool = True
    #: Across the whole attempt at the task, not per model.
    max_restarts: int = DEFAULT_MAX_RESTARTS

    def to_dict(self) -> dict:
        return {"enabled": self.enabled, "max_restarts": self.max_restarts}

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> "RestartPolicy":
        data = data or {}
        return cls(
            enabled=bool(data.get("enabled", True)),
            max_restarts=int(data.get("max_restarts", DEFAULT_MAX_RESTARTS)),
        )


def validate_restart_policy(policy: RestartPolicy) -> List[str]:
    if policy.max_restarts < 0:
        return [f"max_restarts must not be negative, got {policy.max_restarts}"]
    return []


@dataclass
class RestartStep:
    """One restart, as it will appear on the run record."""

    #: One of the three reasons above.
    reason: str
    model: str
    #: The turn the abandoned conversation had reached.
    at_turn: int
    at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict:
        return {
            "reason": self.reason,
            "model": self.model,
            "at_turn": self.at_turn,
            "at": self.at,
        }


def restart_summary(
    reason: str, tool_calls: List[dict], interventions: List[dict], failures: str = ""
) -> str:
    """What the new agent is told. `failures` is the check that still fails
    (repair.describe_failures), when that is why it is here."""
    summary = summarize_attempt(tool_calls, interventions, OPENINGS[reason])
    return f"{summary}\n\nThe check that still fails:\n{failures}" if failures else summary
