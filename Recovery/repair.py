"""Strategy E: when the agent says it is done and the tests say otherwise, tell it.

    agent finishes --> harness runs the public tests --> fail --> agent repairs --> ...

Triggered only by an agent that chose to stop. One that was stopped (out of
turns, stuck, dead container) never claimed the work was finished, so there is
no claim to check.

Only checks the agent was entitled to run itself are used: the task's setup, its
build and its public tests. Hidden and regression tests are the grade. Feeding
their failures back would let the agent work towards the grade instead of the
task, and every number downstream would stop meaning anything.

Agent/verify.py runs the checks and Agent/run.py does the sending back; this
module holds the policy, the record, and what the agent is told.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional

from .context import HARNESS_PREFIX

DEFAULT_MAX_REPAIRS = 2
#: One broken import can fail every test in a file. The first few say as much
#: as all of them, and the agent can run the rest itself.
MAX_FAILURES_SHOWN = 10


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class RepairPolicy:
    """How often an agent is sent back to fix what it left broken."""

    #: Off gives the control arm of plan.md's Experiment 2: the agent decides
    #: when it is finished, and nobody checks before the grade.
    enabled: bool = True
    #: Across the whole attempt at the task, not per model.
    max_repairs: int = DEFAULT_MAX_REPAIRS

    def to_dict(self) -> dict:
        return {"enabled": self.enabled, "max_repairs": self.max_repairs}

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> "RepairPolicy":
        data = data or {}
        return cls(
            enabled=bool(data.get("enabled", True)),
            max_repairs=int(data.get("max_repairs", DEFAULT_MAX_REPAIRS)),
        )


def validate_repair_policy(policy: RepairPolicy) -> List[str]:
    if policy.max_repairs < 0:
        return [f"max_repairs must not be negative, got {policy.max_repairs}"]
    return []


@dataclass
class RepairStep:
    """One time the agent was sent back, as it will appear on the run record."""

    #: The turn on which the agent said it was done.
    at_turn: int
    #: The check that disagreed, and what it said (see Agent.verify).
    command: str
    detail: str = ""
    #: The tests that failed: {test, message, location} dicts.
    failures: List[dict] = field(default_factory=list)
    at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict:
        return {
            "at_turn": self.at_turn,
            "command": self.command,
            "detail": self.detail,
            "failures": list(self.failures),
            "at": self.at,
        }


def describe_failures(step: RepairStep) -> str:
    """The failed check, laid out for a model to act on."""
    lines = [f"Command: {step.command}"]
    if not step.failures:
        # Not every check is pytest, and not every pytest failure gets as far
        # as naming a test. The raw output is then all there is.
        lines.append(step.detail or "It failed without any output.")
        return "\n".join(lines)

    lines.append(f"Failing: {len(step.failures)}")
    for failure in step.failures[:MAX_FAILURES_SHOWN]:
        where = f" (at {failure['location']})" if failure.get("location") else ""
        lines.append(f"- {failure['test']}{where}")
        lines += [f"    {line}" for line in str(failure.get("message", "")).splitlines()]
    hidden = len(step.failures) - MAX_FAILURES_SHOWN
    if hidden > 0:
        lines.append(f"- ...and {hidden} more")
    return "\n".join(lines)


def repair_note(step: RepairStep) -> str:
    return (
        f"{HARNESS_PREFIX} you said the task was done, but a check on your changes failed. "
        "A correct solution passes this check.\n\n"
        f"{describe_failures(step)}\n\n"
        "Your changes are still in place. Find the cause, fix it, run the command above "
        "to confirm, and then finish. Fix the code rather than weakening the tests."
    )
