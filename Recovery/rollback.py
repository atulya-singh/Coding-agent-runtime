"""Strategy C: when the sandbox dies mid-run, go back to the last good checkpoint.

A command that times out costs the whole container, and with it the turn that
was running. Everything up to the turn before is on disk, so that is where the
run picks up, in a new container. Agent/run.py does the rebuilding; this module
holds what goes on the record and what the agent is told.

The agent has to be told. Its conversation is rewound to before the command that
killed the container, so left alone it would very likely run it again.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Tuple

from .context import HARNESS_PREFIX

MAX_COMMAND_CHARS = 300


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class RollbackStep:
    """One rollback, as it will appear on the run record."""

    #: The turn that was lost, and the last good one the run went back to.
    from_turn: int
    to_turn: int
    #: The good checkpoint the run was rebuilt from.
    checkpoint_id: str
    #: The call that took the container down, as far as the record shows.
    tool: str = ""
    error: str = ""
    at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict:
        return {
            "from_turn": self.from_turn,
            "to_turn": self.to_turn,
            "checkpoint_id": self.checkpoint_id,
            "tool": self.tool,
            "error": self.error,
            "at": self.at,
        }


def fatal_call(tool_calls: List[dict], turn: int) -> Tuple[str, str]:
    """The tool and error that killed the container during `turn`.

    The timeout itself if there is one: calls after it in the same turn also
    fail, but only because the container was already gone.
    """
    failed = [call for call in tool_calls if call.get("turn") == turn and call.get("error")]
    timed_out = [call for call in failed if "timed out" in call["error"]]
    if not failed:
        return "", ""
    call = (timed_out or failed)[0]
    error = " ".join(str(call["error"]).split())
    if len(error) > MAX_COMMAND_CHARS:
        error = error[: MAX_COMMAND_CHARS - 3] + "..."
    return str(call.get("tool", "")), error


def rollback_note(step: RollbackStep) -> str:
    cause = f" {step.tool} failed with: {step.error}." if step.tool else ""
    return (
        f"{HARNESS_PREFIX} the container was lost during your next turn and has been "
        f"rebuilt.{cause} Nothing from that turn was kept: the files are as they were "
        "at this point in the conversation. Do not repeat that call unchanged; if it "
        "is needed, narrow it so that it finishes in time."
    )


def with_note(messages: List[dict], note: str) -> List[dict]:
    """`messages` with the note added to the final user message.

    Added to it rather than sent after it: that message holds the tool results
    the API requires straight after the calls they answer. An agent that stopped
    without calling a tool left no such message, so the note becomes one. The
    original list is not modified.
    """
    if messages[-1]["role"] != "user":
        return [*messages, {"role": "user", "content": [{"type": "text", "text": note}]}]
    last = dict(messages[-1])
    content = last["content"]
    blocks = [{"type": "text", "text": content}] if isinstance(content, str) else list(content)
    last["content"] = [*blocks, {"type": "text", "text": note}]
    return [*messages[:-1], last]
