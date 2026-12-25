"""What a run looks like written down: enough to rebuild it somewhere else.

A checkpoint is the conversation plus the diff against the base commit. Nothing is
recovered from the old container.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional
from uuid import uuid4

#: Bumped whenever the fields change. Checkpoints from other versions are refused.
#: 2 retries, 3 interventions, 4 escalations, 5 rollbacks, 6 repairs, 7 restarts.
CHECKPOINT_VERSION = 7

#: Status of a checkpoint taken mid-run. Every other value is a StopReason.
IN_PROGRESS = "in_progress"

#: Stop reasons where the agent said it was done, so there is nothing to continue.
#: Strings, to avoid importing Agent; the selftest checks they match.
AGENT_DECIDED = ("finished", "finished_implicit")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_checkpoint_id() -> str:
    return uuid4().hex[:12]


@dataclass
class Checkpoint:
    task_id: str
    step: int = 0
    status: str = IN_PROGRESS
    checkpoint_id: str = field(default_factory=new_checkpoint_id)
    #: The checkpoint this one continues from.
    parent_checkpoint_id: str = ""
    created_at: str = field(default_factory=utc_now)

    model: str = ""
    provider: str = ""
    #: The AgentConfig this ran under. Resuming with different budgets is
    #: allowed, but the record must show it happened.
    agent_config: dict = field(default_factory=dict)
    #: Same shape as EvaluationResult.provenance: repository, commit, image.
    provenance: dict = field(default_factory=dict)

    messages: List[dict] = field(default_factory=list)
    tool_calls: List[dict] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    cost_usd: Optional[float] = None
    summary: str = ""
    error: str = ""
    #: Transient failures absorbed so far, including before a resume
    #: (Recovery RetryAttempt dicts).
    retries: List[dict] = field(default_factory=list)
    #: What the harness told the agent about its own behaviour (Recovery
    #: Guidance dicts): rejected tool calls, loops, repeated failures.
    interventions: List[dict] = field(default_factory=list)
    #: Handoffs to a stronger model so far (Recovery EscalationStep dicts).
    #: `usage` and `cost_usd` above cover only the current model.
    escalations: List[dict] = field(default_factory=list)
    #: Times the container was lost and rebuilt (Recovery RollbackStep dicts).
    rollbacks: List[dict] = field(default_factory=list)
    #: Times the agent said it was done and was sent back because a check failed
    #: (Recovery RepairStep dicts).
    repairs: List[dict] = field(default_factory=list)
    #: Times the conversation was thrown away and the task started over with the
    #: files kept (Recovery RestartStep dicts).
    restarts: List[dict] = field(default_factory=list)

    patch_sha256: str = ""
    patch_meta: dict = field(default_factory=dict)
    #: Why the diff could not be taken, if it could not. Such a checkpoint is not
    #: resumable, since resuming would silently lose work.
    patch_error: str = ""

    checkpoint_version: int = CHECKPOINT_VERSION

    #: The diff itself, stored beside the JSON as a `.patch` file.
    patch_text: str = ""

    @property
    def is_terminal(self) -> bool:
        return self.status != IN_PROGRESS

    @property
    def resumable(self) -> str:
        """Empty if this can be continued, else why it cannot."""
        if self.patch_error:
            return f"the work was never captured: {self.patch_error}"
        if self.status in AGENT_DECIDED:
            return f"the run already ended on its own terms ({self.status})"
        return ""

    def resume_state(self) -> dict:
        """What AgentLoop needs to pick up where this left off, as a plain dict."""
        return {
            "messages": self.messages,
            "tool_calls": self.tool_calls,
            "usage": self.usage,
            "turns": self.step,
            "retries": self.retries,
            "interventions": self.interventions,
        }

    def filename_stem(self) -> str:
        """Zero-padded so a plain directory listing is in run order."""
        return f"{self.step:06d}-{self.checkpoint_id}"

    def to_dict(self) -> dict:
        # patch_text is deliberately absent: it lives in the sidecar file.
        return {
            "checkpoint_version": self.checkpoint_version,
            "checkpoint_id": self.checkpoint_id,
            "parent_checkpoint_id": self.parent_checkpoint_id,
            "task_id": self.task_id,
            "step": self.step,
            "status": self.status,
            "created_at": self.created_at,
            "model": self.model,
            "provider": self.provider,
            "agent_config": self.agent_config,
            "provenance": self.provenance,
            "usage": self.usage,
            "cost_usd": self.cost_usd,
            "summary": self.summary,
            "error": self.error,
            "retries": self.retries,
            "interventions": self.interventions,
            "escalations": self.escalations,
            "rollbacks": self.rollbacks,
            "repairs": self.repairs,
            "restarts": self.restarts,
            "patch_sha256": self.patch_sha256,
            "patch_meta": self.patch_meta,
            "patch_error": self.patch_error,
            "tool_calls": self.tool_calls,
            "messages": self.messages,
        }

    @classmethod
    def from_dict(cls, data: dict, patch_text: str = "") -> "Checkpoint":
        data = data or {}
        return cls(
            task_id=str(data.get("task_id", "")),
            step=int(data.get("step", 0)),
            status=str(data.get("status", IN_PROGRESS)),
            checkpoint_id=str(data.get("checkpoint_id") or new_checkpoint_id()),
            parent_checkpoint_id=str(data.get("parent_checkpoint_id", "")),
            created_at=str(data.get("created_at", "")),
            model=str(data.get("model", "")),
            provider=str(data.get("provider", "")),
            agent_config=data.get("agent_config") or {},
            provenance=data.get("provenance") or {},
            messages=data.get("messages") or [],
            tool_calls=data.get("tool_calls") or [],
            usage=data.get("usage") or {},
            cost_usd=data.get("cost_usd"),
            summary=str(data.get("summary", "")),
            error=str(data.get("error", "")),
            retries=data.get("retries") or [],
            interventions=data.get("interventions") or [],
            escalations=data.get("escalations") or [],
            rollbacks=data.get("rollbacks") or [],
            repairs=data.get("repairs") or [],
            restarts=data.get("restarts") or [],
            patch_sha256=str(data.get("patch_sha256", "")),
            patch_meta=data.get("patch_meta") or {},
            patch_error=str(data.get("patch_error", "")),
            checkpoint_version=int(data.get("checkpoint_version", CHECKPOINT_VERSION)),
            patch_text=patch_text,
        )

    def summary_line(self) -> str:
        line = f"step {self.step:>3}  {self.status:<18} {self.checkpoint_id}"
        if self.patch_meta.get("files"):
            line += f"  {len(self.patch_meta['files'])} file(s) changed"
        if self.retries:
            line += f"  {len(self.retries)} retried"
        if self.interventions:
            line += f"  {len(self.interventions)} nudged"
        if self.rollbacks:
            line += f"  {len(self.rollbacks)} rolled back"
        if self.repairs:
            line += f"  {len(self.repairs)} sent back"
        if self.restarts:
            line += f"  {len(self.restarts)} restarted"
        if self.escalations:
            line += f"  escalated to {self.model}"
        if self.patch_error:
            line += f"  !! {self.patch_error[:60]}"
        return line
