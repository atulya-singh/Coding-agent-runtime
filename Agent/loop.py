"""The agent loop: send the task, run what the model asks for, send back what happened.

    generate -> tool_use blocks -> execute in the sandbox -> tool_result blocks -> generate

Every exit is a named StopReason, so an agent failure is never mistaken for a harness one.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, List, Optional

from Execution.sandbox_tools import SandboxToolset
from Execution.tools.base import ToolResult
from Recovery.context import ContextAdvisor, ContextPolicy
from Tasks.schema import Task

from .client import ModelClient, ModelError
from .config import AgentConfig
from .pricing import cost_usd
from .prompts import build_initial_messages, build_system_prompt
from .tools import FINISH_TOOL_NAME, build_tool_specs

#: Cap on one tool result reaching the model, so a big file cannot fill the context.
MAX_TOOL_OUTPUT_CHARS = 20_000

#: Status of a snapshot taken mid-run. Every other status is a StopReason value.
IN_PROGRESS = "in_progress"


class StopReason(str, Enum):
    #: The model called `finish`.
    FINISHED = "finished"
    #: The model stopped calling tools without saying it was done.
    FINISHED_IMPLICIT = "finished_implicit"
    MAX_TURNS = "max_turns"
    BUDGET = "budget"
    #: A turn was cut off by max_tokens, so its last tool call may be truncated;
    #: continuing from it would send the API a malformed request.
    MAX_OUTPUT_TOKENS = "max_output_tokens"
    MODEL_ERROR = "model_error"
    #: The agent kept repeating itself after being told. Counts as a failed attempt.
    AGENT_LOOP = "agent_loop"
    #: A safety classifier declined the request. Neither a harness nor an agent failure.
    REFUSAL = "refusal"
    #: The container is gone (a command timed out), so every later call would fail too.
    SANDBOX_GONE = "sandbox_gone"

    @property
    def is_agent_decision(self) -> bool:
        """Did the agent choose to stop, rather than being stopped?"""
        return self in (StopReason.FINISHED, StopReason.FINISHED_IMPLICIT)

    @property
    def is_infrastructure(self) -> bool:
        """Did the harness break, rather than the agent fail? Hitting a limit does not count."""
        return self in (StopReason.MODEL_ERROR, StopReason.SANDBOX_GONE)


def zero_usage() -> dict:
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }


def add_usage(total: dict, delta: dict) -> dict:
    return {key: total.get(key, 0) + delta.get(key, 0) for key in zero_usage()}


def total_tokens(usage: dict) -> int:
    return sum(usage.get(key, 0) for key in zero_usage())


@dataclass
class AgentRun:
    """Everything one run produced. The record Phase 5 will checkpoint."""

    task_id: str
    model: str
    stop_reason: StopReason
    turns: int = 0
    #: Raw Anthropic message list, JSON-native and replayable as-is.
    messages: List[dict] = field(default_factory=list)
    #: Tool-call level history. Outputs are not duplicated here -- they are
    #: already in `messages` as tool_result blocks.
    tool_calls: List[dict] = field(default_factory=list)
    usage: dict = field(default_factory=zero_usage)
    cost_usd: Optional[float] = None
    #: What `finish` reported, or the model's last words if it stopped implicitly.
    summary: str = ""
    #: Why the run broke, for the reasons that are failures.
    error: str = ""
    #: Every transient failure the harness absorbed (Recovery.RetryAttempt dicts).
    retries: List[dict] = field(default_factory=list)
    #: Everything the harness told the agent about its own behaviour
    #: (Recovery.Guidance dicts).
    interventions: List[dict] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return total_tokens(self.usage)

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "model": self.model,
            "stop_reason": self.stop_reason.value,
            "turns": self.turns,
            "tool_calls": self.tool_calls,
            "usage": self.usage,
            "total_tokens": self.total_tokens,
            "cost_usd": self.cost_usd,
            "summary": self.summary,
            "error": self.error,
            "retries": self.retries,
            "interventions": self.interventions,
            "messages": self.messages,
        }


@dataclass
class Snapshot:
    """The loop's state at a turn boundary, the only point a run can resume from.

    Mid-turn, a tool_use may have no tool_result yet, and the API rejects that.
    """

    task_id: str
    model: str
    step: int
    status: str
    messages: List[dict] = field(default_factory=list)
    tool_calls: List[dict] = field(default_factory=list)
    usage: dict = field(default_factory=zero_usage)
    cost_usd: Optional[float] = None
    summary: str = ""
    error: str = ""
    retries: List[dict] = field(default_factory=list)
    interventions: List[dict] = field(default_factory=list)

    @property
    def is_terminal(self) -> bool:
        return self.status != IN_PROGRESS


def truncate(text: str, limit: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    """Keep the head and the tail. A test run's verdict is in its last lines and
    a file's signature is in its first, so dropping either end loses the part
    the model actually needs."""
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = limit - head
    dropped = len(text) - limit
    return f"{text[:head]}\n...[truncated {dropped} chars]...\n{text[-tail:]}"


def format_tool_output(result: ToolResult) -> str:
    if not result.success:
        return result.error or "tool failed with no error message"
    output = result.output
    text = output if isinstance(output, str) else json.dumps(output, indent=2, default=str)
    # An empty tool_result is rejected by the API, and "it worked and said
    # nothing" is a real outcome for write_file.
    return truncate(text) if text.strip() else "(no output)"


def refusal_error(details: Optional[dict]) -> str:
    """Say which classifier declined and why, rather than only that one did."""
    details = details or {}
    category = details.get("category") or "unspecified"
    explanation = details.get("explanation") or ""
    return f"the model declined the request (category: {category}) {explanation}".strip()


def tool_result_block(tool_use_id: str, content: str, is_error: bool = False) -> dict:
    return {
        "type": "tool_result",
        "tool_use_id": tool_use_id,
        "content": content,
        "is_error": is_error,
    }


class AgentLoop:
    def __init__(
        self,
        task: Task,
        toolset: SandboxToolset,
        client: ModelClient,
        config: Optional[AgentConfig] = None,
        on_turn: Optional[Callable[[Snapshot], None]] = None,
        resume_from: Optional[dict] = None,
        advisor: Optional[ContextAdvisor] = None,
    ):
        self.task = task
        self.toolset = toolset
        self.client = client
        self.config = config or client.config
        self.system = build_system_prompt(task)
        self.tool_specs = build_tool_specs(toolset)
        #: Strategy B. Gets the same tool specs the model was given.
        self.advisor = advisor or ContextAdvisor(
            getattr(self.config, "context", None) or ContextPolicy(), self.tool_specs
        )
        #: Called at every turn boundary and once at the end. A plain callable
        #: rather than a checkpoint store, so persistence stays out of here.
        self.on_turn = on_turn
        #: `{messages, tool_calls, usage, turns}` from an earlier run of this task.
        self.resume_from = resume_from

    def run(self) -> AgentRun:
        prior = self.resume_from or {}
        messages = list(prior.get("messages") or []) or build_initial_messages(self.task)
        usage = add_usage(zero_usage(), prior.get("usage") or {})
        tool_calls = list(prior.get("tool_calls") or [])
        # Carried over: the budgets cover the whole attempt, not each process.
        turns = int(prior.get("turns") or 0)
        # Also carried over, so the record covers the whole attempt.
        prior_retries = list(prior.get("retries") or [])
        # The advisor itself starts fresh: the tool outputs it compares are not saved.
        prior_interventions = list(prior.get("interventions") or [])

        def retries() -> List[dict]:
            # After a rollback the client's log still holds retries already carried
            # over. Entries are timestamped, so equal ones are the same retry.
            return prior_retries + [r for r in self._client_retries() if r not in prior_retries]

        def interventions() -> List[dict]:
            return prior_interventions + self.advisor.interventions

        def record(status: str, summary: str = "", error: str = "") -> None:
            if self.on_turn is None:
                return
            self.on_turn(
                Snapshot(
                    task_id=self.task.task_id,
                    model=self.config.model,
                    step=turns,
                    status=status,
                    messages=messages,
                    tool_calls=tool_calls,
                    usage=usage,
                    cost_usd=cost_usd(usage, self.config.pricing_for_model()),
                    summary=summary,
                    error=error,
                    retries=retries(),
                    interventions=interventions(),
                )
            )

        def finish(reason: StopReason, summary: str = "", error: str = "") -> AgentRun:
            record(reason.value, summary, error)
            return AgentRun(
                task_id=self.task.task_id,
                model=self.config.model,
                stop_reason=reason,
                turns=turns,
                messages=messages,
                tool_calls=tool_calls,
                usage=usage,
                cost_usd=cost_usd(usage, self.config.pricing_for_model()),
                summary=summary,
                error=error,
                retries=retries(),
                interventions=interventions(),
            )

        # Saved before the first model call, so even an early kill can be resumed.
        record(IN_PROGRESS)

        while True:
            if turns >= self.config.max_turns:
                return finish(StopReason.MAX_TURNS)
            exceeded = self._budget_exceeded(usage)
            if exceeded:
                return finish(StopReason.BUDGET, error=exceeded)

            try:
                response = self.client.generate(messages, self.tool_specs, self.system)
            except ModelError as exc:
                return finish(StopReason.MODEL_ERROR, error=str(exc))

            usage = add_usage(usage, response.usage)
            messages.append({"role": "assistant", "content": response.content})
            turns += 1

            if response.stop_reason == "refusal":
                return finish(StopReason.REFUSAL, error=refusal_error(response.stop_details))

            if response.stop_reason == "max_tokens":
                return finish(StopReason.MAX_OUTPUT_TOKENS, error="model output hit max_tokens")

            blocks = response.tool_use_blocks()
            if not blocks:
                return finish(StopReason.FINISHED_IMPLICIT, summary=response.text())

            results = []
            notes: List[str] = []
            summary = None
            for block in blocks:
                name = block.get("name")
                arguments = block.get("input") or {}
                if name == FINISH_TOOL_NAME:
                    summary = arguments.get("summary", "")
                    results.append(tool_result_block(block["id"], "acknowledged"))
                    continue

                # Checked against the schema first, so the model is told which rule it
                # broke instead of seeing a Python error.
                rejection = self.advisor.check_call(name, arguments)
                if rejection is not None:
                    tool_calls.append(
                        self._tool_call_record(turns, name, arguments, rejection.message)
                    )
                    results.append(tool_result_block(block["id"], rejection.message, is_error=True))
                    continue

                # Sequential even when the model asks for several at once: they
                # share one filesystem, and a read after a write must see it.
                result = self.toolset.call(name, arguments)
                tool_calls.append(
                    {
                        "turn": turns,
                        "tool": name,
                        "arguments": arguments,
                        "success": result.success,
                        "error": result.error,
                        "duration_ms": round(result.duration_ms, 2),
                        "metadata": result.metadata,
                    }
                )
                results.append(
                    tool_result_block(
                        block["id"], format_tool_output(result), is_error=not result.success
                    )
                )

                guidance = self.advisor.observe(name, arguments, result)
                if guidance is not None:
                    notes.append(guidance.message)

            # Harness notes get their own text block, never mixed into tool output.
            content = results + ([{"type": "text", "text": "\n\n".join(notes)}] if notes else [])
            messages.append({"role": "user", "content": content})

            # Checked before `finish`: with the container gone there is no diff to collect.
            if self._sandbox_gone():
                return finish(
                    StopReason.SANDBOX_GONE,
                    summary=summary or "",
                    error="the sandbox was torn down (a command timed out)",
                )

            if summary is not None:
                return finish(StopReason.FINISHED, summary=summary)

            # Checked after `finish`: an agent that says it is done gets to be done.
            if self.advisor.escalated is not None:
                return finish(
                    StopReason.AGENT_LOOP,
                    error=self.advisor.escalated.message,
                )

            # Every tool_use is answered and the container is alive: the first
            # point since the last one where this run could be picked up again.
            record(IN_PROGRESS)

    @staticmethod
    def _tool_call_record(turn: int, name, arguments: dict, error: str) -> dict:
        """A call the harness refused. On the record like any other, because the
        model did make it -- `dispatched` is what separates the two."""
        return {
            "turn": turn,
            "tool": name,
            "arguments": arguments,
            "success": False,
            "error": error,
            "duration_ms": 0.0,
            "metadata": {},
            "dispatched": False,
        }

    def _client_retries(self) -> List[dict]:
        """The client's retry log, or empty if it keeps none (scripted clients do not)."""
        log = getattr(self.client, "retry_log", None)
        if log is None:
            return []
        to_dicts = getattr(log, "to_dicts", None)
        return to_dicts() if to_dicts is not None else [dict(entry) for entry in log]

    def _sandbox_gone(self) -> bool:
        """True once the toolset's container is gone. Scripted toolsets have none."""
        sandbox = getattr(self.toolset, "sandbox", None)
        return sandbox is not None and getattr(sandbox, "container_id", "live") is None

    def _budget_exceeded(self, usage: dict) -> str:
        limit = self.config.max_total_tokens
        if limit is not None and total_tokens(usage) >= limit:
            return f"token budget exhausted: {total_tokens(usage)} >= {limit}"
        budget = self.config.max_cost_usd
        if budget is not None:
            spent = cost_usd(usage, self.config.pricing_for_model())
            if spent is not None and spent >= budget:
                return f"cost budget exhausted: ${spent:.4f} >= ${budget:.4f}"
        return ""
