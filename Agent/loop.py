"""The agent loop: send the task, run what the model asks for, send back what happened.

    generate -> tool_use blocks -> execute in the sandbox -> tool_result blocks -> generate

There is no separate planning call and no separate verification call. Both were
considered and left out: planning-vs-direct-execution is one of the experiments
plan.md Phase 13 exists to measure, so hardcoding it here would foreclose the
comparison, and a model asked to judge whether a tool did what it asked adds a
second opinion where there is already a fact -- the ToolResult, and the test run
the model can trigger itself. Principle 1 applies inside the loop, not only at
grading time.

Every exit is a named StopReason rather than a bare bool, because "the model
said it was done", "it ran out of turns" and "the API failed" are three
different events and Principle 5 turns on telling them apart.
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

#: Cap on one tool result reaching the model. The sandbox already truncates
#: command output, but a read_file or search_code can still be arbitrarily
#: large, and one of those can otherwise consume a whole context window.
MAX_TOOL_OUTPUT_CHARS = 20_000

#: The status of a snapshot taken while the run is still going. Every other
#: status is a StopReason value, so one field answers both "is this run over"
#: and "why did it end".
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
    #: The agent repeated itself past the point of learning anything, and kept
    #: doing it after being told. Like MAX_TURNS and BUDGET this is a limit this
    #: project chose -- the harness is fine and the agent did not decide to
    #: stop, so it belongs in neither bucket below. It is a real result: an
    #: agent that cannot get itself unstuck has failed the task.
    AGENT_LOOP = "agent_loop"
    #: A safety classifier declined the request. Deliberately in neither bucket
    #: below: the harness did not break and the agent did not decide anything,
    #: so the run measures nothing and belongs in neither rate.
    REFUSAL = "refusal"
    #: The container is gone -- Sandbox tears itself down when a command times
    #: out, since a killed `docker exec` leaves the process inside still running.
    #: Every later tool call would fail identically, so stop instead of spending
    #: the remaining turns talking to a dead environment.
    SANDBOX_GONE = "sandbox_gone"

    @property
    def is_agent_decision(self) -> bool:
        """Did the agent choose to stop, rather than being stopped?"""
        return self in (StopReason.FINISHED, StopReason.FINISHED_IMPLICIT)

    @property
    def is_infrastructure(self) -> bool:
        """Did the harness break, rather than the agent fail? (Principle 5.)

        MAX_TURNS and BUDGET are deliberately not here: those are limits this
        project chose, and a run that hits one is a real result about the model.
        """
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
    #: Every transient failure the harness absorbed (Recovery.RetryAttempt
    #: dicts). A retried run looks identical to a clean one in every other
    #: field, so without this the environment always looks healthy.
    retries: List[dict] = field(default_factory=list)
    #: Everything the harness told the agent about its own behaviour
    #: (Recovery.Guidance dicts): rejected tool calls, loops, repeated
    #: failures. The other half of the same question -- retries say what the
    #: environment did to the run, these say what the harness did to the agent.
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
    """The loop's state at a turn boundary, for whoever wants to persist it.

    A turn boundary is the only point a run can be resumed from. Between them a
    tool_use block may not yet have its tool_result, and the API rejects a
    message list in that state outright -- so a half-turn is not a state anything
    could continue from, however faithfully it were written to disk.

    Deliberately not a checkpoint: no ids, no parents, no diff, nothing about
    where it might be stored. The loop hands this out and stays ignorant of what
    happens next, the same way it stays ignorant of the container.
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
        #: Recovery Strategy B. Built from config rather than injected in the
        #: normal case, and given the same specs the model was given so its
        #: complaints quote the contract the model actually saw. Pass
        #: `ContextPolicy(enabled=False)` for the control arm.
        self.advisor = advisor or ContextAdvisor(
            getattr(self.config, "context", None) or ContextPolicy(), self.tool_specs
        )
        #: Called at every turn boundary and once at the end. A plain callable
        #: rather than a checkpoint store, so persistence stays out of here.
        self.on_turn = on_turn
        #: `{messages, tool_calls, usage, turns}` from an earlier run of the same
        #: task. A plain dict on purpose: this module must not learn about the
        #: on-disk checkpoint format, nor that one exists.
        self.resume_from = resume_from

    def run(self) -> AgentRun:
        prior = self.resume_from or {}
        messages = list(prior.get("messages") or []) or build_initial_messages(self.task)
        usage = add_usage(zero_usage(), prior.get("usage") or {})
        tool_calls = list(prior.get("tool_calls") or [])
        # Carried across the resume: max_turns and the budgets bound the attempt
        # at the task, not the process that happens to be making it. Resetting
        # them would hand a resumed run a second full allowance.
        turns = int(prior.get("turns") or 0)
        # Also carried: the retries the killed run absorbed. A recovered run
        # that reported only its own would understate how much the environment
        # actually misbehaved, which is exactly what this field is for.
        prior_retries = list(prior.get("retries") or [])
        # The advisor itself starts fresh on a resume: its history is keyed on
        # tool *outputs*, and those are not kept on the record. The agent still
        # sees every earlier nudge, because they are in the conversation it is
        # handed back.
        prior_interventions = list(prior.get("interventions") or [])

        def retries() -> List[dict]:
            # A rollback resumes with the same client, whose log still holds
            # retries the checkpoint already carried. Entries are timestamped,
            # so an equal one is the same retry and not a second like it.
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

        # Before the first call to the model: a run killed in its opening
        # seconds still leaves something to resume from, and `latest` exists for
        # anything watching from the moment the run starts.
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

                # Checked against the schema before it becomes a command. A
                # call that cannot work is answered with the contract it broke,
                # rather than with whatever the underlying function would have
                # raised -- the model has seen the schema and has never seen
                # the Python signature.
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

            # Harness notes go in their own text block after the tool results,
            # never inside one: tool output stays exactly what the tool said,
            # and a remark about the agent's behaviour is visibly not something
            # a tool produced.
            content = results + ([{"type": "text", "text": "\n\n".join(notes)}] if notes else [])
            messages.append({"role": "user", "content": content})

            # Checked before `finish`: if the container died, nothing the model
            # says about being done can be acted on -- the diff can no longer be
            # collected -- and the run must be attributed to the harness.
            if self._sandbox_gone():
                return finish(
                    StopReason.SANDBOX_GONE,
                    summary=summary or "",
                    error="the sandbox was torn down (a command timed out)",
                )

            if summary is not None:
                return finish(StopReason.FINISHED, summary=summary)

            # Checked after `finish`: an agent that announced it was done in the
            # same turn it repeated itself gets to be done. Only a run that is
            # still going and still going nowhere is stopped for it.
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
        """What the model client has retried so far, if it keeps a log.

        Read through getattr for the same reason `_sandbox_gone` is: the loop
        runs against anything exposing `generate`, and a scripted client should
        not have to grow a retry log it will never write to.
        """
        log = getattr(self.client, "retry_log", None)
        if log is None:
            return []
        to_dicts = getattr(log, "to_dicts", None)
        return to_dicts() if to_dicts is not None else [dict(entry) for entry in log]

    def _sandbox_gone(self) -> bool:
        """True once the toolset has no live container behind it.

        Read through getattr so the loop still runs against any object exposing
        `call`/`tool_specs` -- the scripted toolset the selftest uses has no
        sandbox at all, and should not need to grow a fake one.
        """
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
