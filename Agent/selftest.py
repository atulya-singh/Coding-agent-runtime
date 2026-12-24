"""Prove the loop's control flow before spending a single real token.

Every exit path, budget and malformed-input case is driven here against a
scripted model and a fake toolset, so the whole thing runs with no Docker, no
API key and no network. That matters because the expensive half of this system
(a real model, a real container) is the worst place to discover that the loop
mishandles a truncated turn or forgets to answer a tool_use block.

The live half then runs the whole thing for real -- container, setup, toolhost,
tool calls, diff, grade -- with a scripted agent that replays the task's known
upstream fix. It needs Docker but still no API key: if that run does not grade
as solved, the wiring is wrong, because the patch is correct by construction.

    python -m Agent.selftest              # offline checks, then one live task
    python -m Agent.selftest --offline    # no Docker, no network
"""
from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import List, Optional

from Evaluation.patch import Patch, apply_patch
from Evaluation.result import Outcome
from Evaluation.selftest import PYTEST_FAILURES, Checks
from Execution.tools.base import ToolResult
from Recovery.context import ContextPolicy
from Recovery.escalation import EscalationPolicy
from Recovery.repair import RepairPolicy
from Recovery.restart import RestartPolicy
from Recovery.retry import RetryAttempt, RetryLog
from State.checkpoint import Checkpoint
from State.recorder import CheckpointRecorder
from State.store import CheckpointStore
from Tasks.harness import DEFAULT_REPO_CACHE, ensure_repo, file_at_commit
from Tasks.loader import discover_task_dirs, load_task
from Sandbox import SandboxResult
from Sandbox.secrets import SecretBroker
from Tasks.schema import Difficulty, Task, TaskCategory

from .client import ModelClient, ModelError, ModelResponse
from .config import DEFAULT_MODEL, AgentConfig, validate_config
from .loop import (
    IN_PROGRESS,
    AgentLoop,
    AgentRun,
    Snapshot,
    StopReason,
    add_usage,
    format_tool_output,
    total_tokens,
    truncate,
    zero_usage,
)
from .pricing import ModelPricing, cost_usd
from .replay import SCRIPTED_USAGE as USAGE
from .replay import ScriptedClient, finish_turn, replay_fix, text_turn, tool_turn
from .run import (
    RunConfig,
    TaskRun,
    run_task,
    run_task_with_recovery,
    run_task_with_rollback,
)
from .tools import FINISH_TOOL_NAME, build_tool_specs
from .verify import Verification, verify

DATASET_DIR = Path(__file__).parent.parent / "Tasks" / "dataset"

# ---- doubles ---------------------------------------------------------------


class FakeToolset:
    """Stands in for SandboxToolset: same two methods the loop depends on."""

    SPECS = [
        {"name": "read_file", "description": "", "input_schema": {"type": "object"}},
        {"name": "run_tests", "description": "", "input_schema": {"type": "object"}},
    ]

    def __init__(self, results: Optional[dict] = None):
        self.results = results or {}
        self.calls: List[tuple] = []

    def tool_specs(self) -> list:
        return [dict(spec) for spec in self.SPECS]

    def call(self, tool_name, arguments=None) -> ToolResult:
        self.calls.append((tool_name, arguments or {}))
        if tool_name in self.results:
            return self.results[tool_name]
        return ToolResult(tool=tool_name, success=True, output=f"ran {tool_name}", duration_ms=1.0)


class DyingToolset(FakeToolset):
    """A FakeToolset whose sandbox tears itself down on the first call.

    Sandbox.run_command destroys the container when a command times out, because
    a killed `docker exec` leaves the process inside still running. Everything
    after that point fails identically, which is the case this stands in for.
    """

    class _Sandbox:
        container_id = "abc123"

    def __init__(self):
        super().__init__()
        self.sandbox = self._Sandbox()

    def call(self, tool_name, arguments=None) -> ToolResult:
        result = super().call(tool_name, arguments)
        self.sandbox.container_id = None
        return ToolResult(tool=tool_name, success=False, error="command timed out")


def sample_task() -> Task:
    return Task(
        task_id="selftest-001",
        repository="https://github.com/example/example",
        commit="0" * 40,
        language="python",
        category=TaskCategory.BUG_FIX,
        difficulty=Difficulty.EASY,
        description="Fix the thing.",
        public_tests="pytest -q",
    )


def run_loop(responses, toolset=None, config=None, on_turn=None, resume_from=None):
    config = config or AgentConfig()
    toolset = toolset or FakeToolset()
    client = ScriptedClient(responses, config)
    loop = AgentLoop(
        sample_task(), toolset, client, config, on_turn=on_turn, resume_from=resume_from
    )
    return loop.run(), toolset, client


# ---- checks ----------------------------------------------------------------


def check_tool_specs(c: Checks) -> None:
    specs = build_tool_specs(FakeToolset())
    names = [spec["name"] for spec in specs]
    c.check(f"{FINISH_TOOL_NAME} is offered alongside the real tools", FINISH_TOOL_NAME in names)
    c.equal("no tool is offered twice", len(names), len(set(names)))

    class Colliding(FakeToolset):
        SPECS = [{"name": FINISH_TOOL_NAME, "description": "", "input_schema": {}}]

    c.raises(
        "a toolset defining its own `finish` is rejected rather than shadowed",
        ValueError,
        lambda: build_tool_specs(Colliding()),
    )


def check_finish_path(c: Checks) -> None:
    run, toolset, _ = run_loop([tool_turn("read_file", {"path": "a.py"}), finish_turn("fixed it")])
    c.equal("calling finish ends the run", run.stop_reason, StopReason.FINISHED)
    c.equal("the finish summary is kept", run.summary, "fixed it")
    c.equal("both turns are counted", run.turns, 2)
    c.equal("only the real tool call is recorded", len(run.tool_calls), 1)
    c.equal("the recorded call names the tool", run.tool_calls[0]["tool"], "read_file")
    c.check(
        "finish is never dispatched to the toolset",
        all(name != FINISH_TOOL_NAME for name, _ in toolset.calls),
        f"toolset saw {toolset.calls}",
    )
    c.check("the agent chose to stop", run.stop_reason.is_agent_decision)


def check_message_shape(c: Checks) -> None:
    run, _, _ = run_loop([tool_turn("read_file", {"path": "a.py"}), finish_turn()])
    roles = [message["role"] for message in run.messages]
    c.equal("messages alternate from the initial user turn", roles, ["user", "assistant", "user", "assistant", "user"])

    requested, answered = [], []
    for message in run.messages:
        content = message["content"]
        if not isinstance(content, list):
            continue
        for block in content:
            if block.get("type") == "tool_use":
                requested.append(block["id"])
            if block.get("type") == "tool_result":
                answered.append(block["tool_use_id"])
    # An unanswered tool_use is rejected by the API on the very next call.
    c.equal("every tool_use gets exactly one tool_result", sorted(answered), sorted(requested))


def check_parallel_tool_calls(c: Checks) -> None:
    both = ModelResponse(
        content=[
            {"type": "tool_use", "id": "a", "name": "read_file", "input": {"path": "x"}},
            {"type": "tool_use", "id": "b", "name": "run_tests", "input": {}},
        ],
        stop_reason="tool_use",
        usage=dict(USAGE),
    )
    run, toolset, _ = run_loop([both, finish_turn()])
    c.equal("both tools in one turn run", [name for name, _ in toolset.calls], ["read_file", "run_tests"])
    c.equal("both are recorded", len(run.tool_calls), 2)
    # Only this turn's answers: the finish turn that follows is answered too.
    first_results = next(
        m["content"] for m in run.messages
        if isinstance(m["content"], list) and m["content"][0].get("type") == "tool_result"
    )
    c.equal("both are answered", sorted(block["tool_use_id"] for block in first_results), ["a", "b"])


def check_failed_tool(c: Checks) -> None:
    failing = ToolResult(tool="read_file", success=False, error="no such file: a.py")
    toolset = FakeToolset({"read_file": failing})
    run, _, _ = run_loop(
        [tool_turn("read_file", {"path": "a.py"}), finish_turn()], toolset=toolset
    )
    blocks = [b for m in run.messages if isinstance(m["content"], list) for b in m["content"] if b.get("type") == "tool_result"]
    failed_block = next(block for block in blocks if block["tool_use_id"] == "tu_1")
    c.check("a failed tool is flagged is_error to the model", failed_block["is_error"] is True)
    c.check("the error text is passed through", "no such file" in failed_block["content"])
    c.equal("a failed tool does not end the run", run.stop_reason, StopReason.FINISHED)
    c.check("the failure is recorded in the history", run.tool_calls[0]["success"] is False)


def check_implicit_finish(c: Checks) -> None:
    run, _, _ = run_loop([text_turn("I think that's everything")])
    c.equal("no tool call ends the run", run.stop_reason, StopReason.FINISHED_IMPLICIT)
    c.equal("the model's last words become the summary", run.summary, "I think that's everything")


def check_max_turns(c: Checks) -> None:
    config = AgentConfig(max_turns=3)
    never_done = [tool_turn("read_file", {"path": "a.py"}) for _ in range(10)]
    run, _, _ = run_loop(never_done, config=config)
    c.equal("the turn limit stops the run", run.stop_reason, StopReason.MAX_TURNS)
    c.equal("it stops at exactly the limit", run.turns, 3)
    c.check("being stopped is not an agent decision", not run.stop_reason.is_agent_decision)


def check_truncated_turn(c: Checks) -> None:
    cut_off = ModelResponse(
        content=[{"type": "tool_use", "id": "x", "name": "read_file", "input": {}}],
        stop_reason="max_tokens",
        usage=dict(USAGE),
    )
    run, toolset, _ = run_loop([cut_off, finish_turn()])
    c.equal("a truncated turn stops the run", run.stop_reason, StopReason.MAX_OUTPUT_TOKENS)
    c.equal("its possibly-incomplete tool call is not executed", toolset.calls, [])


def check_model_error(c: Checks) -> None:
    run, _, _ = run_loop([ModelError("503 overloaded")])
    c.equal("an API failure stops the run", run.stop_reason, StopReason.MODEL_ERROR)
    c.check("the failure is reported", "503" in run.error)


def check_token_budget(c: Checks) -> None:
    config = AgentConfig(max_turns=50, max_total_tokens=200)
    run, _, _ = run_loop([tool_turn("read_file", {"path": "a.py"})] * 10, config=config)
    c.equal("the token budget stops the run", run.stop_reason, StopReason.BUDGET)
    c.check("the reason says which budget", "token" in run.error, run.error)
    c.check("it stops at the budget, not long after", run.total_tokens < 400, str(run.usage))


def check_cost_budget(c: Checks) -> None:
    config = AgentConfig(
        max_turns=50,
        max_cost_usd=0.001,
        pricing={DEFAULT_MODEL: ModelPricing(input_per_mtok=3.0, output_per_mtok=15.0)},
    )
    run, _, _ = run_loop([tool_turn("read_file", {"path": "a.py"})] * 10, config=config)
    c.equal("the cost budget stops the run", run.stop_reason, StopReason.BUDGET)
    c.check("the reason says which budget", "cost" in run.error, run.error)
    c.check("the run reports what it spent", run.cost_usd is not None and run.cost_usd > 0)


def check_usage_accounting(c: Checks) -> None:
    total = add_usage(zero_usage(), {"input_tokens": 10, "output_tokens": 5})
    total = add_usage(total, {"input_tokens": 1, "cache_read_input_tokens": 7})
    c.equal("input tokens accumulate", total["input_tokens"], 11)
    c.equal("cache reads accumulate", total["cache_read_input_tokens"], 7)
    c.equal("every kind of token counts toward the total", total_tokens(total), 23)

    run, _, _ = run_loop([tool_turn("read_file", {"path": "a"}), finish_turn()])
    c.equal("the run sums usage across turns", run.usage["input_tokens"], 200)


def check_pricing(c: Checks) -> None:
    rates = ModelPricing(input_per_mtok=3.0, output_per_mtok=15.0)
    c.equal(
        "cost is per million tokens",
        cost_usd({"input_tokens": 1_000_000, "output_tokens": 0}, rates),
        3.0,
    )
    c.equal(
        "input and output are priced separately",
        cost_usd({"input_tokens": 1_000_000, "output_tokens": 1_000_000}, rates),
        18.0,
    )
    c.equal(
        "cache reads fall back to the input rate when unpriced",
        cost_usd({"cache_read_input_tokens": 1_000_000}, rates),
        3.0,
    )
    # An unknown cost and a free call are different measurements.
    c.equal("an unpriced model reports no cost rather than zero", cost_usd(USAGE, None), None)


def check_config_guards(c: Checks) -> None:
    unpriced = AgentConfig(max_cost_usd=5.0)
    errors = validate_config(unpriced)
    c.check(
        "a cost budget without rates is rejected as unenforceable",
        any("pricing" in error for error in errors),
        str(errors),
    )
    priced = AgentConfig(
        max_cost_usd=5.0,
        pricing={DEFAULT_MODEL: ModelPricing(input_per_mtok=3.0, output_per_mtok=15.0)},
    )
    c.equal("the same budget is fine once rates exist", validate_config(priced), [])


def check_output_handling(c: Checks) -> None:
    c.equal("short output is untouched", truncate("hello", 100), "hello")
    long_text = "A" * 500 + "TAIL"
    cut = truncate(long_text, 100)
    c.check("truncation keeps the head", cut.startswith("A"))
    c.check("truncation keeps the tail, where a test verdict lives", cut.endswith("TAIL"))
    c.check("truncation says how much it dropped", "truncated" in cut)

    c.equal(
        "empty output is never sent as an empty tool_result",
        format_tool_output(ToolResult(tool="write_file", success=True, output="")),
        "(no output)",
    )
    c.check(
        "structured output is serialised",
        '"exit_code": 0'
        in format_tool_output(ToolResult(tool="run_tests", success=True, output={"exit_code": 0})),
    )
    c.equal(
        "a failure sends its error",
        format_tool_output(ToolResult(tool="read_file", success=False, error="boom")),
        "boom",
    )


def check_prompt(c: Checks) -> None:
    _, _, client = run_loop([finish_turn()])
    system = AgentLoop(sample_task(), FakeToolset(), client).system
    c.check("the system prompt names the test command", "pytest -q" in system)
    c.check("the task description is the first user message", client.seen_messages[0][0]["content"] == "Fix the thing.")


def check_refusal(c: Checks) -> None:
    """A declined request is not an agent that decided it was finished."""
    refused = ModelResponse(
        content=[],
        stop_reason="refusal",
        usage=dict(USAGE),
        stop_details={"type": "refusal", "category": "cyber", "explanation": "declined"},
    )
    run, _, _ = run_loop([refused, finish_turn()])
    c.equal("a refusal is its own stop reason", run.stop_reason, StopReason.REFUSAL)
    c.check("it is not read as the agent finishing", not run.stop_reason.is_agent_decision)
    c.check("it is not blamed on the harness", not run.stop_reason.is_infrastructure)
    c.check("the category is recorded", "cyber" in run.error)


def check_request_shape(c: Checks) -> None:
    """What actually goes on the wire, for the parameters the model rejects if
    they are wrong."""
    client = ModelClient(AgentConfig(), client=object())
    kwargs = client.request_kwargs([{"role": "user", "content": "hi"}], [], "sys")
    c.equal("adaptive thinking is requested", kwargs["thinking"], {"type": "adaptive"})
    c.equal("effort rides inside output_config", kwargs["output_config"], {"effort": "high"})
    c.check("the deprecated token budget is never sent", "budget_tokens" not in str(kwargs))

    off = ModelClient(AgentConfig(thinking="off", effort=""), client=object())
    bare = off.request_kwargs([], [], "")
    c.check("turning them off omits them entirely", "thinking" not in bare and "output_config" not in bare)

    c.equal(
        "a missing key falls through to the SDK's own credential chain",
        ModelClient._resolve_key(None, SecretBroker(lambda name: None)),
        None,
    )
    c.equal(
        "a brokered key is used when there is one",
        ModelClient._resolve_key(None, SecretBroker(lambda name: "sk-test")),
        "sk-test",
    )

    # Catches SDK drift without spending a request: a parameter the installed
    # SDK does not accept is a 400 at the worst possible moment otherwise.
    try:
        import anthropic
    except ImportError:
        c.check("the SDK is not installed, so its signature is unchecked", True)
        return
    import inspect

    accepted = set(
        inspect.signature(anthropic.Anthropic(api_key="placeholder").messages.create).parameters
    )
    c.equal(
        "every parameter sent is one the installed SDK accepts",
        sorted(set(kwargs) - accepted),
        [],
    )


def check_sandbox_gone(c: Checks) -> None:
    """A dead container must end the run, not be talked to for 39 more turns."""
    toolset = DyingToolset()
    run, _, client = run_loop(
        [tool_turn("run_tests", {"command": "pytest -q"}), finish_turn(), finish_turn()],
        toolset=toolset,
    )
    c.equal("a torn-down sandbox stops the run", run.stop_reason, StopReason.SANDBOX_GONE)
    c.equal("it stops on the turn it happened", run.turns, 1)
    c.check("the model is not asked again", len(client.seen_messages) == 1)
    c.check("the failed call is still answered", run.messages[-1]["role"] == "user")
    c.check("the reason says what broke", "torn down" in run.error)


class FakeStore:
    """Counts reads, for runs that must not touch the store at all, and serves
    one fixed checkpoint. Anything that really recovers is tested on a real
    CheckpointStore: a fake one once hid that rollback never fired."""

    def __init__(self, checkpoint: Optional[Checkpoint] = None):
        self.checkpoint = checkpoint
        self.calls = 0

    def latest(self, task_id: str) -> Optional[Checkpoint]:
        self.calls += 1
        return self.checkpoint


class ScriptedRunTask:
    """Stands in for run_task: returns each of `results` in turn, recording
    the `resume_from` it was called with each time -- what a test checks to
    confirm a rollback actually chained onto the checkpoint it was given,
    rather than quietly starting over."""

    def __init__(self, results: List[TaskRun]):
        self.results = list(results)
        self.calls: List[Optional[Checkpoint]] = []

    def __call__(
        self, task, task_dir, client=None, agent_config=None, repo=None,
        config=None, store=None, resume_from=None,
    ) -> TaskRun:
        self.calls.append(resume_from)
        return self.results.pop(0)


def _died(task: Task) -> TaskRun:
    return TaskRun(task_id=task.task_id, agent=AgentRun(task.task_id, "m", StopReason.SANDBOX_GONE))


def _finished(task: Task, summary: str = "fixed it") -> TaskRun:
    return TaskRun(
        task_id=task.task_id,
        agent=AgentRun(task.task_id, "m", StopReason.FINISHED, summary=summary),
    )


class FakeSandbox:
    """A container that is only a dict of files, for the real recorder to copy."""

    def __init__(self, files: dict):
        self.container_id = "abc123"
        self.files = dict(files)

    def collect_results(self, dest: str) -> Path:
        for name, text in self.files.items():
            path = Path(dest) / "repository" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return Path(dest)


class FileToolset(FakeToolset):
    """write_file edits the FakeSandbox; run_tests kills it, as a timeout would."""

    SPECS = FakeToolset.SPECS + [
        {"name": "write_file", "description": "", "input_schema": {"type": "object"}}
    ]

    def __init__(self, sandbox: FakeSandbox):
        super().__init__()
        self.sandbox = sandbox

    def call(self, tool_name, arguments=None) -> ToolResult:
        if tool_name == "write_file":
            self.sandbox.files[arguments["path"]] = arguments["content"]
        if tool_name == "run_tests":
            self.sandbox.container_id = None
            return ToolResult(tool=tool_name, success=False, error="command timed out after 5s: slow")
        return super().call(tool_name, arguments)


class RebuildingRunTask:
    """run_task without Docker: the real loop, recorder, store and patch replay.

    What run_task saves when a container dies is what a rollback has to cope
    with, so none of that part may be faked.
    """

    BASE = {"a.py": "original\n"}

    def __init__(self):
        self.resumed: List[Optional[Checkpoint]] = []
        self.sandboxes: List[FakeSandbox] = []

    def __call__(
        self, task, task_dir, client=None, agent_config=None, repo=None,
        config=None, store=None, resume_from=None,
    ) -> TaskRun:
        with tempfile.TemporaryDirectory() as workspace:
            base, tree = Path(workspace) / "base", Path(workspace) / "tree"
            for root in (base, tree):
                root.mkdir()
                for name, text in self.BASE.items():
                    (root / name).write_text(text, encoding="utf-8")
            if resume_from is not None and resume_from.patch_text:
                apply_patch(Patch.from_text(resume_from.patch_text), tree)
            sandbox = FakeSandbox(
                {path.name: path.read_text(encoding="utf-8") for path in tree.iterdir() if path.is_file()}
            )
            self.resumed.append(resume_from)
            self.sandboxes.append(sandbox)
            recorder = CheckpointRecorder(
                store, sandbox, base,
                parent_checkpoint_id=resume_from.checkpoint_id if resume_from else "",
                rollbacks=resume_from.rollbacks if resume_from else None,
            )
            agent = AgentLoop(
                task, FileToolset(sandbox), client, client.config, on_turn=recorder,
                resume_from=resume_from.resume_state() if resume_from else None,
            ).run()
            return TaskRun(
                task_id=task.task_id,
                agent=agent,
                rollbacks=list(resume_from.rollbacks) if resume_from else [],
            )


def write_turn(path: str, content: str) -> ModelResponse:
    return tool_turn("write_file", {"path": path, "content": content}, f"tu_{path}")


def fatal_turn() -> ModelResponse:
    return tool_turn("run_tests", {"command": "slow"}, "tu_slow")


def roll_back(script: list, max_rollbacks: int = 5, client=None, store=None, resume_from=None):
    store = store or CheckpointStore(Path(tempfile.mkdtemp(prefix="agent-selftest-")))
    client = client or ScriptedClient(script, AgentConfig(pricing={DEFAULT_MODEL: ModelPricing(1.0, 1.0)}))
    runner = RebuildingRunTask()
    run = run_task_with_rollback(
        sample_task(), Path("."), client=client, max_rollbacks=max_rollbacks,
        store=store, resume_from=resume_from, run_fn=runner,
    )
    return run, runner, store, client


def check_rollback_recovers(c: Checks) -> None:
    """The core claim: a container that dies mid-run is rebuilt from the last
    good checkpoint and keeps going, without the caller doing anything about it."""
    run, runner, store, client = roll_back(
        [write_turn("a.py", "fixed\n"), fatal_turn(), write_turn("b.py", "new\n"), finish_turn()]
    )
    c.equal("the run finishes after losing its container", run.agent.stop_reason, StopReason.FINISHED)
    c.equal("in one rebuild", len(runner.resumed), 2)
    c.equal(
        "with the work from before the loss still there",
        runner.sandboxes[1].files,
        {"a.py": "fixed\n", "b.py": "new\n"},
    )

    resumed = client.seen_messages[2]
    notes = [block["text"] for block in resumed[-1]["content"] if block["type"] == "text"]
    c.equal("the conversation goes back to before the lost turn", len(resumed), 3)
    c.check(
        "and the agent is told which call was lost",
        len(notes) == 1 and "run_tests" in notes[0] and "timed out after 5s: slow" in notes[0],
        str(notes),
    )
    c.equal("tool results still come first", resumed[-1]["content"][0]["type"], "tool_result")

    c.equal("the lost turn still counts as a turn", run.agent.turns, 4)
    c.equal("and its tokens are still paid for", run.agent.total_tokens, 4 * 150)
    c.check("and priced", abs(run.cost_usd - 600 / 1_000_000) < 1e-12, str(run.cost_usd))
    c.equal(
        "calls that were undone are not in the history",
        [call["tool"] for call in run.agent.tool_calls],
        ["write_file", "write_file"],
    )
    step = run.rollbacks[0]
    c.equal(
        "the rollback is on the record",
        (len(run.rollbacks), step["from_turn"], step["to_turn"], step["tool"]),
        (1, 2, 1, "run_tests"),
    )
    c.equal("and reaches the grade", run.agent_record()["rollbacks"], run.rollbacks)
    c.equal("and the checkpoint on disk", store.latest(run.task_id).rollbacks, run.rollbacks)


def check_rollback_on_the_first_turn(c: Checks) -> None:
    run, runner, _, client = roll_back([fatal_turn(), finish_turn()])
    c.equal("losing the very first turn is recovered too", run.agent.stop_reason, StopReason.FINISHED)
    text = " ".join(block["text"] for block in client.seen_messages[1][0]["content"])
    c.check(
        "the task is still there, beside the note",
        sample_task().description in text and "container was lost" in text,
        text,
    )


def check_rollback_gives_up_at_the_limit(c: Checks) -> None:
    """A sandbox that never recovers is reported honestly, not retried forever."""
    run, runner, _, _ = roll_back([fatal_turn() for _ in range(9)], max_rollbacks=2)
    c.equal("the last dead attempt is returned rather than raised", run.agent.stop_reason, StopReason.SANDBOX_GONE)
    c.equal("exactly the first attempt plus the rollback budget, no more", len(runner.resumed), 3)
    c.equal("every rollback is recorded", len(run.rollbacks), 2)
    c.equal("and every lost turn counted", run.agent.total_tokens, 3 * 150)

    _, runner, _, _ = roll_back([fatal_turn()], max_rollbacks=0)
    c.equal("a budget of zero turns it off", len(runner.resumed), 1)


def check_rollback_needs_a_good_checkpoint(c: Checks) -> None:
    """Nothing safe on disk ends the attempt -- it must never mean silently
    starting over, or picking up some other run's work."""
    task = sample_task()
    store = CheckpointStore(Path(tempfile.mkdtemp(prefix="agent-selftest-")))
    attempts = ScriptedRunTask([_died(task), _finished(task)])  # would recover, if given the chance
    run_task_with_rollback(task, Path("."), store=store, run_fn=attempts)
    c.equal("an empty store: only the first attempt is made", len(attempts.calls), 1)

    store.save(Checkpoint(task_id=task.task_id, step=3, messages=[{"role": "user", "content": "x"}]))
    store.save(Checkpoint(task_id=task.task_id, step=1, patch_error="the diff could not be taken"))
    attempts = ScriptedRunTask([_died(task), _finished(task)])
    run_task_with_rollback(task, Path("."), store=store, run_fn=attempts)
    c.equal("a good checkpoint from an unrelated run is not used", len(attempts.calls), 1)


def check_rollback_counts_retries_once(c: Checks) -> None:
    """The same client carries on after a rollback, with its log still full."""
    client = ScriptedClient([write_turn("a.py", "x\n"), fatal_turn(), finish_turn()])
    client.retry_log = RetryLog([RetryAttempt("messages.create", 1, "rate_limit", "429", 2.0)])
    run, _, _, _ = roll_back([], client=client)
    c.equal("one retry is still one after a rollback", len(run.agent.retries), 1)


def check_rollback_survives_a_crash(c: Checks) -> None:
    """Killed after the container was lost, while the new one was being built."""

    class KilledOnRebuild(RebuildingRunTask):
        def __call__(self, *args, **kwargs):
            if self.resumed:
                raise KeyboardInterrupt
            return super().__call__(*args, **kwargs)

    store = CheckpointStore(Path(tempfile.mkdtemp(prefix="agent-selftest-")))
    try:
        run_task_with_rollback(
            sample_task(), Path("."), store=store, run_fn=KilledOnRebuild(),
            client=ScriptedClient([write_turn("a.py", "fixed\n"), fatal_turn()]),
        )
        c.check("the kill happened", False)
    except KeyboardInterrupt:
        pass
    saved = store.latest(sample_task().task_id)
    c.equal("the latest checkpoint can be resumed", saved.resumable, "")
    run, runner, _, _ = roll_back([finish_turn()], store=store, resume_from=saved)
    c.equal("with the files", runner.sandboxes[0].files, {"a.py": "fixed\n"})
    c.equal("and the rollback still on the record", len(run.rollbacks), 1)


def check_rollback_ignores_other_stop_reasons(c: Checks) -> None:
    """Only SANDBOX_GONE is ours to retry. Every other stop reason -- the agent
    deciding, a limit, a refusal -- is returned exactly as-is, unjudged."""
    task = sample_task()
    for reason in StopReason:
        if reason == StopReason.SANDBOX_GONE:
            continue
        result = TaskRun(task_id=task.task_id, agent=AgentRun(task.task_id, "m", reason))
        attempts = ScriptedRunTask([result])
        store = FakeStore(Checkpoint(task_id=task.task_id))

        run = run_task_with_rollback(
            task, Path("."), max_rollbacks=5, store=store, run_fn=attempts
        )

        c.equal(f"{reason.value} is returned untouched", run.agent.stop_reason, reason)
        c.equal(f"{reason.value} never checks the checkpoint store", store.calls, 0)
        c.equal(f"{reason.value} makes exactly one attempt", len(attempts.calls), 1)


def check_rollback_needs_no_store(c: Checks) -> None:
    """Without checkpointing there is nothing to roll back to: one attempt,
    same as calling run_task directly."""
    task = sample_task()
    attempts = ScriptedRunTask([_died(task)])

    run = run_task_with_rollback(
        task, Path("."), max_rollbacks=5, store=None, run_fn=attempts
    )

    c.equal("no store means no retry, even for a dead sandbox", run.agent.stop_reason, StopReason.SANDBOX_GONE)
    c.equal("exactly one attempt is made", len(attempts.calls), 1)


def check_rollback_handles_missing_agent(c: Checks) -> None:
    """A failure before the agent ever started (bad repo, broken setup) has no
    SANDBOX_GONE stop reason to react to, and must not crash on the missing
    `.agent` while checking for one."""
    task = sample_task()
    broken = TaskRun(task_id=task.task_id, infrastructure_error="setup step failed")
    attempts = ScriptedRunTask([broken])
    store = FakeStore(Checkpoint(task_id=task.task_id))

    run = run_task_with_rollback(
        task, Path("."), max_rollbacks=5, store=store, run_fn=attempts
    )

    c.check("a run with no agent at all is returned as-is", run.agent is None)
    c.equal("only the first attempt is made", len(attempts.calls), 1)


LADDER = ["weak", "middle", "strong"]


def ladder_config(**overrides) -> AgentConfig:
    """Three models whose rates differ by 10x, so tokens priced at the wrong
    model's rates give a visibly wrong number."""
    settings = {
        "model": "weak",
        "escalation": EscalationPolicy(ladder=list(LADDER)),
        # Off, so that a run with nowhere left to climb ends there. The restart
        # checks turn it back on.
        "restart": RestartPolicy(enabled=False),
        "pricing": {
            "weak": ModelPricing(1.0, 1.0),
            "middle": ModelPricing(10.0, 10.0),
            "strong": ModelPricing(100.0, 100.0),
        },
    }
    return AgentConfig(**{**settings, **overrides})


def stuck_script() -> list:
    """The same failing call until Strategy B stops the run: five turns."""
    return [tool_turn("run_tests", {"command": "pytest -q"}, f"tu_{i}") for i in range(5)]


class LoopRunTask:
    """run_task without the container: the real AgentLoop and a real checkpoint
    store. A fake store would let a handoff pass here that could never be read
    back from disk."""

    def __init__(self, verdicts=()):
        self.configs: List[AgentConfig] = []
        self.clients: list = []
        self.grading: List[bool] = []
        self.verifying: List[bool] = []
        #: What the public tests say each time an agent finishes. Passing, once
        #: these run out.
        self.verdicts: List[Verification] = list(verdicts)

    def __call__(
        self, task, task_dir, client=None, agent_config=None, repo=None,
        config=None, store=None, resume_from=None,
    ) -> TaskRun:
        self.configs.append(agent_config)
        self.clients.append(client)
        self.grading.append(config.grade)
        self.verifying.append(config.verify)

        def save(snapshot: Snapshot) -> None:
            if store is None:
                return
            store.save(
                Checkpoint(
                    task_id=task.task_id,
                    step=snapshot.step,
                    status=snapshot.status,
                    model=snapshot.model,
                    messages=snapshot.messages,
                    tool_calls=snapshot.tool_calls,
                    usage=snapshot.usage,
                    cost_usd=snapshot.cost_usd,
                    interventions=snapshot.interventions,
                    escalations=resume_from.escalations if resume_from else [],
                    repairs=resume_from.repairs if resume_from else [],
                    restarts=resume_from.restarts if resume_from else [],
                    patch_text="the files so far",
                )
            )

        toolset = FakeToolset(
            {"run_tests": ToolResult(tool="run_tests", success=False, error="1 failed")}
        )
        agent = AgentLoop(
            task, toolset, client, agent_config, on_turn=save,
            resume_from=resume_from.resume_state() if resume_from else None,
        ).run()
        verification = None
        if config.verify and agent.stop_reason.is_agent_decision:
            verification = self.verdicts.pop(0) if self.verdicts else Verification(True)
        return TaskRun(
            task_id=task.task_id,
            model=agent_config.model,
            agent=agent,
            repairs=list(resume_from.repairs) if resume_from else [],
            restarts=list(resume_from.restarts) if resume_from else [],
            verification=verification,
            resumed_from=resume_from.checkpoint_id if resume_from else "",
            escalations=list(resume_from.escalations) if resume_from else [],
        )


def escalate(
    scripts: dict, config=None, resume_from=None, store=None, run_config=None, verdicts=()
):
    """Run the recovery loop with one script per model."""
    config = config or ladder_config()
    store = store or CheckpointStore(Path(tempfile.mkdtemp(prefix="agent-selftest-")))
    runner = LoopRunTask(verdicts)
    run = run_task_with_recovery(
        sample_task(),
        Path("."),
        client=ScriptedClient(scripts.get(config.model, []), config),
        agent_config=config,
        config=run_config,
        store=store,
        resume_from=resume_from,
        run_fn=runner,
        client_factory=lambda active: ScriptedClient(scripts[active.model], active),
    )
    return run, runner, store


def check_escalation_hands_over(c: Checks) -> None:
    """The core claim: a stuck model is replaced by the next one up, which gets
    the files and a summary but not the conversation."""
    config = ladder_config()
    run, runner, store = escalate({"weak": stuck_script(), "middle": [finish_turn()]}, config)

    c.equal("the stronger model finishes the task", run.agent.stop_reason, StopReason.FINISHED)
    c.equal("models are tried in ladder order", [cfg.model for cfg in runner.configs], ["weak", "middle"])
    c.equal("the run is attributed to the model that ended it", run.model, "middle")
    c.equal("the caller's config is not changed", config.model, "weak")
    c.check("the new model gets its own client", runner.clients[1].config.model == "middle")

    seen = runner.clients[1].seen_messages[0]
    text = " ".join(block["text"] for block in seen[0]["content"])
    c.equal("it starts a new conversation", len(seen), 1)
    c.check("which contains the task", sample_task().description in text)
    c.check("and what the first model tried", "failing 5" in text and "1 failed" in text, text)

    step = run.escalations[0]
    c.equal(
        "the handoff is on the record",
        (len(run.escalations), step["from_model"], step["to_model"], step["reason"], step["at_turn"]),
        (1, "weak", "middle", "agent_loop", 5),
    )
    c.equal("turns count across the whole attempt", run.agent.turns, 6)
    c.equal("so does the tool history", len(run.agent.tool_calls), 5)
    c.equal("the files carry over", store.latest(run.task_id).patch_text, "the files so far")


def check_escalation_accounting(c: Checks) -> None:
    """Five weak turns at 150 tokens and $1/Mtok, one middle turn at $10/Mtok."""
    run, _, _ = escalate({"weak": stuck_script(), "middle": [finish_turn()]})
    expected = (750 * 1.0 + 150 * 10.0) / 1_000_000

    c.equal("tokens cover both models", total_tokens(run.usage), 900)
    c.check(
        "each model's tokens are priced at its own rates",
        abs(run.cost_usd - expected) < 1e-12,
        f"{run.cost_usd} != {expected}",
    )
    record = run.agent_record()
    c.equal("the grade carries the total cost", record["cost_usd"], run.cost_usd)
    c.equal("and the total tokens", record["total_tokens"], 900)
    c.equal("and the handoff", record["escalations"], run.escalations)

    config = ladder_config()
    del config.pricing["weak"]
    unpriced, _, _ = escalate({"weak": stuck_script(), "middle": [finish_turn()]}, config)
    c.equal("one unpriced model makes the total unknown, not smaller", unpriced.cost_usd, None)


def check_escalation_climbs_and_stops(c: Checks) -> None:
    run, runner, _ = escalate({model: stuck_script() for model in LADDER})
    c.equal("a run that stays stuck climbs the whole ladder", [cfg.model for cfg in runner.configs], LADDER)
    c.equal("then is reported as stuck", run.agent.stop_reason, StopReason.AGENT_LOOP)
    c.equal("with every handoff recorded", len(run.escalations), 2)
    c.equal("and every token counted once", total_tokens(run.usage), 15 * 150)


def check_escalation_not_triggered(c: Checks) -> None:
    def models(config=None, script=None):
        run, runner, _ = escalate(
            {"weak": script or stuck_script(), "strong": stuck_script(), "elsewhere": stuck_script()},
            config,
        )
        return run.agent.stop_reason, len(runner.configs)

    stuck = (StopReason.AGENT_LOOP, 1)
    off = ladder_config(escalation=EscalationPolicy(enabled=False, ladder=list(LADDER)))
    c.equal("disabled: a stuck run stays stuck", models(off), stuck)
    c.equal("already at the top: nowhere to go", models(ladder_config(model="strong")), stuck)
    c.equal("a model not on the ladder never escalates", models(ladder_config(model="elsewhere")), stuck)
    c.equal("no turns left: stays reported as stuck", models(ladder_config(max_turns=5)), stuck)
    c.equal("no tokens left: stays reported as stuck", models(ladder_config(max_total_tokens=750)), stuck)
    c.equal("no money left: stays reported as stuck", models(ladder_config(max_cost_usd=0.00075)), stuck)
    c.equal(
        "an API failure is not a reason to escalate",
        models(script=[ModelError("503")]),
        (StopReason.MODEL_ERROR, 1),
    )

    runner = LoopRunTask()
    run = run_task_with_recovery(
        sample_task(), Path("."), client=ScriptedClient(stuck_script(), ladder_config()), run_fn=runner
    )
    c.equal("no store: one attempt", (run.agent.stop_reason, len(runner.configs)), stuck)

    task = sample_task()
    for reason in StopReason:
        if reason in (StopReason.AGENT_LOOP, StopReason.SANDBOX_GONE):
            continue
        attempts = ScriptedRunTask([TaskRun(task.task_id, agent=AgentRun(task.task_id, "weak", reason))])
        run_task_with_recovery(
            task, Path("."), agent_config=ladder_config(), store=FakeStore(), run_fn=attempts
        )
        c.equal(f"{reason.value} does not escalate", len(attempts.calls), 1)

    uncaptured = FakeStore(Checkpoint(task_id=task.task_id, patch_error="the diff could not be taken"))
    attempts = ScriptedRunTask(
        [TaskRun(task.task_id, agent=AgentRun(task.task_id, "weak", StopReason.AGENT_LOOP))]
    )
    run_task_with_recovery(
        task, Path("."), agent_config=ladder_config(), store=uncaptured, run_fn=attempts
    )
    c.equal("files that were never captured are not handed over", len(attempts.calls), 1)


def check_escalation_budget(c: Checks) -> None:
    """The limits bound the attempt, so a handoff must not refill them."""
    config = ladder_config(max_total_tokens=1000, max_cost_usd=1.0)
    _, runner, _ = escalate({"weak": stuck_script(), "middle": [finish_turn()]}, config)
    c.equal("the stronger model gets the tokens that are left", runner.configs[1].max_total_tokens, 250)
    c.check(
        "and the money that is left",
        abs(runner.configs[1].max_cost_usd - (1.0 - 0.00075)) < 1e-12,
        str(runner.configs[1].max_cost_usd),
    )

    del config.pricing["strong"]
    c.check(
        "a cost budget needs rates for every model it could reach",
        any("strong" in error for error in validate_config(config)),
    )
    config.escalation = EscalationPolicy(enabled=False, ladder=list(LADDER))
    c.equal("unless escalation is off", validate_config(config), [])


def check_escalation_survives_a_crash(c: Checks) -> None:
    """Killed right after the handoff, before the stronger model's first turn."""

    class Killed(Exception):
        pass

    store = CheckpointStore(Path(tempfile.mkdtemp(prefix="agent-selftest-")))
    config = ladder_config(max_total_tokens=1000)

    def die(active):
        raise Killed

    try:
        run_task_with_recovery(
            sample_task(), Path("."), client=ScriptedClient(stuck_script(), config),
            agent_config=config, store=store, run_fn=LoopRunTask(), client_factory=die,
        )
        c.check("the kill happened", False)
    except Killed:
        pass

    saved = store.latest(sample_task().task_id)
    c.equal("the handoff is already on disk", (saved.model, saved.status), ("middle", IN_PROGRESS))
    c.equal("and can be resumed", saved.resumable, "")

    run, runner, _ = escalate({"middle": [finish_turn()]}, config, resume_from=saved, store=store)
    c.equal(
        "it resumes on the stronger model, whatever the config names",
        [cfg.model for cfg in runner.configs],
        ["middle"],
    )
    c.equal("with the budget that was left", runner.configs[0].max_total_tokens, 250)
    c.equal("and the first model's tokens still counted", total_tokens(run.usage), 900)


def check_escalation_grades_once(c: Checks) -> None:
    _, runner, _ = escalate(
        {model: stuck_script() for model in LADDER}, run_config=RunConfig(grade=True)
    )
    c.equal("no stretch is graded on its own", runner.grading, [False] * 3)


def broken_tests() -> Verification:
    return Verification(
        False, "public_tests", "pytest -q", "1 failed",
        [{"test": "tests/test_a.py::test_it", "message": "assert 1 == 2", "location": "tests/test_a.py:9"}],
    )


def check_repair_sends_the_agent_back(c: Checks) -> None:
    """The agent says it is done, is shown what it broke, and fixes it."""
    run, runner, store = escalate(
        {"weak": [finish_turn("first"), write_turn("a.py", "fixed"), finish_turn("second")]},
        verdicts=[broken_tests()],
    )
    c.equal("it finishes again", (run.agent.stop_reason, run.agent.summary), (StopReason.FINISHED, "second"))
    c.check("and this time the check passes", run.verification.passed)
    c.equal("on the same model", [cfg.model for cfg in runner.configs], ["weak", "weak"])

    seen = runner.clients[0].seen_messages[1]
    blocks = seen[-1]["content"]
    c.equal("the conversation continues", [message["role"] for message in seen], ["user", "assistant", "user"])
    c.equal("with its finish call answered first", blocks[0]["type"], "tool_result")
    c.check(
        "then the failing test and why it fails",
        "tests/test_a.py::test_it" in blocks[-1]["text"] and "assert 1 == 2" in blocks[-1]["text"],
        str(blocks),
    )

    step = run.repairs[0]
    c.equal("the repair is on the record", (len(run.repairs), step["at_turn"], step["command"]), (1, 1, "pytest -q"))
    c.equal("turns count across the whole attempt", run.agent.turns, 3)
    c.equal("and so do tokens", total_tokens(run.usage), 450)
    record = run.agent_record()
    c.equal("the grade carries both", (record["repairs"], record["verification"]["passed"]), (run.repairs, True))
    c.equal("and so does the checkpoint", store.latest(run.task_id).repairs, run.repairs)

    spoke, runner, _ = escalate({"weak": [text_turn("all done"), finish_turn()]}, verdicts=[broken_tests()])
    seen = runner.clients[0].seen_messages[1]
    c.equal(
        "an agent that just stopped talking is sent back too",
        ([message["role"] for message in seen], spoke.agent.stop_reason),
        (["user", "assistant", "user"], StopReason.FINISHED),
    )


def check_repair_limits(c: Checks) -> None:
    def attempts(verdicts=None, script=None, **overrides):
        run, runner, _ = escalate(
            {"weak": script or [finish_turn()] * 9},
            ladder_config(**overrides),
            verdicts=verdicts or [broken_tests()] * 9,
        )
        return len(runner.configs), run

    count, run = attempts()
    c.equal("an agent that cannot fix it is sent back twice", (count, len(run.repairs)), (3, 2))
    c.equal("then its answer stands", run.agent.stop_reason, StopReason.FINISHED)
    c.check("with the failed check on the record", run.verification is not None and not run.verification.passed)

    c.equal("max_repairs 0 only reports", attempts(repair=RepairPolicy(max_repairs=0))[0], 1)
    c.equal("no turns left: not sent back", attempts(max_turns=1)[0], 1)
    c.equal("no tokens left: not sent back", attempts(max_total_tokens=150)[0], 1)
    c.equal("work that passes is not sent back", attempts([Verification(True)])[0], 1)
    c.equal(
        "nor is work whose setup broke: a new container could not be built",
        attempts([Verification(False, "setup", "pip install -e .", "boom")])[0],
        1,
    )
    c.equal("an agent that was stopped is never checked", attempts(script=[ModelError("503")])[1].verification, None)

    _, runner, _ = escalate({"weak": [finish_turn()]}, ladder_config(repair=RepairPolicy(enabled=False)))
    c.equal("disabled: nothing is even run", runner.verifying, [False])

    runner = LoopRunTask([broken_tests()])
    run_task_with_recovery(
        sample_task(), Path("."), client=ScriptedClient([finish_turn()], ladder_config()), run_fn=runner
    )
    c.equal("no store: one attempt", (len(runner.configs), runner.verifying), (1, [False]))

    c.check(
        "a bad limit is a config error",
        any("max_repairs" in error for error in validate_config(ladder_config(repair=RepairPolicy(max_repairs=-1)))),
    )


def check_repair_survives_a_crash(c: Checks) -> None:
    """Killed after being sent back, before its next turn."""
    store = CheckpointStore(Path(tempfile.mkdtemp(prefix="agent-selftest-")))
    runner = LoopRunTask([broken_tests()] * 9)

    def die_on_the_second(*args, **kwargs):
        if runner.configs:
            raise KeyboardInterrupt
        return runner(*args, **kwargs)

    try:
        run_task_with_recovery(
            sample_task(), Path("."), client=ScriptedClient([finish_turn()], ladder_config()),
            agent_config=ladder_config(), store=store, run_fn=die_on_the_second,
        )
        c.check("the kill happened", False)
    except KeyboardInterrupt:
        pass

    saved = store.latest(sample_task().task_id)
    c.equal("the repair is on disk and can be resumed", (len(saved.repairs), saved.resumable), (1, ""))
    run, runner, _ = escalate(
        {"weak": [finish_turn()] * 9}, resume_from=saved, store=store, verdicts=[broken_tests()] * 9
    )
    c.equal("the resumed run gets only the repairs that were left", (len(runner.configs), len(run.repairs)), (2, 2))


def cut_off_turn() -> ModelResponse:
    return replace(write_turn("a.py", "half a fi"), stop_reason="max_tokens")


def restart_config(**overrides) -> AgentConfig:
    """At the top of the ladder, so a stuck run has nowhere to go but here."""
    return ladder_config(**{"model": "strong", "restart": RestartPolicy(), **overrides})


def check_restart_starts_over(c: Checks) -> None:
    run, runner, store = escalate({"strong": stuck_script() + [finish_turn()]}, restart_config())
    c.equal("a stuck agent with nowhere to climb starts over and finishes", run.agent.stop_reason, StopReason.FINISHED)
    c.equal("on the same model", [cfg.model for cfg in runner.configs], ["strong", "strong"])

    seen = runner.clients[0].seen_messages[5]
    text = " ".join(block["text"] for block in seen[0]["content"])
    c.equal("in a new conversation", len(seen), 1)
    c.check("with the task and what went wrong", sample_task().description in text and "failing 5" in text, text)

    step = run.restarts[0]
    c.equal(
        "the restart is on the record",
        (len(run.restarts), step["reason"], step["model"], step["at_turn"]),
        (1, "agent_loop", "strong", 5),
    )
    c.equal("and on the grade", run.agent_record()["restarts"], run.restarts)
    saved = store.latest(run.task_id)
    c.equal("and the checkpoint, with the files", (saved.restarts, saved.patch_text), (run.restarts, "the files so far"))
    c.equal("turns keep counting", run.agent.turns, 6)
    c.equal("so do tokens", total_tokens(run.usage), 900)
    c.check("and cost", abs(run.cost_usd - 900 * 100.0 / 1_000_000) < 1e-12, str(run.cost_usd))

    run, runner, _ = escalate({"strong": [cut_off_turn(), finish_turn()]}, restart_config())
    c.equal(
        "a cut-off reply starts over too",
        (run.agent.stop_reason, [step["reason"] for step in run.restarts]),
        (StopReason.FINISHED, ["max_output_tokens"]),
    )
    c.equal("without the half-written call", len(runner.clients[0].seen_messages[1]), 1)


def check_restart_comes_last(c: Checks) -> None:
    run, runner, _ = escalate(
        {model: stuck_script() for model in LADDER}, restart_config(model="weak")
    )
    c.equal(
        "a stuck run climbs the whole ladder before it starts over",
        [cfg.model for cfg in runner.configs],
        ["weak", "middle", "strong", "strong"],
    )
    c.equal("and every model's tokens are counted once", total_tokens(run.usage), 20 * 150)

    run, runner, _ = escalate(
        {"strong": [finish_turn()] * 4}, restart_config(), verdicts=[broken_tests()] * 3
    )
    c.equal("failing work is repaired twice before it starts over", (len(run.repairs), len(run.restarts)), (2, 1))
    c.equal("for that reason", run.restarts[0]["reason"], "failed_checks")
    c.check("and the last check passes", run.verification.passed)
    seen = runner.clients[0].seen_messages[3]
    c.check(
        "the new agent is told which test still fails",
        len(seen) == 1 and "tests/test_a.py::test_it" in seen[0]["content"][-1]["text"],
        str(seen),
    )


def check_restart_limits(c: Checks) -> None:
    def stretches(script=None, verdicts=(), **overrides):
        run, runner, _ = escalate(
            {"strong": script or stuck_script() * 4}, restart_config(**overrides), verdicts=verdicts
        )
        return run.agent.stop_reason, len(runner.configs)

    stuck = StopReason.AGENT_LOOP
    c.equal("it happens once, then the run is reported as stuck", stretches(), (stuck, 2))
    c.equal("the limit is configurable", stretches(restart=RestartPolicy(max_restarts=3)), (stuck, 4))
    c.equal("disabled: the run ends there", stretches(restart=RestartPolicy(enabled=False)), (stuck, 1))
    c.equal("no turns left: it ends there", stretches(max_turns=5), (stuck, 1))
    c.equal("no tokens left: it ends there", stretches(max_total_tokens=750), (stuck, 1))
    c.equal("the turn limit still covers the whole attempt", stretches(max_turns=7), (StopReason.MAX_TURNS, 2))
    c.equal("good work is not started over", stretches([finish_turn()]), (StopReason.FINISHED, 1))
    c.equal("an API failure is not a reason to", stretches([ModelError("503")]), (StopReason.MODEL_ERROR, 1))
    c.equal(
        "nor is a broken setup: a new container could not be built",
        stretches([finish_turn()], [Verification(False, "setup", "pip install -e .", "boom")]),
        (StopReason.FINISHED, 1),
    )
    c.equal(
        "with checking off, finished work is never questioned",
        stretches([finish_turn()], [broken_tests()], repair=RepairPolicy(enabled=False)),
        (StopReason.FINISHED, 1),
    )
    c.check(
        "a bad limit is a config error",
        any("max_restarts" in e for e in validate_config(restart_config(restart=RestartPolicy(max_restarts=-1)))),
    )


def check_restart_survives_a_crash(c: Checks) -> None:
    """Killed after the decision, before the new agent's first turn."""
    store = CheckpointStore(Path(tempfile.mkdtemp(prefix="agent-selftest-")))
    runner = LoopRunTask()

    def die_on_the_second(*args, **kwargs):
        if runner.configs:
            raise KeyboardInterrupt
        return runner(*args, **kwargs)

    try:
        run_task_with_recovery(
            sample_task(), Path("."), client=ScriptedClient(stuck_script(), restart_config()),
            agent_config=restart_config(), store=store, run_fn=die_on_the_second,
        )
        c.check("the kill happened", False)
    except KeyboardInterrupt:
        pass

    saved = store.latest(sample_task().task_id)
    c.equal("the restart is on disk and can be resumed", (len(saved.restarts), saved.resumable), (1, ""))
    run, runner, _ = escalate(
        {"strong": stuck_script() * 3}, restart_config(), resume_from=saved, store=store
    )
    c.equal("a resumed run does not get a second one", (len(runner.configs), len(run.restarts)), (1, 1))


class CommandSandbox:
    """Answers run_command from a table; anything not in it succeeds."""

    def __init__(self, results: dict):
        self.results = results
        self.commands: List[str] = []

    def run_command(self, command, timeout=None) -> SandboxResult:
        self.commands.append(command)
        exit_code, output, timed_out = self.results.get(command, (0, "", False))
        return SandboxResult(exit_code, output, "", exit_code == 0, 1.0, timed_out)


def check_verification(c: Checks) -> None:
    task = replace(
        sample_task(), setup=["install"], build="build",
        hidden_tests="SECRET hidden", regression_tests="SECRET regression",
    )

    def check(**results):
        sandbox = CommandSandbox({{"tests": task.public_tests}.get(k, k): v for k, v in results.items()})
        return verify(sandbox, task, 900.0), sandbox.commands

    passed, commands = check()
    c.check("a clean run passes", passed.passed)
    c.equal("only checks the agent could run are used", commands, ["install", "build", task.public_tests])

    failed, _ = check(tests=(1, PYTEST_FAILURES, False))
    c.equal("failing tests are named", (failed.passed, len(failed.failures)), (False, 5))
    c.check("and can be repaired", failed.repairable)

    empty, _ = check(tests=(5, "no tests ran in 0.01s", False))
    c.check("deleting the tests is not passing them", not empty.passed and "matched no tests" in empty.detail)
    hung, _ = check(tests=(-1, "", True))
    c.check("a hang is a failure, and says so", not hung.passed and "did not finish" in hung.detail)
    built, commands = check(build=(1, "ImportError: no", False))
    c.equal("a broken build stops there", (built.stage, commands), ("build", ["install", "build"]))
    c.check("with its output", "ImportError: no" in built.detail)
    c.check("a broken setup cannot be repaired", not check(install=(1, "", False))[0].repairable)


def check_haiku_request(c: Checks) -> None:
    """Haiku 4.5 answers a 400 to either field, and it starts the ladder."""
    for model in ("claude-haiku-4-5", "claude-haiku-4-5-20251001"):
        kwargs = ModelClient(AgentConfig(model=model), client=object()).request_kwargs([], [], "")
        c.check(
            f"{model} is not sent fields it rejects",
            "thinking" not in kwargs and "output_config" not in kwargs,
            str(kwargs),
        )
    kwargs = ModelClient(AgentConfig(model="claude-haiku-5-5"), client=object()).request_kwargs([], [], "")
    c.check("a later Haiku still gets both", "thinking" in kwargs and "output_config" in kwargs)


def check_stop_reason_attribution(c: Checks) -> None:
    """Principle 5 lives or dies on this split, so state it as a test."""
    agent = {reason for reason in StopReason if reason.is_agent_decision}
    infra = {reason for reason in StopReason if reason.is_infrastructure}
    c.equal(
        "the agent's own decisions are exactly finish + implicit finish",
        agent,
        {StopReason.FINISHED, StopReason.FINISHED_IMPLICIT},
    )
    c.equal(
        "infrastructure failures are exactly the model error and the dead sandbox",
        infra,
        {StopReason.MODEL_ERROR, StopReason.SANDBOX_GONE},
    )
    c.check("nothing is counted as both", not (agent & infra))
    c.check(
        "hitting a limit we chose is a result, not a breakage",
        not StopReason.MAX_TURNS.is_infrastructure
        and not StopReason.BUDGET.is_infrastructure,
    )


def check_agent_record(c: Checks) -> None:
    """What the grader will record about who attempted the task."""
    run, _, _ = run_loop([tool_turn("read_file", {"path": "a.py"}), finish_turn("fixed it")])
    record = TaskRun(task_id="t", model=run.model, agent=run).agent_record()
    c.equal("the record names the model", record["model"], run.model)
    c.equal("it carries the stop reason", record["stop_reason"], "finished")
    c.check("it separates a decision from a limit", record["agent_decided_to_stop"] is True)
    c.equal("it counts real tool calls only", record["tool_calls"], 1)
    c.equal("it reports unknown cost as unknown", record["cost_usd"], None)
    c.check("an empty run still produces a record", "model" in TaskRun(task_id="t").agent_record())


def check_run_infrastructure(c: Checks) -> None:
    """A broken harness must come back as a record, not an exception: a crash
    here would be indistinguishable from an agent that failed the task."""
    run = run_task(
        sample_task(),
        Path("/nonexistent-task-dir"),
        client=ScriptedClient([finish_turn()]),
        repo=Path("/nonexistent-repo"),
        config=RunConfig(quiet=True),
    )
    c.check("a missing repository does not raise", isinstance(run, TaskRun))
    c.check("it is recorded as infrastructure", bool(run.infrastructure_error))
    c.check("no agent result is invented", run.agent is None)
    c.check("the attempt is not counted as fair", not run.ok)
    c.check("it is still serialisable", isinstance(run.to_dict(), dict))


def check_snapshots(c: Checks) -> None:
    """What the loop offers up for persisting, and when."""
    seen: List[Snapshot] = []
    run, _, _ = run_loop(
        [tool_turn("read_file", {"path": "a.py"}), finish_turn("fixed it")],
        on_turn=seen.append,
    )
    c.equal("a snapshot is taken before the first turn", seen[0].step, 0)
    c.equal("the first one is not yet an ending", seen[0].status, IN_PROGRESS)
    c.equal("one per turn boundary, plus the terminal one", [s.step for s in seen], [0, 1, 2])
    c.equal("the last one carries the stop reason", seen[-1].status, StopReason.FINISHED.value)
    c.check("the last one is marked terminal", seen[-1].is_terminal)
    c.check("only the last one is", not any(s.is_terminal for s in seen[:-1]))
    c.equal("it carries the summary the run ended with", seen[-1].summary, "fixed it")
    c.equal("the terminal snapshot matches the run", seen[-1].usage, run.usage)

    # A snapshot has to be resumable, and a message list with an unanswered
    # tool_use is rejected by the API -- so every one must be balanced.
    for snapshot in seen:
        requested = [
            block["id"]
            for message in snapshot.messages
            if isinstance(message["content"], list)
            for block in message["content"]
            if block.get("type") == "tool_use"
        ]
        answered = [
            block["tool_use_id"]
            for message in snapshot.messages
            if isinstance(message["content"], list)
            for block in message["content"]
            if block.get("type") == "tool_result"
        ]
        if not c.equal(
            f"the snapshot at step {snapshot.step} answers every tool call it shows",
            sorted(answered),
            sorted(requested),
        ):
            break

    mid_run: List[Snapshot] = []
    run, _, _ = run_loop([tool_turn("read_file", {"path": "a.py"})] * 5, config=AgentConfig(max_turns=2), on_turn=mid_run.append)
    c.equal("a run that is stopped still records why", mid_run[-1].status, StopReason.MAX_TURNS.value)


def check_resume(c: Checks) -> None:
    """Picking a run up again, with no checkpoint format involved."""
    prior = {
        "messages": [
            {"role": "user", "content": "Fix the thing."},
            {"role": "assistant", "content": [{"type": "text", "text": "looking"}]},
            {"role": "user", "content": "carry on"},
        ],
        "tool_calls": [{"turn": 1, "tool": "read_file", "success": True}],
        "usage": {"input_tokens": 500, "output_tokens": 100},
        "turns": 7,
    }
    run, _, client = run_loop([finish_turn("done now")], resume_from=prior)
    c.equal("the earlier conversation is carried in", client.seen_messages[0][:3], prior["messages"])
    c.equal("turns continue rather than restart", run.turns, 8)
    c.equal("earlier tool calls are still on the record", len(run.tool_calls), 1)
    c.equal("tokens already spent still count", run.usage["input_tokens"], 500 + USAGE["input_tokens"])

    # The budget bounds the attempt at the task, not the process making it, so a
    # resumed run must not be handed a fresh allowance.
    exhausted = dict(prior, turns=40)
    run, _, _ = run_loop([finish_turn()], config=AgentConfig(max_turns=40), resume_from=exhausted)
    c.equal(
        "a resumed run does not get its turn budget back",
        run.stop_reason,
        StopReason.MAX_TURNS,
    )


def check_retries_on_the_record(c: Checks) -> None:
    """A retry the client absorbed still has to reach the run record.

    The loop never sees one -- Recovery swallows it inside ModelClient, which
    is the point: a rate limit should not end a forty-turn run. But a harness
    that hides its own interruptions makes every environment look healthy, so
    the one thing that must not be silent is the record.
    """

    class RetryingClient(ScriptedClient):
        """A scripted client that also claims to have retried."""

        def __init__(self, responses, config, retries):
            super().__init__(responses, config)
            self.retry_log = RetryLog(retries)

    timeout = RetryAttempt("messages.create", 1, "model_timeout", "slow", 1.0)
    limited = RetryAttempt("messages.create", 2, "rate_limit", "429", 2.0)
    config = AgentConfig()

    seen: List[Snapshot] = []
    client = RetryingClient([finish_turn("done")], config, [timeout, limited])
    run = AgentLoop(sample_task(), FakeToolset(), client, config, on_turn=seen.append).run()
    c.equal("the client's retries reach the run record", len(run.retries), 2)
    c.equal(
        "each named by what went wrong",
        [entry["failure"] for entry in run.retries],
        ["model_timeout", "rate_limit"],
    )
    c.equal("every snapshot carries them too", [len(s.retries) for s in seen], [2, 2])
    c.equal("they survive serialisation", len(run.to_dict()["retries"]), 2)
    c.equal(
        "and the grader is told how many there were",
        TaskRun(task_id="t", agent=run).agent_record()["retries"],
        2,
    )

    clean, _, _ = run_loop([finish_turn()])
    c.equal("a client that never retried reports none, not nothing", clean.retries, [])
    c.equal("and the grader sees a zero", TaskRun(task_id="t", agent=clean).agent_record()["retries"], 0)

    prior = {
        "messages": [{"role": "user", "content": "Fix the thing."}],
        "turns": 3,
        "retries": [timeout.to_dict()],
    }
    client = RetryingClient([finish_turn()], config, [limited])
    resumed = AgentLoop(
        sample_task(), FakeToolset(), client, config, resume_from=prior
    ).run()
    c.equal("a resumed run keeps the retries from before the crash", len(resumed.retries), 2)
    c.equal(
        "oldest first, so the record reads in run order",
        [entry["failure"] for entry in resumed.retries],
        ["model_timeout", "rate_limit"],
    )


class StrictToolset(FakeToolset):
    """A FakeToolset whose specs actually document their arguments, so a call
    can be wrong in the way a real one can."""

    SPECS = [
        {
            "name": "read_file",
            "description": "",
            "input_schema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
        {
            "name": "edit_file",
            "description": "",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    ]


def _edit_turn(index: int) -> ModelResponse:
    return tool_turn(
        "edit_file",
        {"path": "a.py", "old_string": "x", "new_string": "y"},
        f"tu_edit_{index}",
    )


def _blocks(run, role: str, kind: str) -> List[dict]:
    return [
        block
        for message in run.messages
        if message["role"] == role and isinstance(message["content"], list)
        for block in message["content"]
        if block.get("type") == kind
    ]


def check_invalid_tool_calls(c: Checks) -> None:
    """A call that cannot work is answered with the schema, not dispatched."""
    toolset = StrictToolset()
    run, _, _ = run_loop(
        [tool_turn("read_file", {"file": "a.py"}), finish_turn("ok")], toolset=toolset
    )
    c.equal("a call that does not fit its schema never reaches the toolset", toolset.calls, [])
    c.equal("it is still on the record as a call the model made", len(run.tool_calls), 1)
    c.check("marked as never dispatched", run.tool_calls[0]["dispatched"] is False)
    c.equal("and recorded as an intervention", len(run.interventions), 1)
    c.equal("named for what it was", run.interventions[0]["reason"], "invalid_tool_call")

    answer = _blocks(run, "user", "tool_result")[0]
    c.check("the model is told the argument was missing", "missing required" in answer["content"])
    c.check("and which one it did not recognise", "unknown argument" in answer["content"])
    c.check("and what the tool actually takes", "expected path (string" in answer["content"])
    c.check("as an error, so the model does not read it as output", answer["is_error"])
    c.equal("the run is otherwise unaffected", run.stop_reason, StopReason.FINISHED)

    toolset = StrictToolset()
    run, _, _ = run_loop(
        [tool_turn("reed_file", {"path": "a.py"}), finish_turn()], toolset=toolset
    )
    answer = _blocks(run, "user", "tool_result")[0]
    c.check("a misspelled tool name gets the nearest real one", "read_file" in answer["content"])
    c.check("and the full list of what exists", "edit_file" in answer["content"])
    c.equal("and nothing is run", toolset.calls, [])


def check_loop_detection(c: Checks) -> None:
    """Being told is the recovery; being told twice and doing it again is a result."""
    failing = ToolResult(tool="edit_file", success=False, error="old_string not found in a.py")
    script = [_edit_turn(index) for index in range(8)] + [finish_turn("done")]

    seen: List[Snapshot] = []
    run, toolset, _ = run_loop(
        list(script),
        toolset=StrictToolset({"edit_file": failing}),
        config=AgentConfig(max_turns=20),
        on_turn=seen.append,
    )
    c.equal("a run that cannot get itself unstuck ends as a loop", run.stop_reason, StopReason.AGENT_LOOP)
    c.equal("after two warnings and one more identical attempt", run.turns, 5)
    c.check("the record says why", "being stopped" in run.error)
    c.equal("with every warning kept", len(run.interventions), 3)
    c.check("the last of which escalated", run.interventions[-1]["escalate"])
    c.check("and none before it did", not any(entry["escalate"] for entry in run.interventions[:-1]))
    c.equal("the terminal snapshot carries them too", len(seen[-1].interventions), 3)
    c.equal(
        "and the grader is told how many there were",
        TaskRun(task_id="t", agent=run).agent_record()["interventions"],
        3,
    )
    c.check("turns were saved rather than spent", run.turns < 9)

    notes = _blocks(run, "user", "text")
    c.equal("the harness speaks in its own block", len(notes), 3)
    c.check("identified as the harness", all(note["text"].startswith("[harness]") for note in notes))
    c.check(
        "tool output is left exactly as the tool said it",
        all("[harness]" not in block["content"] for block in _blocks(run, "user", "tool_result")),
    )
    for message in run.messages:
        if message["role"] != "user" or not isinstance(message["content"], list):
            continue
        kinds = [block.get("type") for block in message["content"]]
        if "text" in kinds and not c.check(
            "every tool result comes before the note about it",
            kinds.index("text") == len(kinds) - 1,
            str(kinds),
        ):
            break

    print()
    off, toolset, _ = run_loop(
        list(script),
        toolset=StrictToolset({"edit_file": failing}),
        config=AgentConfig(max_turns=20, context=ContextPolicy(enabled=False)),
    )
    c.equal("the control arm is never interrupted", off.stop_reason, StopReason.FINISHED)
    c.equal("  ...and says nothing", off.interventions, [])
    c.equal("  ...so the same script runs to the end", off.turns, 9)
    c.check("  ...making the two comparable on one variable", run.turns != off.turns)

    # An agent that announces it is done in the same turn it repeats itself
    # gets to be done: the point is to stop a run going nowhere, not to
    # override one that has arrived.
    both = ModelResponse(
        content=[
            {
                "type": "tool_use",
                "id": "tu_edit_last",
                "name": "edit_file",
                "input": {"path": "a.py", "old_string": "x", "new_string": "y"},
            },
            {"type": "tool_use", "id": "tu_fin", "name": FINISH_TOOL_NAME, "input": {"summary": "done"}},
        ],
        stop_reason="tool_use",
        usage=dict(USAGE),
    )
    finished, _, _ = run_loop(
        [_edit_turn(index) for index in range(4)] + [both],
        toolset=StrictToolset({"edit_file": failing}),
        config=AgentConfig(max_turns=20),
    )
    c.equal("finishing beats escalating in the same turn", finished.stop_reason, StopReason.FINISHED)

    c.check(
        "looping is neither the harness breaking nor the agent deciding",
        not StopReason.AGENT_LOOP.is_infrastructure
        and not StopReason.AGENT_LOOP.is_agent_decision,
    )


def check_honest_repetition(c: Checks) -> None:
    """The edit-test-edit cycle must never be mistaken for a loop."""
    class ChangingToolset(StrictToolset):
        def __init__(self):
            super().__init__()
            self.runs = 0

        def call(self, tool_name, arguments=None):
            self.calls.append((tool_name, arguments or {}))
            self.runs += 1
            # The same command, a different result each time: this is what
            # making progress looks like.
            return ToolResult(
                tool=tool_name,
                success=True,
                output={"exit_code": 0, "stdout": f"{self.runs} passed"},
                duration_ms=1.0,
            )

    script = [tool_turn("read_file", {"path": "a.py"}, f"tu_{i}") for i in range(8)]
    run, _, _ = run_loop(
        script + [finish_turn()],
        toolset=ChangingToolset(),
        config=AgentConfig(max_turns=20),
    )
    c.equal("a call whose result keeps changing is not a loop", run.interventions, [])
    c.equal("so the run is left alone", run.stop_reason, StopReason.FINISHED)
    c.equal("all nine turns ran", run.turns, 9)


def run_offline(c: Checks) -> None:
    check_tool_specs(c)
    check_finish_path(c)
    check_message_shape(c)
    check_parallel_tool_calls(c)
    check_failed_tool(c)
    check_implicit_finish(c)
    check_max_turns(c)
    check_truncated_turn(c)
    check_model_error(c)
    check_token_budget(c)
    check_cost_budget(c)
    check_usage_accounting(c)
    check_pricing(c)
    check_config_guards(c)
    check_output_handling(c)
    check_prompt(c)
    check_refusal(c)
    check_request_shape(c)
    check_sandbox_gone(c)
    check_rollback_recovers(c)
    check_rollback_gives_up_at_the_limit(c)
    check_rollback_on_the_first_turn(c)
    check_rollback_needs_a_good_checkpoint(c)
    check_rollback_counts_retries_once(c)
    check_rollback_survives_a_crash(c)
    check_rollback_ignores_other_stop_reasons(c)
    check_rollback_needs_no_store(c)
    check_rollback_handles_missing_agent(c)
    check_escalation_hands_over(c)
    check_escalation_accounting(c)
    check_escalation_climbs_and_stops(c)
    check_escalation_not_triggered(c)
    check_escalation_budget(c)
    check_escalation_survives_a_crash(c)
    check_escalation_grades_once(c)
    check_repair_sends_the_agent_back(c)
    check_repair_limits(c)
    check_repair_survives_a_crash(c)
    check_verification(c)
    check_restart_starts_over(c)
    check_restart_comes_last(c)
    check_restart_limits(c)
    check_restart_survives_a_crash(c)
    check_haiku_request(c)
    check_stop_reason_attribution(c)
    check_agent_record(c)
    check_run_infrastructure(c)
    check_snapshots(c)
    check_resume(c)
    check_retries_on_the_record(c)
    check_invalid_tool_calls(c)
    check_loop_detection(c)
    check_honest_repetition(c)


# ---- live: the same loop, a real container, a scripted agent ---------------


def run_end_to_end(c: Checks, task_ids, dataset_dir: Path, repo_cache: Path) -> None:
    tasks = [
        (load_task(task_dir), task_dir)
        for task_dir in discover_task_dirs(dataset_dir)
        if not task_ids or load_task(task_dir).task_id in task_ids
    ]
    if not task_ids:
        # One container per run; the whole dataset is the grader's job, not this one.
        tasks = tasks[:1]

    for task, task_dir in tasks:
        repo = ensure_repo(
            task.repository, repo_cache, [task.commit, task.reference_commit], quiet=True
        )
        client = ScriptedClient(replay_fix(task, repo))
        run = run_task(
            task,
            task_dir,
            client=client,
            repo=repo,
            config=RunConfig(repo_cache=repo_cache, grade=True, quiet=True),
        )

        name = task.task_id
        if not c.check(
            f"{name}: the environment came up and the agent ran",
            not run.infrastructure_error,
            run.infrastructure_error,
        ):
            continue

        c.equal(f"{name}: the run ended because finish was called", run.agent.stop_reason, StopReason.FINISHED)
        c.check(f"{name}: the tools really executed in the container", len(run.agent.tool_calls) == len(client.seen_messages) - 1)
        c.check(f"{name}: every tool call succeeded", all(call["success"] for call in run.agent.tool_calls))
        c.check(f"{name}: the tools ran sandboxed", all(call["metadata"].get("sandboxed") for call in run.agent.tool_calls))
        c.check(f"{name}: a diff was collected", run.patch is not None and not run.patch.is_empty)
        c.equal(f"{name}: the diff covers exactly what was written", run.patch.files, sorted(task.reference_paths))
        c.check(
            f"{name}: setup's installed packages stayed out of the diff",
            not any("egg-info" in path or "__pycache__" in path for path in run.patch.files),
        )
        c.equal(
            f"{name}: the known-good fix grades as solved",
            run.evaluation.outcome,
            Outcome.SOLVED,
        )
        c.equal(
            f"{name}: the grade records who attempted it",
            run.evaluation.agent["stop_reason"],
            "finished",
        )


def run_live_escalation(c: Checks, dataset_dir: Path, repo_cache: Path) -> None:
    """The handoff across two real containers.

    The weak agent writes a file and then gets stuck. The strong one replays the
    known fix without touching that file, so finding it in the final diff proves
    the weak agent's work crossed over.
    """
    task_dir = discover_task_dirs(dataset_dir)[0]
    task = load_task(task_dir)
    repo = ensure_repo(
        task.repository, repo_cache, [task.commit, task.reference_commit], quiet=True
    )
    config = ladder_config(escalation=EscalationPolicy(ladder=["weak", "strong"]))
    bad_edit = {"path": task.reference_paths[0], "old_string": "no such text", "new_string": "x"}
    weak = [tool_turn("write_file", {"path": "NOTES.txt", "content": "from the weak agent\n"}, "tu_w")]
    weak += [tool_turn("edit_file", bad_edit, f"tu_{i}") for i in range(8)]

    run = run_task_with_recovery(
        task,
        task_dir,
        client=ScriptedClient(weak, config),
        agent_config=config,
        repo=repo,
        config=RunConfig(repo_cache=repo_cache, grade=True, quiet=True),
        store=CheckpointStore(Path(tempfile.mkdtemp(prefix="agent-selftest-"))),
        client_factory=lambda active: ScriptedClient(replay_fix(task, repo), active),
    )
    if not c.check("both containers came up", not run.infrastructure_error, run.infrastructure_error):
        return
    c.equal(
        "the stuck agent was replaced",
        [(step["from_model"], step["to_model"]) for step in run.escalations],
        [("weak", "strong")],
    )
    c.equal("the stronger one finished", run.agent.stop_reason, StopReason.FINISHED)
    c.equal(
        "the final diff holds both agents' work",
        run.patch.files,
        sorted(["NOTES.txt", *task.reference_paths]),
    )
    c.equal("it grades as solved", run.evaluation.outcome, Outcome.SOLVED)
    c.equal("and the grade shows the handoff", len(run.evaluation.agent["escalations"]), 1)


def run_live_rollback(c: Checks, dataset_dir: Path, repo_cache: Path) -> None:
    """A real command times out, taking a real container with it."""
    # Not the first task: container names come from the task id, and this may
    # run beside another suite that uses that one.
    task_dir = discover_task_dirs(dataset_dir)[1]
    task = load_task(task_dir)
    repo = ensure_repo(
        task.repository, repo_cache, [task.commit, task.reference_commit], quiet=True
    )
    script = [
        tool_turn("write_file", {"path": "NOTES.txt", "content": "before the timeout\n"}, "tu_w"),
        tool_turn("run_command", {"command": "sleep 60", "timeout": 2}, "tu_slow"),
    ]
    run = run_task_with_rollback(
        task,
        task_dir,
        client=ScriptedClient(script + replay_fix(task, repo)),
        repo=repo,
        config=RunConfig(repo_cache=repo_cache, grade=True, quiet=True),
        store=CheckpointStore(Path(tempfile.mkdtemp(prefix="agent-selftest-"))),
    )
    if not c.check("the container was rebuilt", not run.infrastructure_error, run.infrastructure_error):
        return
    c.equal("after one rollback", [step["tool"] for step in run.rollbacks], ["run_command"])
    c.check("caused by the timeout", "sleep 60" in run.rollbacks[0]["error"], str(run.rollbacks))
    c.equal("the agent went on to finish", run.agent.stop_reason, StopReason.FINISHED)
    c.equal(
        "the final diff holds the work from both containers",
        run.patch.files,
        sorted(["NOTES.txt", *task.reference_paths]),
    )
    c.equal("it grades as solved", run.evaluation.outcome, Outcome.SOLVED)


def run_live_repair(c: Checks, dataset_dir: Path, repo_cache: Path) -> None:
    """An agent that breaks a public test, says it is done, and is sent back."""
    task_dir = discover_task_dirs(dataset_dir)[3]
    task = load_task(task_dir)
    repo = ensure_repo(
        task.repository, repo_cache, [task.commit, task.reference_commit], quiet=True
    )
    # A file the known fix also rewrites, so replaying the fix is the repair.
    path, signature = "requests/utils.py", "def parse_dict_header(value):\n"
    original = file_at_commit(repo, task.commit, path).decode("utf-8")
    broken = original.replace(signature, signature + "    return {}\n\n")
    c.check("the planted break is really there", broken != original and path in task.reference_paths)
    script = [
        tool_turn("write_file", {"path": path, "content": broken}, "tu_break"),
        finish_turn("done"),
    ]
    client = ScriptedClient(script + replay_fix(task, repo))
    run = run_task_with_recovery(
        task,
        task_dir,
        client=client,
        repo=repo,
        config=RunConfig(repo_cache=repo_cache, grade=True, quiet=True),
        store=CheckpointStore(Path(tempfile.mkdtemp(prefix="agent-selftest-"))),
    )
    if not c.check("both containers came up", not run.infrastructure_error, run.infrastructure_error):
        return
    if not c.equal("the agent was sent back once", len(run.repairs), 1):
        return
    failures = run.repairs[0]["failures"]
    c.check(
        "with the real failures from real pytest",
        bool(failures) and all("test_parse_dict_header" in f["test"] and f["message"] for f in failures),
        str(failures[:2]),
    )
    c.check("its second answer passes the check", run.verification is not None and run.verification.passed)
    c.equal("the final diff is only the real fix", run.patch.files, sorted(task.reference_paths))
    c.equal("it grades as solved", run.evaluation.outcome, Outcome.SOLVED)


def run_live_restart(c: Checks, dataset_dir: Path, repo_cache: Path) -> None:
    """A stuck agent starts over in a second real container, on its own files."""
    task_dir = discover_task_dirs(dataset_dir)[5]
    task = load_task(task_dir)
    repo = ensure_repo(
        task.repository, repo_cache, [task.commit, task.reference_commit], quiet=True
    )
    bad_edit = {"path": task.reference_paths[0], "old_string": "no such text", "new_string": "x"}
    script = [tool_turn("write_file", {"path": "NOTES.txt", "content": "from before\n"}, "tu_w")]
    # Exactly as many as it takes to be stopped: both halves share one script.
    script += [tool_turn("edit_file", bad_edit, f"tu_{i}") for i in range(5)]
    run = run_task_with_recovery(
        task,
        task_dir,
        client=ScriptedClient(script + replay_fix(task, repo)),
        repo=repo,
        config=RunConfig(repo_cache=repo_cache, grade=True, quiet=True),
        store=CheckpointStore(Path(tempfile.mkdtemp(prefix="agent-selftest-"))),
    )
    if not c.check("both containers came up", not run.infrastructure_error, run.infrastructure_error):
        return
    c.equal(
        "the stuck agent started over",
        [(step["reason"], step["at_turn"]) for step in run.restarts],
        [("agent_loop", 6)],
    )
    c.equal("and finished", run.agent.stop_reason, StopReason.FINISHED)
    c.check("its work passes the check", run.verification is not None and run.verification.passed)
    c.equal(
        "the final diff holds the work from both halves",
        run.patch.files,
        sorted(["NOTES.txt", *task.reference_paths]),
    )
    c.equal("it grades as solved", run.evaluation.outcome, Outcome.SOLVED)


# ---- entry point -----------------------------------------------------------


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m Agent.selftest", description=__doc__.splitlines()[0]
    )
    parser.add_argument("task_ids", nargs="*", help="end-to-end check only these tasks")
    parser.add_argument("--offline", action="store_true", help="skip everything needing Docker")
    parser.add_argument("--dataset", default=str(DATASET_DIR))
    parser.add_argument("--repo-cache", default=str(DEFAULT_REPO_CACHE))
    args = parser.parse_args(argv)

    for name in ("agent.tools", "agent.run", "sandbox", "sandbox.docker", "evaluation"):
        logging.getLogger(name).setLevel(logging.CRITICAL)

    c = Checks()
    print("=== agent loop checks (no Docker, no API key)")
    run_offline(c)

    if not args.offline:
        print("\n=== end-to-end: real container, scripted agent, graded patch")
        run_end_to_end(c, args.task_ids, Path(args.dataset), Path(args.repo_cache))
        print("\n=== escalation: a stuck agent hands over across two real containers")
        run_live_escalation(c, Path(args.dataset), Path(args.repo_cache))
        print("\n=== rollback: a timeout kills a real container mid-run")
        run_live_rollback(c, Path(args.dataset), Path(args.repo_cache))
        print("\n=== repair: a finished agent is sent back with the test it broke")
        run_live_repair(c, Path(args.dataset), Path(args.repo_cache))
        print("\n=== restart: a stuck agent starts over on its own files")
        run_live_restart(c, Path(args.dataset), Path(args.repo_cache))

    total = len(c.results)
    failed = len(c.failures)
    print(f"\n{total - failed}/{total} checks passed")
    if failed:
        for name, _, detail in c.failures:
            print(f"  FAIL {name}" + (f"\n       {detail}" if detail else ""))
        return 1
    print("every exit path, budget and malformed turn is handled as intended")
    return 0


if __name__ == "__main__":
    sys.exit(main())
