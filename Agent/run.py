"""One task, end to end: container, setup, agent loop, diff and optional grade.

The model client stays on the host and is never passed to the sandbox. Resuming
uses the same path as a fresh run, with the saved diff applied first.
"""
from __future__ import annotations

import logging
import shutil
import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, List, Optional

from Evaluation.evaluator import EvaluationConfig, Evaluator
from Evaluation.patch import Patch, apply_patch, collect_patch
from Evaluation.result import EvaluationResult
from Execution.sandbox_tools import SandboxToolset
from Recovery.escalation import EscalationStep, next_model, summarize_attempt
from Recovery.repair import RepairStep, describe_failures, repair_note
from Recovery.restart import FAILED_CHECKS, RestartStep, restart_summary
from Recovery.rollback import RollbackStep, fatal_call, rollback_note, with_note
from Sandbox import Sandbox
from State.checkpoint import IN_PROGRESS, Checkpoint, new_checkpoint_id, utc_now
from State.recorder import CheckpointRecorder
from State.store import CheckpointStore
from Tasks.harness import DEFAULT_REPO_CACHE, ensure_repo, export_commit, tail
from Tasks.schema import Task

from .client import ModelClient
from .config import AgentConfig
from .loop import AgentLoop, AgentRun, StopReason, add_usage, total_tokens, zero_usage
from .prompts import build_handoff_messages
from .verify import Verification, verify

logger = logging.getLogger("agent.run")

#: Same ceiling the grader gives setup: `pip install -e .` on a cold cache is
#: minutes, and a shorter limit would fail honest tasks on a slow network.
DEFAULT_SETUP_TIMEOUT = 900.0
MAX_ROLLBACKS = 5

PROVIDER = "anthropic"


@dataclass
class RunConfig:
    repo_cache: Path = DEFAULT_REPO_CACHE
    setup_timeout: float = DEFAULT_SETUP_TIMEOUT
    #: Keep the agent's final tree and the sandbox run log under here. Off by
    #: default: it is a full copy of the repository per run.
    artifacts_dir: Optional[Path] = None
    #: Grade the resulting patch through the Phase 4 pipeline (a second container).
    grade: bool = False
    #: Check the work when the agent says it is done (Recovery Strategy E).
    #: Set by run_task_with_recovery, which is what acts on the answer.
    verify: bool = False
    quiet: bool = False
    #: Distinguishes this attempt's container from another at the same task --
    #: a resumed run must not collide with the orphan the killed one left behind.
    sandbox_suffix: str = ""


@dataclass
class TaskRun:
    """What one attempt produced, with the harness and the agent kept apart."""

    task_id: str
    model: str = ""
    agent: Optional[AgentRun] = None
    patch: Optional[Patch] = None
    evaluation: Optional[EvaluationResult] = None
    #: Set when the harness broke rather than the agent failing. Principle 5:
    #: these belong outside the capability rates, not inside them as zeroes.
    infrastructure_error: str = ""
    duration_ms: float = 0.0
    #: The last checkpoint this attempt wrote, and the one it started from.
    checkpoint_id: str = ""
    resumed_from: str = ""
    #: Handoffs to a stronger model (Recovery.EscalationStep dicts), oldest first.
    #: `model` and `agent` describe the last model; the totals cover all of them.
    escalations: List[dict] = field(default_factory=list)
    #: Times the container was lost and rebuilt (Recovery.RollbackStep dicts).
    rollbacks: List[dict] = field(default_factory=list)
    #: Times the agent was sent back to fix a failed check (Recovery.RepairStep
    #: dicts), and the check after its last finish. None if nothing was checked.
    repairs: List[dict] = field(default_factory=list)
    verification: Optional[Verification] = None
    #: Times the task was started over with its files kept (Recovery.RestartStep
    #: dicts).
    restarts: List[dict] = field(default_factory=list)

    @property
    def usage(self) -> dict:
        """Tokens across the whole attempt, not just the last model's stretch."""
        usage = add_usage(zero_usage(), self.agent.usage if self.agent else {})
        for step in self.escalations:
            usage = add_usage(usage, step.get("usage") or {})
        return usage

    @property
    def cost_usd(self) -> Optional[float]:
        """Dollars across the whole attempt, each stretch at its own model's
        rates. Unknown if any stretch is: a partial sum would read as a total."""
        costs = [step.get("cost_usd") for step in self.escalations]
        if self.agent is not None:
            costs.append(self.agent.cost_usd)
        if not costs or any(cost is None for cost in costs):
            return None
        return sum(costs)

    @property
    def ok(self) -> bool:
        """Did the agent get a fair attempt? Not "did it succeed"."""
        return not self.infrastructure_error and self.agent is not None

    def agent_record(self) -> dict:
        """The `agent` block on an EvaluationResult: who attempted the task, and its cost."""
        lineage = {
            "checkpoint_id": self.checkpoint_id,
            "resumed_from": self.resumed_from,
            # Likewise a run that lost its container and one that did not.
            "rollbacks": self.rollbacks,
            # A task the first model solved and one it needed rescuing from are
            # different results about that model.
            "escalations": self.escalations,
            # And one that was right first time from one that had to be told.
            "repairs": self.repairs,
            "verification": self.verification.to_dict() if self.verification else None,
            "restarts": self.restarts,
        }
        run = self.agent
        if run is None:
            return {"model": self.model, "provider": PROVIDER, **lineage}
        return {
            "model": run.model,
            "provider": PROVIDER,
            "stop_reason": run.stop_reason.value,
            "agent_decided_to_stop": run.stop_reason.is_agent_decision,
            "turns": run.turns,
            "tool_calls": len(run.tool_calls),
            "usage": self.usage,
            "total_tokens": total_tokens(self.usage),
            "cost_usd": self.cost_usd,
            "summary": run.summary,
            # How often the environment had to be worked around.
            "retries": len(run.retries),
            # How often the agent had to be told about its own behaviour.
            "interventions": len(run.interventions),
            **lineage,
        }

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "model": self.model,
            "duration_ms": round(self.duration_ms, 2),
            "infrastructure_error": self.infrastructure_error,
            "checkpoint_id": self.checkpoint_id,
            "resumed_from": self.resumed_from,
            "escalations": self.escalations,
            "rollbacks": self.rollbacks,
            "repairs": self.repairs,
            "verification": self.verification.to_dict() if self.verification else None,
            "restarts": self.restarts,
            "usage": self.usage,
            "total_tokens": total_tokens(self.usage),
            "cost_usd": self.cost_usd,
            "agent": self.agent.to_dict() if self.agent else None,
            "patch": self.patch.to_dict() if self.patch else None,
            "evaluation": self.evaluation.to_dict() if self.evaluation else None,
        }


def run_task(
    task: Task,
    task_dir: Path,
    client: Any = None,
    agent_config: Optional[AgentConfig] = None,
    repo: Optional[Path] = None,
    config: Optional[RunConfig] = None,
    store: Optional[CheckpointStore] = None,
    resume_from: Optional[Checkpoint] = None,
) -> TaskRun:
    """Attempt one task and return what happened. A failed attempt does not raise.

    Pass `store` to checkpoint every turn. `resume_from` needs a store too.
    """
    config = config or RunConfig()
    agent_config = agent_config or getattr(client, "config", None) or AgentConfig()
    run = TaskRun(
        task_id=task.task_id,
        model=agent_config.model,
        resumed_from=resume_from.checkpoint_id if resume_from else "",
        escalations=list(resume_from.escalations) if resume_from else [],
        rollbacks=list(resume_from.rollbacks) if resume_from else [],
        repairs=list(resume_from.repairs) if resume_from else [],
        restarts=list(resume_from.restarts) if resume_from else [],
    )
    started = time.monotonic()

    workspace = Path(tempfile.mkdtemp(prefix=f"agent-{task.task_id}-"))
    base = workspace / "base"
    repo_path: Optional[Path] = Path(repo) if repo else None

    try:
        if resume_from is not None:
            refusal = resume_from.resumable
            if refusal:
                raise ValueError(f"checkpoint {resume_from.checkpoint_id} cannot be resumed: {refusal}")

        if repo_path is None:
            repo_path = ensure_repo(
                task.repository, config.repo_cache, [task.commit], quiet=config.quiet
            )
        export_commit(repo_path, task.commit, base)

        # What every diff is taken against. A resumed container starts from work already
        # done, so it needs a second, untouched export to compare with.
        diff_base = base
        if resume_from is not None and resume_from.patch_text:
            diff_base = workspace / "pristine"
            export_commit(repo_path, task.commit, diff_base)
            # Rebuilt as base commit plus diff, the same way a graded run is.
            apply_patch(Patch.from_text(resume_from.patch_text), base)

        # Host-side, before the container exists, and deliberately not reachable
        # from it: this object holds the API key.
        client = client or ModelClient(agent_config)

        sandbox_config = task.resource_limit.to_sandbox_config()
        sandbox_id = f"agent-{task.task_id}{config.sandbox_suffix}"
        with Sandbox(task_id=sandbox_id, config=sandbox_config) as sandbox:
            sandbox.initialize(str(base))

            setup_error = _run_setup(sandbox, task, config)
            if setup_error:
                run.infrastructure_error = setup_error
            else:
                toolset = SandboxToolset(sandbox)
                toolset.install()
                recorder = (
                    _recorder(store, sandbox, diff_base, task, agent_config, resume_from)
                    if store is not None
                    else None
                )
                run.agent = AgentLoop(
                    task,
                    toolset,
                    client,
                    agent_config,
                    on_turn=recorder,
                    resume_from=resume_from.resume_state() if resume_from else None,
                ).run()
                if recorder is not None:
                    run.checkpoint_id = recorder.last_checkpoint_id
                run.patch = _collect(sandbox, diff_base, task, config)
                if run.patch is None:
                    run.infrastructure_error = (
                        "the container was torn down before the diff could be collected "
                        "(a command timed out); the agent's work is not recoverable"
                    )
                elif config.verify and run.agent.stop_reason.is_agent_decision:
                    # After the diff is safely out, never before: see verify.py.
                    run.verification = _verify(sandbox, task, config)
    except Exception as exc:  # noqa: BLE001 -- anything escaping here is ours
        run.infrastructure_error = f"{type(exc).__name__}: {exc}"
        logger.exception("running %s failed before the agent could be graded", task.task_id)
    finally:
        shutil.rmtree(workspace, ignore_errors=True)

    if config.grade and run.patch is not None:
        run.evaluation = _grade(task, task_dir, run, repo_path, config)

    run.duration_ms = (time.monotonic() - started) * 1000
    return run


def run_task_with_rollback(
    task: Task,
    task_dir: Path,
    client: Any = None,
    max_rollbacks: int = MAX_ROLLBACKS,
    agent_config: Optional[AgentConfig] = None,
    repo: Optional[Path] = None,
    config: Optional[RunConfig] = None,
    store: Optional[CheckpointStore] = None,
    resume_from: Optional[Checkpoint] = None,
    run_fn: Callable[..., TaskRun] = run_task,
) -> TaskRun:
    """Strategy C: if the sandbox dies, rebuild from the last good checkpoint.

    At most `max_rollbacks` times. `run_fn` is injectable for tests.
    """
    if store is None:
        # Nothing to roll back to without checkpoints -- one attempt, same as run_task.
        return run_fn(task, task_dir, client, agent_config, repo, config, store, resume_from)

    started = time.monotonic()
    rollbacks = 0
    while True:
        run = run_fn(task, task_dir, client, agent_config, repo, config, store, resume_from)

        if run.agent is None or run.agent.stop_reason != StopReason.SANDBOX_GONE:
            break  # agent decided, hit a limit, refused -- not ours to retry

        if rollbacks >= max_rollbacks:
            break  # out of budget; report the last attempt honestly

        # Not `latest`: that is the dead run's own final checkpoint, which has no
        # files in it and refuses to be resumed.
        checkpoint = store.latest_resumable(task.task_id)
        if checkpoint is None:
            break  # nothing safe to roll back to

        resume_from = _rolled_back(checkpoint, run.agent)
        # Saved before the rebuild, so a crash during it can still be resumed.
        store.save(resume_from)
        rollbacks += 1
        logger.warning(
            "%s: the container was lost at turn %d, rebuilding from turn %d (%d/%d)",
            task.task_id, run.agent.turns, checkpoint.step, rollbacks, max_rollbacks,
        )

    if rollbacks:
        run.duration_ms = (time.monotonic() - started) * 1000
    return run


def _rolled_back(checkpoint: Checkpoint, dead: AgentRun) -> Checkpoint:
    """`checkpoint`, with the lost turn's usage still counted and the agent told."""
    tool, error = fatal_call(dead.tool_calls, dead.turns)
    step = RollbackStep(
        from_turn=dead.turns,
        to_turn=checkpoint.step,
        checkpoint_id=checkpoint.checkpoint_id,
        tool=tool,
        error=error,
    )
    return replace(
        checkpoint,
        checkpoint_id=new_checkpoint_id(),
        parent_checkpoint_id=checkpoint.checkpoint_id,
        created_at=utc_now(),
        status=IN_PROGRESS,
        step=dead.turns,
        messages=with_note(checkpoint.messages, rollback_note(step)),
        usage=dict(dead.usage),
        cost_usd=dead.cost_usd,
        retries=list(dead.retries),
        interventions=list(dead.interventions),
        rollbacks=[*checkpoint.rollbacks, step.to_dict()],
    )


def run_task_with_recovery(
    task: Task,
    task_dir: Path,
    client: Any = None,
    max_rollbacks: int = MAX_ROLLBACKS,
    agent_config: Optional[AgentConfig] = None,
    repo: Optional[Path] = None,
    config: Optional[RunConfig] = None,
    store: Optional[CheckpointStore] = None,
    resume_from: Optional[Checkpoint] = None,
    run_fn: Callable[..., TaskRun] = run_task,
    client_factory: Callable[[AgentConfig], Any] = ModelClient,
) -> TaskRun:
    """Attempt the task with every run-level recovery strategy in play.

    Each stretch runs with Strategy C inside it, then the first that applies is used:

        E  finished, but the work fails a check  -> show it the failures
        D  stuck                                 -> a stronger model
        F  neither can help any more             -> start over, files kept

    Limits cover the whole attempt. Without a store there is only one stretch.
    """
    config = config or RunConfig()
    agent_config = agent_config or getattr(client, "config", None) or AgentConfig()
    started = time.monotonic()
    # Graded once, at the end: grading is a second container, and the grade of a
    # stretch that turns out not to be the last would be thrown away.
    stretch_config = replace(
        config, grade=False, verify=store is not None and agent_config.repair.enabled
    )

    while True:
        active = _config_for_stretch(agent_config, resume_from)
        # After a handoff the active model differs from the one `client` was built for.
        stretch_client = client if active.model == agent_config.model else client_factory(active)

        run = run_task_with_rollback(
            task, task_dir, stretch_client, max_rollbacks, active, repo,
            stretch_config, store, resume_from, run_fn,
        )

        resume_from = _next_stretch(task, run, active, store)
        if resume_from is None:
            break
        # Saved before the new container is built, so a crash during setup
        # resumes from here and not from before the decision.
        store.save(resume_from)

    if config.grade and run.patch is not None:
        run.evaluation = _grade(task, task_dir, run, repo, config)
    run.duration_ms = (time.monotonic() - started) * 1000
    return run


def _next_stretch(
    task: Task, run: TaskRun, active: AgentConfig, store: Optional[CheckpointStore]
) -> Optional[Checkpoint]:
    """The checkpoint the attempt should continue from, or None if it is over."""
    if store is None or run.agent is None or not _has_budget_left(run.agent, active):
        return None
    checkpoint = store.latest(task.task_id)
    if checkpoint is None or checkpoint.patch_error:
        return None  # the files were not captured, so there is nothing to continue
    return (
        _repair(run, active, checkpoint)
        or _handoff(task, run.agent, active, checkpoint)
        or _restart(task, run, active, checkpoint)
    )


def _has_budget_left(agent: AgentRun, active: AgentConfig) -> bool:
    """With nothing left to spend, the next stretch would be stopped before its
    first call and the real ending would be reported as "out of budget"."""
    if agent.turns >= active.max_turns:
        return False
    if active.max_total_tokens is not None and agent.total_tokens >= active.max_total_tokens:
        return False
    if active.max_cost_usd is not None:
        return agent.cost_usd is not None and agent.cost_usd < active.max_cost_usd
    return True


def _continue_from(checkpoint: Checkpoint, **changes) -> Checkpoint:
    """A new in-progress checkpoint with the same files, turns and history."""
    return replace(
        checkpoint,
        checkpoint_id=new_checkpoint_id(),
        parent_checkpoint_id=checkpoint.checkpoint_id,
        created_at=utc_now(),
        status=IN_PROGRESS,
        **{"summary": "", "error": "", **changes},
    )


def _repair(run: TaskRun, active: AgentConfig, checkpoint: Checkpoint) -> Optional[Checkpoint]:
    """Strategy E: the same agent and the same conversation, plus what it broke."""
    verification = run.verification
    if verification is None or not verification.repairable:
        return None
    if len(checkpoint.repairs) >= active.repair.max_repairs:
        return None

    step = _repair_step(run)
    logger.warning(
        "%s: the agent finished but `%s` fails, sending it back (%d/%d)",
        run.task_id, step.command, len(checkpoint.repairs) + 1, active.repair.max_repairs,
    )
    return _continue_from(
        checkpoint,
        messages=with_note(checkpoint.messages, repair_note(step)),
        repairs=[*checkpoint.repairs, step.to_dict()],
    )


def _repair_step(run: TaskRun) -> RepairStep:
    return RepairStep(
        at_turn=run.agent.turns,
        command=run.verification.command,
        detail=run.verification.detail,
        failures=run.verification.failures,
    )


def _restart(
    task: Task, run: TaskRun, active: AgentConfig, checkpoint: Checkpoint
) -> Optional[Checkpoint]:
    """Strategy F: same model and files, new conversation. Tried last."""
    policy = active.restart
    if not policy.enabled or len(checkpoint.restarts) >= policy.max_restarts:
        return None

    failures = ""
    if run.agent.stop_reason in (StopReason.AGENT_LOOP, StopReason.MAX_OUTPUT_TOKENS):
        reason = run.agent.stop_reason.value
    elif run.verification is not None and run.verification.repairable:
        reason = FAILED_CHECKS
        failures = describe_failures(_repair_step(run))
    else:
        return None

    step = RestartStep(reason=reason, model=active.model, at_turn=run.agent.turns)
    logger.warning(
        "%s: starting over with the files kept (%s, %d/%d)",
        task.task_id, reason, len(checkpoint.restarts) + 1, policy.max_restarts,
    )
    # Usage stays, unlike in a handoff: it is the same model at the same rates,
    # and the budgets have to keep counting.
    return _continue_from(
        checkpoint,
        messages=build_handoff_messages(
            task,
            restart_summary(reason, checkpoint.tool_calls, checkpoint.interventions, failures),
        ),
        restarts=[*checkpoint.restarts, step.to_dict()],
    )


def _config_for_stretch(
    agent_config: AgentConfig, resume_from: Optional[Checkpoint]
) -> AgentConfig:
    """The caller's config, moved to the model now working on the task and to
    the budget the earlier ones left. The caller's own object is not touched:
    the CLI reuses it for the next task."""
    steps = resume_from.escalations if resume_from else []
    if not steps:
        return agent_config

    max_tokens, max_cost = agent_config.max_total_tokens, agent_config.max_cost_usd
    if max_tokens is not None:
        max_tokens -= sum(total_tokens(step.get("usage") or {}) for step in steps)
    if max_cost is not None:
        max_cost -= sum(step.get("cost_usd") or 0.0 for step in steps)
    return replace(
        agent_config,
        model=steps[-1]["to_model"],
        max_total_tokens=max_tokens,
        max_cost_usd=max_cost,
    )


def _handoff(
    task: Task, agent: AgentRun, active: AgentConfig, checkpoint: Checkpoint
) -> Optional[Checkpoint]:
    """Strategy D: the next model up the ladder, only when this one is stuck."""
    if agent.stop_reason != StopReason.AGENT_LOOP:
        return None
    stronger = next_model(active.escalation.ladder, active.model)
    if not active.escalation.enabled or stronger is None:
        return None

    step = EscalationStep(
        from_model=active.model,
        to_model=stronger,
        reason=agent.stop_reason.value,
        at_turn=agent.turns,
        cost_usd=agent.cost_usd,
        usage=dict(agent.usage),
    )
    logger.warning("%s: %s is stuck, handing over to %s", task.task_id, active.model, stronger)
    # Usage is not carried: it is on the step, priced at the old model's rates.
    return _continue_from(
        checkpoint,
        model=stronger,
        agent_config=replace(active, model=stronger).to_dict(),
        messages=build_handoff_messages(
            task, summarize_attempt(checkpoint.tool_calls, checkpoint.interventions)
        ),
        usage={},
        cost_usd=None,
        escalations=[*checkpoint.escalations, step.to_dict()],
    )


def _recorder(
    store: CheckpointStore,
    sandbox: Sandbox,
    diff_base: Path,
    task: Task,
    agent_config: AgentConfig,
    resume_from: Optional[Checkpoint],
) -> CheckpointRecorder:
    return CheckpointRecorder(
        store=store,
        sandbox=sandbox,
        base_dir=diff_base,
        agent_config=agent_config.to_dict(),
        provenance={
            "repository": task.repository,
            "commit": task.commit,
            "image": task.resource_limit.to_sandbox_config().image,
        },
        provider=PROVIDER,
        parent_checkpoint_id=resume_from.checkpoint_id if resume_from else "",
        escalations=resume_from.escalations if resume_from else None,
        rollbacks=resume_from.rollbacks if resume_from else None,
        repairs=resume_from.repairs if resume_from else None,
        restarts=resume_from.restarts if resume_from else None,
    )


def _run_setup(sandbox: Sandbox, task: Task, config: RunConfig) -> str:
    """Bring the environment up. A failure here is infrastructure: the agent has
    not been asked anything yet, so nothing about it has been measured."""
    for step in task.setup:
        result = sandbox.run_command(step, timeout=config.setup_timeout)
        if not result.success:
            return f"setup step `{step}` exited {result.exit_code}: {tail(result)}"
    return ""


def _verify(sandbox: Sandbox, task: Task, config: RunConfig) -> Optional[Verification]:
    """None if the check itself broke: that says nothing about the agent, and a
    finished run must not be lost to it."""
    try:
        return verify(sandbox, task, config.setup_timeout)
    except Exception as exc:  # noqa: BLE001
        logger.warning("could not check the work on %s: %s", task.task_id, exc)
        return None


def _collect(sandbox: Sandbox, base: Path, task: Task, config: RunConfig) -> Optional[Patch]:
    """Diff the agent's container against the base export, or None if it is gone."""
    if sandbox.container_id is None:
        return None
    artifacts = (
        Path(config.artifacts_dir) / "agent" / task.task_id if config.artifacts_dir else None
    )
    if artifacts:
        artifacts.mkdir(parents=True, exist_ok=True)
    return collect_patch(sandbox, base, artifacts)


def _grade(
    task: Task,
    task_dir: Path,
    run: TaskRun,
    repo: Optional[Path],
    config: RunConfig,
) -> EvaluationResult:
    """Grade the patch in a fresh container, never the agent's own."""
    evaluation_config = EvaluationConfig(
        repo_cache=config.repo_cache,
        artifacts_dir=Path(config.artifacts_dir) / "graded" if config.artifacts_dir else None,
        quiet=config.quiet,
    )
    evaluator = Evaluator(task, task_dir, repo=repo, config=evaluation_config)
    return evaluator.evaluate(run.patch, agent=run.agent_record())
