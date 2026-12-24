"""Run the agent against the task dataset.

    python -m Agent requests-001-netrc-empty-default --grade
    python -m Agent --all --grade --json runs.json
    python -m Agent requests-001-netrc-empty-default --dry-run   # spends nothing
    python -m Agent requests-001-netrc-empty-default --resume    # finish a killed run
    python -m Agent requests-001-netrc-empty-default --replay    # the oracle agent

Defaults come from Agent/config.yaml, so the model and the budgets are edited in
one hand-written file rather than passed on the command line every time; --model
and --max-turns override it for a one-off.

Every turn is checkpointed to --state-root, so a run killed at any point can be
finished later with --resume. That costs a tree copy per turn, which is nothing
beside the model call it sits next to; --no-checkpoints turns it off anyway.

This is the only entry point that spends money, so it says what it is about to
do before it does it, and --dry-run stops right there.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import List, Optional

from State.store import DEFAULT_STATE_ROOT, CheckpointStore
from Tasks.harness import DEFAULT_REPO_CACHE, ensure_repo
from Tasks.loader import discover_task_dirs, load_task

from .client import API_KEY_NAME, ModelClient, ModelError
from .config import AgentConfig, load_config, validate_config
from .replay import ScriptedClient, replay_fix
from .loop import total_tokens
from .run import MAX_ROLLBACKS, RunConfig, TaskRun, run_task_with_recovery

DATASET_DIR = Path(__file__).parent.parent / "Tasks" / "dataset"
DEFAULT_CONFIG_PATH = Path(__file__).parent / "config.yaml"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m Agent", description=__doc__.splitlines()[0])
    parser.add_argument("task_ids", nargs="*", help="tasks to attempt")
    parser.add_argument("--all", action="store_true", help="attempt every task in the dataset")

    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="agent config YAML")
    parser.add_argument("--model", help="override the configured model")
    parser.add_argument("--max-turns", type=int, help="override the configured turn limit")
    parser.add_argument("--max-rollbacks", type=int, help="override the configured rollback limit")
    parser.add_argument(
        "--no-escalation",
        action="store_true",
        help="keep a stuck run on its own model instead of handing it to a stronger one",
    )
    parser.add_argument(
        "--no-repair",
        action="store_true",
        help="take the agent's word that it is done instead of running the public tests",
    )
    parser.add_argument(
        "--no-restart",
        action="store_true",
        help="end a run nothing else can save instead of starting over with its files kept",
    )
    parser.add_argument("--grade", action="store_true", help="grade each patch (a second container)")
    parser.add_argument("--dataset", default=str(DATASET_DIR))
    parser.add_argument("--repo-cache", default=str(DEFAULT_REPO_CACHE))
    parser.add_argument("--artifacts", metavar="DIR", help="keep each tree and run log here")
    parser.add_argument("--patch-out", metavar="FILE", help="write the diff here (one task only)")
    parser.add_argument("--json", metavar="FILE", help="write the full run records here")
    parser.add_argument("--state-root", default=str(DEFAULT_STATE_ROOT), help="where checkpoints go")
    parser.add_argument(
        "--no-checkpoints", action="store_true", help="do not checkpoint each turn"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue each task from its latest checkpoint instead of starting over",
    )
    parser.add_argument(
        "--replay",
        action="store_true",
        help="use the oracle agent (replays the known fix) instead of a model -- spends nothing",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print what would run, then stop -- no container, no API call",
    )
    parser.add_argument("--quiet", action="store_true", help="silence the sandbox/tool log lines")
    return parser


def _silence_logs() -> None:
    for name in ("sandbox", "sandbox.docker", "agent.tools", "agent.run", "evaluation"):
        logging.getLogger(name).setLevel(logging.CRITICAL)


def _load_agent_config(args) -> AgentConfig:
    path = Path(args.config)
    config = load_config(path) if path.exists() else AgentConfig()
    if args.model:
        config.model = args.model
    if args.max_turns is not None:
        config.max_turns = args.max_turns
    # Also off for the oracle: it is promised to spend nothing, a handoff would
    # build a real client, and a script has no answer to being sent back.
    if args.no_escalation or args.replay:
        config.escalation = replace(config.escalation, enabled=False)
    if args.no_repair or args.replay:
        config.repair = replace(config.repair, enabled=False)
    if args.no_restart or args.replay:
        config.restart = replace(config.restart, enabled=False)
    return config


def _money(value: Optional[float]) -> str:
    # Never print 0.00 for an unpriced model: unknown and free are not the same
    # claim, and one of them would quietly become a number in a report.
    return f"${value:.4f}" if value is not None else "unknown (no pricing configured)"


def _describe(run: TaskRun) -> str:
    if run.infrastructure_error:
        return f"  !! infrastructure: {run.infrastructure_error[:160]}"
    agent = run.agent
    lines = [
        f"  stop      {agent.stop_reason.value}"
        + (f" -- {agent.error[:100]}" if agent.error else ""),
        f"  turns     {agent.turns}/{run.model}"
        f"  tools {len(agent.tool_calls)}"
        f"  tokens {total_tokens(run.usage)}"
        f"  cost {_money(run.cost_usd)}",
    ]
    for step in run.rollbacks:
        lines.append(
            f"  rebuilt   container lost at turn {step['from_turn']}, back to turn {step['to_turn']}"
            + (f" -- {step['error'][:100]}" if step["error"] else "")
        )
    for step in run.escalations:
        lines.append(
            f"  escalated {step['from_model']} -> {step['to_model']} at turn {step['at_turn']}"
            f" ({step['reason']}), {_money(step['cost_usd'])} spent before it"
        )
    for step in run.repairs:
        what = f"{len(step['failures'])} failing test(s)" if step["failures"] else "failed"
        lines.append(f"  sent back at turn {step['at_turn']}: `{step['command']}` {what}")
    for step in run.restarts:
        lines.append(f"  restarted {step['model']} at turn {step['at_turn']} ({step['reason']}), files kept")
    if run.verification is not None:
        lines.append(
            "  checked   public tests pass"
            if run.verification.passed
            else f"  checked   `{run.verification.command}` still fails"
        )
    if agent.summary:
        lines.append(f"  said      {agent.summary.strip()[:160]}")
    if agent.retries:
        kinds = sorted({entry.get("failure", "?") for entry in agent.retries})
        waited = sum(entry.get("delay_s", 0.0) for entry in agent.retries)
        lines.append(
            f"  retried   {len(agent.retries)}x ({', '.join(kinds)}), {waited:.1f}s waited"
        )
    if agent.interventions:
        reasons = sorted({entry.get("reason", "?") for entry in agent.interventions})
        lines.append(f"  told      {len(agent.interventions)}x ({', '.join(reasons)})")
    if run.patch is not None:
        lines.append(
            f"  patch     {len(run.patch.files)} file(s), "
            f"+{run.patch.lines_added}/-{run.patch.lines_deleted}, {run.patch.sha256[:12]}"
        )
    if run.resumed_from:
        lines.append(f"  resumed   from checkpoint {run.resumed_from}")
    if run.checkpoint_id:
        lines.append(f"  saved     latest checkpoint {run.checkpoint_id}")
    if run.evaluation is not None:
        lines.append(f"  -> {run.evaluation.outcome.value.upper()}")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.quiet:
        _silence_logs()

    if not args.task_ids and not args.all:
        print("give one or more task_ids, or --all", file=sys.stderr)
        return 2

    agent_config = _load_agent_config(args)
    errors = validate_config(agent_config)
    if errors:
        for error in errors:
            print(f"config: {error}", file=sys.stderr)
        return 2

    tasks = []
    for task_dir in discover_task_dirs(Path(args.dataset)):
        task = load_task(task_dir)
        if args.all or task.task_id in args.task_ids:
            tasks.append((task, task_dir))

    unknown = set(args.task_ids) - {task.task_id for task, _ in tasks}
    if unknown:
        print(f"no such task_id: {', '.join(sorted(unknown))}", file=sys.stderr)
        return 2
    if not tasks:
        print(f"no tasks found in {args.dataset}", file=sys.stderr)
        return 2
    if args.patch_out and len(tasks) > 1:
        print("--patch-out writes one diff; name exactly one task_id", file=sys.stderr)
        return 2

    store = None if args.no_checkpoints else CheckpointStore(Path(args.state_root))
    agent_name = "the oracle agent (replay)" if args.replay else agent_config.model
    print(
        f"model {agent_name}  max_turns {agent_config.max_turns}  "
        f"max_tokens {agent_config.max_tokens}  "
        f"budget {_money(agent_config.max_cost_usd) if agent_config.max_cost_usd else 'none'}  "
        f"checkpoints {args.state_root if store else 'off'}"
    )
    # Said up front because it changes what a run can cost.
    above = agent_config.models_above() if store else []
    print(f"if stuck, escalates to {' -> '.join(above) if above else 'nothing'}")
    repairs = agent_config.repair.max_repairs if store and agent_config.repair.enabled else 0
    print(f"if its work fails the public tests, sent back up to {repairs} time(s)")
    restarts = agent_config.restart.max_restarts if store and agent_config.restart.enabled else 0
    print(f"if nothing else helps, starts over up to {restarts} time(s)")
    for task, _ in tasks:
        print(f"  would run {task.task_id} [{task.category.value}] in {task.resource_limit.to_sandbox_config().image}")
    if args.dry_run:
        print("\ndry run: nothing was started")
        return 0

    if args.resume and store is None:
        print("--resume needs checkpoints; drop --no-checkpoints", file=sys.stderr)
        return 2

    client = None
    if not args.replay:
        # Before any container: a bad key or a mistyped model id should cost
        # seconds, not the minutes it takes to build an environment first.
        client = ModelClient(agent_config)
        try:
            client.preflight()
            # The rest of the ladder too: a bad id there would otherwise surface
            # only once a run was already stuck and paid for.
            for model in above:
                ModelClient(replace(agent_config, model=model)).preflight()
        except ModelError as exc:
            print(f"\ncannot reach the model: {exc}", file=sys.stderr)
            print(
                f"set {API_KEY_NAME} in this shell, or run `ant auth login`; "
                "the key is used host-side only and never enters the container",
                file=sys.stderr,
            )
            return 2
        print("credentials and model id check out")

    config = RunConfig(
        repo_cache=Path(args.repo_cache),
        artifacts_dir=Path(args.artifacts) if args.artifacts else None,
        grade=args.grade,
        quiet=args.quiet,
    )

    repos: dict = {}
    runs: List[TaskRun] = []
    for task, task_dir in tasks:
        if task.repository not in repos:
            commits = [t.commit for t, _ in tasks if t.repository == task.repository]
            if args.replay:
                commits += [t.reference_commit for t, _ in tasks if t.repository == task.repository]
            repos[task.repository] = ensure_repo(
                task.repository, Path(args.repo_cache), commits, quiet=args.quiet
            )
        repo = repos[task.repository]

        resume_from = None
        if args.resume:
            resume_from = store.latest(task.task_id)
            if resume_from is None:
                print(f"\n=== {task.task_id}: nothing checkpointed to resume from", file=sys.stderr)
                continue
            # Asking to resume something that is already over is a mistake at the
            # keyboard, not a broken harness, and must not be counted as one.
            refusal = resume_from.resumable
            if refusal:
                print(f"\n=== {task.task_id}: {refusal}", file=sys.stderr)
                continue

        print(f"\n=== {task.task_id}  [{task.category.value}]")
        run = run_task_with_recovery(
            task,
            task_dir,
            client=ScriptedClient(replay_fix(task, repo), agent_config) if args.replay else client,
            max_rollbacks=args.max_rollbacks if args.max_rollbacks is not None else MAX_ROLLBACKS,
            agent_config=agent_config,
            repo=repo,
            config=config,
            store=store,
            resume_from=resume_from,
        )
        runs.append(run)
        print(_describe(run))

    if not runs:
        return 2

    if args.patch_out and runs[0].patch is not None:
        Path(args.patch_out).write_text(runs[0].patch.text, encoding="utf-8")
        print(f"\nwrote {args.patch_out}")

    if args.json:
        Path(args.json).write_text(
            json.dumps([run.to_dict() for run in runs], indent=2), encoding="utf-8"
        )
        print(f"wrote {args.json}")

    broken = [run for run in runs if run.infrastructure_error]
    if broken:
        print(f"\n{len(broken)}/{len(runs)} run(s) failed for infrastructure reasons")
    # A non-zero exit means the harness broke, never that the agent failed the
    # task: "the model could not solve it" is a result, not an error.
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
