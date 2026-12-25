"""Agent configuration: the model and budgets a run uses, not the task it solves."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from Recovery.context import ContextPolicy, validate_context_policy
from Recovery.escalation import EscalationPolicy, validate_escalation_policy
from Recovery.repair import RepairPolicy, validate_repair_policy
from Recovery.restart import RestartPolicy, validate_restart_policy
from Recovery.retry import RetryPolicy, validate_policy

from .pricing import ModelPricing

DEFAULT_MODEL = "claude-opus-5"
CONFIG_FILENAME = "agent_config.yaml"


#: Adaptive thinking is the only on-mode on the current models; `budget_tokens`
#: is rejected by them. "off" omits the parameter's on-mode entirely.
THINKING_MODES = ("adaptive", "off")
#: output_config.effort. Unsupported on Haiku 4.5, which rejects the field.
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
#: Model prefixes that reject both adaptive thinking and `effort`; the client
#: leaves those fields out for them.
NO_ADAPTIVE_OR_EFFORT = ("claude-haiku-4-5",)


@dataclass
class AgentConfig:
    model: str = DEFAULT_MODEL
    # Output cap per request. A turn cut off here is thrown away, so leave room.
    max_tokens: int = 16000
    # Whether the model thinks before answering, and how deeply.
    thinking: str = "adaptive"
    effort: str = "high"
    # Hard stop on loop iterations. Also the denominator Phase 5's kill/resume
    # experiment uses for "10% of expected execution" -- see plan.md Phase 5.
    max_turns: int = 40
    # Budgets for the whole run, separate from max_turns. None means unbounded.
    max_total_tokens: Optional[int] = None
    max_cost_usd: Optional[float] = None
    # Per-request timeout, in seconds.
    request_timeout: float = 120.0
    # Retries for timeouts, dropped connections and rate limits (Strategy A).
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    # What the agent is told about bad tool calls and loops (Strategy B).
    context: ContextPolicy = field(default_factory=ContextPolicy)
    # Which stronger model takes over from a stuck agent (Strategy D).
    escalation: EscalationPolicy = field(default_factory=EscalationPolicy)
    # Whether finished work is checked, and how often it is sent back (Strategy E).
    repair: RepairPolicy = field(default_factory=RepairPolicy)
    # Whether a run nothing above could save is started over with its files
    # kept (Recovery Strategy F).
    restart: RestartPolicy = field(default_factory=RestartPolicy)
    # Token rates by model id. A missing model reports an unknown cost, not zero.
    pricing: Dict[str, ModelPricing] = field(default_factory=dict)

    @property
    def takes_adaptive_and_effort(self) -> bool:
        return not self.model.startswith(NO_ADAPTIVE_OR_EFFORT)

    def pricing_for_model(self) -> Optional[ModelPricing]:
        return self.pricing.get(self.model)

    def models_above(self) -> List[str]:
        """Every model this run could escalate to, weakest first."""
        ladder = self.escalation.ladder
        if not self.escalation.enabled or self.model not in ladder:
            return []
        return ladder[ladder.index(self.model) + 1 :]

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "thinking": self.thinking,
            "effort": self.effort,
            "max_turns": self.max_turns,
            "max_total_tokens": self.max_total_tokens,
            "max_cost_usd": self.max_cost_usd,
            "request_timeout": self.request_timeout,
            "retry": self.retry.to_dict(),
            "context": self.context.to_dict(),
            "escalation": self.escalation.to_dict(),
            "repair": self.repair.to_dict(),
            "restart": self.restart.to_dict(),
            "pricing": {name: rates.to_dict() for name, rates in self.pricing.items()},
        }

    @classmethod
    def from_dict(cls, data: dict) -> "AgentConfig":
        data = data or {}
        return cls(
            model=str(data.get("model", DEFAULT_MODEL)),
            max_tokens=int(data.get("max_tokens", 16000)),
            thinking=str(data.get("thinking", "adaptive")),
            effort=str(data.get("effort", "high")),
            max_turns=int(data.get("max_turns", 40)),
            max_total_tokens=(
                int(data["max_total_tokens"])
                if data.get("max_total_tokens") is not None
                else None
            ),
            max_cost_usd=(
                float(data["max_cost_usd"]) if data.get("max_cost_usd") is not None else None
            ),
            request_timeout=float(data.get("request_timeout", 120.0)),
            retry=RetryPolicy.from_dict(data.get("retry")),
            context=ContextPolicy.from_dict(data.get("context")),
            escalation=EscalationPolicy.from_dict(data.get("escalation")),
            repair=RepairPolicy.from_dict(data.get("repair")),
            restart=RestartPolicy.from_dict(data.get("restart")),
            pricing={
                name: ModelPricing.from_dict(rates)
                for name, rates in (data.get("pricing") or {}).items()
            },
        )


def validate_config(config: AgentConfig) -> List[str]:
    """Human-readable errors, mirroring Tasks.schema.validate_task's shape."""
    errors: List[str] = []
    if not config.model:
        errors.append("model must be set")
    if config.max_tokens <= 0:
        errors.append(f"max_tokens must be positive, got {config.max_tokens}")
    if config.thinking not in THINKING_MODES:
        errors.append(
            f"thinking must be one of {', '.join(THINKING_MODES)}, got {config.thinking!r}"
        )
    if config.effort and config.effort not in EFFORT_LEVELS:
        errors.append(
            f"effort must be one of {', '.join(EFFORT_LEVELS)}, got {config.effort!r}"
        )
    if config.max_turns <= 0:
        errors.append(f"max_turns must be positive, got {config.max_turns}")
    if config.max_total_tokens is not None and config.max_total_tokens <= 0:
        errors.append(
            f"max_total_tokens must be positive when set, got {config.max_total_tokens}"
        )
    if config.max_cost_usd is not None:
        if config.max_cost_usd <= 0:
            errors.append(f"max_cost_usd must be positive when set, got {config.max_cost_usd}")
        elif config.pricing_for_model() is None:
            # The budget would never trigger: cost is unknown without rates.
            errors.append(
                f"max_cost_usd is set but no pricing is configured for model "
                f"'{config.model}'; add it under `pricing` or unset the budget"
            )
        else:
            # Same problem one handoff later: the budget would stop being
            # enforceable the moment an unpriced model took over.
            unpriced = [m for m in config.models_above() if m not in config.pricing]
            if unpriced:
                errors.append(
                    f"max_cost_usd is set but the escalation ladder can reach "
                    f"{', '.join(unpriced)}, which has no pricing configured"
                )
    if config.request_timeout <= 0:
        errors.append(f"request_timeout must be positive, got {config.request_timeout}")
    errors += [f"retry: {error}" for error in validate_policy(config.retry)]
    errors += [f"context: {error}" for error in validate_context_policy(config.context)]
    errors += [f"escalation: {error}" for error in validate_escalation_policy(config.escalation)]
    errors += [f"repair: {error}" for error in validate_repair_policy(config.repair)]
    errors += [f"restart: {error}" for error in validate_restart_policy(config.restart)]
    return errors


def load_config(path: Path) -> AgentConfig:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no agent config at {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return AgentConfig.from_dict(data)


def save_config(config: AgentConfig, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config.to_dict(), f, sort_keys=False)
