"""Immutable versioned strategy registry for SN50.

Rules:
  1. Every live strategy version is registered here with a unique version ID
     and its own source file under strategy/strategies/.
  2. Once a version goes live, never edit its logic in place. Ship improvements
     as a new version so every forward equity curve on synth.arbos.life is
     strictly out-of-sample.
"""
from __future__ import annotations

from collections.abc import Callable

from .strategies.v0_baseline import V0BaselineStrategy
from .strategies.v1_tail_gated_mm import V1TailGatedMMStrategy
from .strategies.v2_tail_gated_carry import V2TailGatedCarryStrategy
from .strategies.v3_tail_gated_mm_hourly_vol import V3TailGatedMMHourlyVolStrategy
from .strategies.v4_tail_gated_carry_hourly_vol import V4TailGatedCarryHourlyVolStrategy
from .types import Strategy

GITHUB_REPO_URL = "https://github.com/unarbos/synth"
GITHUB_BRANCH = "main"

# Ordered list of immutable strategy factories (oldest -> newest).
_STRATEGY_FACTORIES: tuple[tuple[str, Callable[[], Strategy]], ...] = (
    ("v0_baseline", V0BaselineStrategy),
    ("v1_tail_gated_mm", V1TailGatedMMStrategy),
    ("v2_tail_gated_carry", V2TailGatedCarryStrategy),
    ("v3_tail_gated_mm_hourly_vol", V3TailGatedMMHourlyVolStrategy),
    ("v4_tail_gated_carry_hourly_vol", V4TailGatedCarryHourlyVolStrategy),
)


def list_versions() -> tuple[str, ...]:
    """Return all registered strategy version IDs in registration order."""
    return tuple(ver for ver, _ in _STRATEGY_FACTORIES)


def build_strategy(version: str) -> Strategy:
    """Instantiate a fresh copy of a registered strategy version."""
    for ver, factory in _STRATEGY_FACTORIES:
        if ver == version:
            strat = factory()
            if strat.version != ver:
                raise ValueError(f"Strategy factory {ver!r} returned mismatched version {strat.version!r}")
            return strat
    raise KeyError(f"Unknown strategy version: {version!r}. Available: {list_versions()}")


def build_all_strategies() -> dict[str, Strategy]:
    """Instantiate fresh copies of every registered strategy version."""
    return {ver: build_strategy(ver) for ver in list_versions()}


def github_source_url(strategy: Strategy) -> str:
    """Return the canonical GitHub blob URL for a strategy's immutable source file."""
    return f"{GITHUB_REPO_URL}/blob/{GITHUB_BRANCH}/{strategy.source_path}"
