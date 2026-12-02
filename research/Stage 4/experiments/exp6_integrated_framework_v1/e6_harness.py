"""Injected E6 factorial harness interfaces. Import and tests never run a solver."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from e6_contracts import ARMS, PlanState, Restrictions, Session, digest
from e6_scenarios import Scenario


@dataclass(frozen=True)
class SolveOutcome:
    status: str
    basket: tuple[tuple[str, int], ...] | None
    solver_calls: int
    elapsed_seconds: float
    objective: float | None = None


@dataclass(frozen=True)
class RoutedAction:
    action: str
    arguments: Mapping[str, object]
    tool_calls: tuple[str, ...] = ()


@dataclass(frozen=True)
class MatchedContext:
    participant_key: str
    mode: str
    stage2_digest: str
    catalog_digest: str
    constraint_digest: str
    scenario_digest: str
    u2_draw_digest: str
    tool_digest: str
    guardrail_digest: str
    solver_options_digest: str


def assert_matched_contexts(contexts: Mapping[str, MatchedContext]) -> None:
    if set(contexts) != set(ARMS) or len(set(contexts.values())) != 1:
        raise ValueError("comparator mismatch")


def assert_tool_parity(tool_schemas: Mapping[str, Sequence[str]],
                       guardrail_signatures: Mapping[str, str]) -> None:
    if set(tool_schemas) != set(ARMS) or set(guardrail_signatures) != set(ARMS):
        raise ValueError("incomplete arm inventory")
    if len({tuple(sorted(v)) for v in tool_schemas.values()}) != 1:
        raise ValueError("unmatched tool capabilities")
    if len(set(guardrail_signatures.values())) != 1:
        raise ValueError("unmatched invariant guardrails")


class OptimizerAdapter:
    """Use the assigned optimizer for initial and every attempted revision."""

    def __init__(self, solve: Callable[..., SolveOutcome]) -> None:
        self._solve = solve

    def initial(self, arm: str, stage2: object, catalog: object,
                restrictions: Restrictions, budget_seconds: float) -> SolveOutcome:
        return self._call(arm, stage2, catalog, restrictions, {}, budget_seconds)

    def revision(self, arm: str, stage2: object, catalog: object,
                 state: PlanState, restrictions: Restrictions,
                 budget_seconds: float) -> SolveOutcome:
        previous = dict(state.basket)
        return self._call(arm, stage2, catalog, restrictions, previous, budget_seconds)

    def _call(self, arm: str, stage2: object, catalog: object,
              restrictions: Restrictions, previous: Mapping[str, int],
              budget_seconds: float) -> SolveOutcome:
        if arm not in ARMS or budget_seconds <= 0:
            raise ValueError("invalid arm or budget")
        optimizer = ARMS[arm][0]
        result = self._solve(optimizer=optimizer, stage2=stage2, catalog=catalog,
                             restrictions=restrictions, previous=previous,
                             change_penalty=.35 if previous else 0.,
                             budget_seconds=budget_seconds)
        if result.solver_calls not in (0, 1):
            raise ValueError("unexpected solver-call count")
        return result


def route_turn(arm: str, message: str, visible_state: Session,
               tool_schemas: tuple[str, ...],
               route: Callable[..., RoutedAction]) -> RoutedAction:
    if arm not in ARMS:
        raise ValueError("invalid arm")
    # Both architectures receive the same tool schemas and state projection;
    # the routing policy alone differs. Neither route may commit directly.
    action = route(router=ARMS[arm][1], message=message,
                   state=visible_state, tools=tool_schemas)
    if action.action == "commit":
        raise ValueError("router cannot commit without explicit acceptance")
    return action


def classify_turn(expected: str, observed: str, before: Session, after: Session) -> str:
    if observed == "refusal" and expected in {"propose", "accept"}:
        if before != after:
            raise ValueError("refusal changed state")
        return "invalid_refusal"
    if observed == "failed_optimization":
        if before != after:
            raise ValueError("failed optimization changed state")
        return "failed_optimization"
    if expected in {"medical_refusal", "infeasible_request"} and observed == "refusal":
        if before != after:
            raise ValueError("refusal changed state")
        return "valid_refusal"
    if observed == "proposal":
        if before.current != after.current or after.pending is None:
            raise ValueError("proposal committed or missing")
        return "valid_proposal"
    if observed == "accepted_revision":
        if after.current.version <= before.current.version or after.pending is not None:
            raise ValueError("invalid acceptance transition")
        return "accepted_revision"
    if before.current == after.current:
        return "preserved_unchanged_state"
    raise ValueError("unclassified state change")


def controlled_inputs(scenarios: Sequence[Scenario],
                      reference_states: Mapping[tuple[str, int], PlanState],
                      arms: Sequence[str] = tuple(ARMS)) -> tuple[tuple[str, Scenario, int, str], ...]:
    """Return replay manifest with identical reference state for each arm/turn."""
    if set(arms) != set(ARMS):
        raise ValueError("incomplete arm list")
    out = []
    for scenario in scenarios:
        for index, _ in enumerate(scenario.actions):
            key = (scenario.family, index)
            if key not in reference_states:
                raise ValueError("missing canonical reference state")
            state_digest = reference_states[key].digest
            for arm in arms:
                out.append((arm, scenario, index, state_digest))
    return tuple(out)


def autonomous_initials(initial_by_arm: Mapping[str, PlanState | None]) -> Mapping[str, PlanState | None]:
    """Keep optimizer-specific initial baskets; do not substitute a shared state."""
    if set(initial_by_arm) != set(ARMS):
        raise ValueError("missing initial plan or failure record")
    # None is an explicit initial-plan failure; it remains in all denominators.
    for state in initial_by_arm.values():
        if state is not None and not state.digest:
            raise ValueError("invalid initial state")
    return initial_by_arm
