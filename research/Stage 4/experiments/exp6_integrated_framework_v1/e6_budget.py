"""Fail-closed E6 computational accounting; no expensive operation."""
from __future__ import annotations
from dataclasses import dataclass, field
from e6_contracts import ARMS
from e6_scenarios import SCRIPTS

CAPS = {
    "assigned_controlled": 672,
    "assigned_autonomous": 672,
    "initial": 48,
    "reference": 144,
    "oracle": 120,
    "diagnostic": 0,
    "qwen": 8160,
    "tool": 16320,
    "reference_tool": 2040,
}
MILP_KINDS = frozenset({"assigned_controlled", "assigned_autonomous",
                       "initial", "reference", "oracle", "diagnostic"})


@dataclass
class BudgetLedger:
    counts: dict[str, int] = field(default_factory=lambda: {k: 0 for k in CAPS})
    turn_counts: dict[tuple[str, str, str, str, int, str], int] = field(default_factory=dict)
    dialogue_counts: dict[tuple[str, str, str], int] = field(default_factory=dict)
    scenario_counts: dict[tuple[str, str, str, str], int] = field(default_factory=dict)
    initial_keys: set[tuple[str, str]] = field(default_factory=set)
    reference_keys: set[tuple[str, str, int]] = field(default_factory=set)
    oracle_keys: set[tuple[str, str, str | None]] = field(default_factory=set)

    def charge(self, kind: str, *, track: str, participant: str, arm: str,
               family: str, turn: int, solver_budget_seconds: float | None = None) -> None:
        if (kind not in CAPS or track not in {"controlled", "autonomous"} or
                arm not in ARMS or family not in SCRIPTS or
                not 0 <= turn < len(SCRIPTS[family]) or not participant):
            raise ValueError("invalid workload event")
        if kind == "qwen" and ARMS[arm][1] != "guarded_qwen":
            raise ValueError("Qwen call in deterministic arm")
        if kind in MILP_KINDS and (
                solver_budget_seconds is None or not 0 < solver_budget_seconds <= 5.):
            raise ValueError("MILP call exceeds prespecified five-second cap")
        if kind == "assigned_controlled" and track != "controlled":
            raise ValueError("wrong assigned-solve track")
        if kind == "assigned_autonomous" and track != "autonomous":
            raise ValueError("wrong assigned-solve track")
        if kind in {"assigned_controlled", "assigned_autonomous"} and (
                SCRIPTS[family][turn] not in {"propose", "infeasible_request"}):
            raise ValueError("solve on non-revision turn")
        initial_key = (participant, ARMS[arm][0])
        reference_key = (participant, family, turn)
        oracle_key = (participant, family, None if track == "controlled" else arm)
        if kind == "initial" and initial_key in self.initial_keys:
            raise ValueError("duplicate optimizer-specific initial solve")
        if kind == "reference" and (
                SCRIPTS[family][turn] != "propose" or reference_key in self.reference_keys):
            raise ValueError("duplicate or misplaced reference solve")
        if kind == "oracle" and (
                family != "infeasible_medical" or turn != 0 or
                oracle_key in self.oracle_keys):
            raise ValueError("duplicate or misplaced infeasibility oracle")
        tkey = (track, participant, arm, family, turn, kind)
        dkey = (track, participant, arm)
        skey = (track, participant, arm, family)
        turn_count = self.turn_counts.get(tkey, 0) + 1
        if kind in {"assigned_controlled", "assigned_autonomous"} and turn_count > 1:
            raise ValueError("more than one assigned solve per turn")
        if kind in {"qwen", "tool", "reference_tool"} and turn_count > 5:
            raise ValueError("per-turn model/tool cap")
        dialogue_count = self.dialogue_counts.get(dkey, 0) + int(
            kind in {"assigned_controlled", "assigned_autonomous"})
        if dialogue_count > 7:
            raise ValueError("dialogue revision cap")
        scenario_count = self.scenario_counts.get(skey, 0) + int(
            kind in {"assigned_controlled", "assigned_autonomous"})
        scenario_max = SCRIPTS[family].count("propose") + SCRIPTS[family].count("infeasible_request")
        if scenario_count > scenario_max:
            raise ValueError("scenario revision cap")
        if kind in {"tool", "reference_tool"} and self.counts["tool"] + self.counts["reference_tool"] + 1 > CAPS["tool"]:
            raise ValueError("combined reference/evaluated tool cap")
        if self.counts[kind] + 1 > CAPS[kind]:
            raise ValueError("global kind cap")
        milp_total = sum(self.counts[k] for k in MILP_KINDS) + int(kind in MILP_KINDS)
        if milp_total > 1656:
            raise ValueError("global MILP cap")
        self.counts[kind] += 1
        self.turn_counts[tkey] = turn_count
        self.dialogue_counts[dkey] = dialogue_count
        self.scenario_counts[skey] = scenario_count
        if kind == "initial":
            self.initial_keys.add(initial_key)
        if kind == "reference":
            self.reference_keys.add(reference_key)
        if kind == "oracle":
            self.oracle_keys.add(oracle_key)

    @property
    def milp_calls(self) -> int:
        return sum(self.counts[k] for k in MILP_KINDS)
