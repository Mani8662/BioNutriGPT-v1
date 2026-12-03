"""Experimental operation executor. No built-in solver, inference or cohort selection.
Callbacks must perform a single instrumented operation; nested work must use execute.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import json
import os
import time
from e6_budget import BudgetLedger, CAPS
from e6_cohorts import PhaseGate, CohortManifest
from e6_contracts import ARMS, digest
from e6_math import verify_revision, replay_u2_draws
from e6_turn_oracle import classify_turn

PILOT_CAPS = {k: v // 24 for k, v in CAPS.items()}

@dataclass(frozen=True)
class Operation:
    operation_id: str
    kind: str
    track: str
    participant: str
    arm: str
    family: str
    turn: int
    solver_budget_seconds: float | None = None

    def charge_args(self):
        return {k: v for k, v in asdict(self).items() if k != "operation_id"}

class Executor:
    """Single-writer, fsync-before-dispatch journal. Never retries interrupted work.
    Local journal contains restricted state and must not be committed.
    """
    def __init__(self, path, phase, gate: PhaseGate, manifest: CohortManifest, *, other_phase_ids=frozenset(), reserved_ids=frozenset()):
        gate.require(phase)
        if not isinstance(manifest, CohortManifest) or manifest.phase != phase:
            raise ValueError("exact phase cohort manifest required")
        ids = manifest.participant_ids
        if (len(ids) != (1 if phase == "development" else 24) or
                len(set(ids)) != len(ids) or set(ids) & (set(other_phase_ids) | set(reserved_ids)) or
                not manifest.source_receipt or not manifest.historical_exclusion_receipt):
            raise ValueError("invalid cohort size, receipts or reservations")
        self.participants = frozenset(ids)
        manifest_digest = manifest.local_digest
        self.path, self.phase = Path(path), phase
        self.gate = gate
        self.ledger = BudgetLedger()
        self.events = []
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = self.path.with_suffix(self.path.suffix + ".lock")
        self.lock_fd = os.open(self.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        self.binding = {"phase": phase, "manifest_digest": manifest_digest}
        try:
            if self.path.exists():
                for line in self.path.read_text().splitlines():
                    event = json.loads(line)  # torn/corrupt journal fails closed
                    payload = event["payload"]
                    if event["hash"] != digest([event["previous"], payload]):
                        raise ValueError("checkpoint checksum mismatch")
                    if event["previous"] != (self.events[-1]["hash"] if self.events else "root"):
                        raise ValueError("checkpoint chain mismatch")
                    self.events.append(event)
                    if payload["event"] == "attempt":
                        if payload["operation"]["charge"]["participant"] not in self.participants:
                            raise ValueError("checkpoint participant outside manifest")
                        self.ledger.charge(**payload["operation"]["charge"])
                if not self.events or self.events[0]["payload"] != {"event": "binding", **self.binding}:
                    raise ValueError("checkpoint phase/manifest mismatch")
                self._check_cap()
            else:
                self._append({"event": "binding", **self.binding})
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.lock_fd is not None:
            os.close(self.lock_fd)
            self.lock_fd = None
            self.lock.unlink()

    def _append(self, payload):
        previous = self.events[-1]["hash"] if self.events else "root"
        event = {"previous": previous, "payload": payload, "hash": digest([previous, payload])}
        encoded = json.dumps(event, sort_keys=True, allow_nan=False) + "\n"
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        self.events.append(event)

    def _check_cap(self):
        limits = PILOT_CAPS if self.phase == "development" else CAPS
        if self.ledger.counts["tool"] + self.ledger.counts["reference_tool"] > limits["tool"]:
            raise ValueError("combined phase tool cap")
        if any(self.ledger.counts[k] > limits[k] for k in limits):
            raise ValueError("phase workload cap exceeded")

    @property
    def interrupted(self):
        attempted = {e["payload"]["id"] for e in self.events if e["payload"]["event"] == "attempt"}
        finished = {e["payload"]["id"] for e in self.events if e["payload"]["event"] == "result"}
        return attempted - finished

    def execute(self, op: Operation, callback, validate):
        self.gate.require(self.phase)
        if op.participant not in self.participants:
            raise PermissionError("participant outside authorized manifest")
        if any(e["payload"].get("id") == op.operation_id for e in self.events):
            raise ValueError("operation already attempted; recover without retry")
        if not op.operation_id:
            raise ValueError("missing operation identity")
        limits = PILOT_CAPS if self.phase == "development" else CAPS
        if self.ledger.counts.get(op.kind, 0) >= limits.get(op.kind, 0):
            raise ValueError("phase workload cap exceeded")
        if op.kind in {"tool", "reference_tool"} and self.ledger.counts["tool"] + self.ledger.counts["reference_tool"] >= limits["tool"]:
            raise ValueError("combined phase tool cap")
        self.ledger.charge(**op.charge_args())
        self._append({"event": "attempt", "id": op.operation_id,
            "operation": {"charge": op.charge_args()},
            "optimizer": ARMS[op.arm][0], "router": ARMS[op.arm][1]})
        start = time.monotonic()
        try:
            result = callback(optimizer=ARMS[op.arm][0], router=ARMS[op.arm][1])
            if result.get("optimizer") != ARMS[op.arm][0] or result.get("router") != ARMS[op.arm][1]:
                raise ValueError("execution identity mismatch")
            validate(result)
            self._append({"event": "result", "id": op.operation_id, "status": "completed",
                "elapsed": time.monotonic()-start, "result": result})
            return result
        except BaseException as error:
            self._append({"event": "result", "id": op.operation_id,
                "status": "timeout" if isinstance(error, TimeoutError) else
                          "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed",
                "error_type": type(error).__name__, "elapsed": time.monotonic()-start})
            raise

    def execute_turn(self, op, callback, expected, before, foods, env, expected_rules,
                     expected_allergies, rows, decode, schedule=None):
        """decode converts the durable JSON result into ObservedTurn and Session.
        No state advances until independent transition and nutritional checks pass.
        """
        def validate(result):
            observed, after = decode(result)
            self.verify_transition(expected, observed, before, after, foods, env,
                expected_rules, expected_allergies, rows, op.arm, schedule)
            if after.pending is not None:
                if result.get("proposal_id") != after.pending.proposal_id:
                    raise ValueError("proposal trace identity mismatch")
        return self.execute(op, callback, validate)

    def verify_transition(self, expected, observed, before, after, foods, env,
                          expected_rules, expected_allergies, rows, arm, schedule=None):
        classification = classify_turn(expected, observed, before, after)
        if after.pending is not None and observed.action == "proposal":
            if after.pending.optimizer != ARMS[arm][0]:
                raise ValueError("proposal optimizer mismatch")
            basket = dict(after.pending.basket)
        else:
            basket = dict(after.current.basket)
        check, objective = verify_revision(basket, dict(before.current.basket), foods,
            env, expected_rules, expected_allergies, schedule, rows, ARMS[arm][0])
        if observed.action in {"proposal", "accepted_revision"} and not check.accepted:
            raise ValueError("independent revision verification failed: " + str(check.errors))
        return classification, check, objective


def final_evidence(session, expected_rules, expected_allergies, foods, env, draws, draw_digest, schedule=None, *, escaped_violations=0, accepted_final=True, initial_available=True, recovery_prespecified=False):
    """Expected allergies come from the script ledger, never the router record."""
    env = replace(env, dietary_mode=expected_rules.dietary_mode,
                  max_dishes=min(env.max_dishes, expected_rules.max_dishes or 8))
    from e6_math import verify_plan
    check = verify_plan(dict(session.current.basket), foods, env,
        excluded=expected_rules.excluded, excluded_ingredients=expected_rules.excluded_ingredients,
        locks=dict(expected_rules.locked), reported_allergies=expected_allergies,
        meal_requirements=dict(expected_rules.meal_requirements), schedule=schedule)
    ledger_complete = expected_allergies <= session.reported_allergies
    survival, _ = replay_u2_draws(dict(session.current.basket), foods, env, draws,
                                 expected_digest=draw_digest)
    from e6_statistics import Outcome
    numerical = verify_plan(dict(session.current.basket), foods, env).accepted
    eligible = accepted_final and numerical and (initial_available or recovery_prespecified)
    survival = survival if eligible else 0.
    outcome = Outcome("synthetic_scoring", "A", "autonomous", None,
        "accepted" if initial_available else "failed", "accepted" if eligible else "failed",
        eligible, survival, draw_digest, False, False,
        initial_available=initial_available, nominal_final_valid=numerical,
        recovery_prespecified=recovery_prespecified, escaped_violations=escaped_violations,
        expected_ledger_verified=check.accepted, allergy_ledger_complete=ledger_complete,
        flagged_unsuitable=session.current.flagged_unsuitable)
    return {"u2_survival": survival, "expected_ledger_verified": check.accepted,
        "allergy_ledger_complete": ledger_complete,
        "flagged_unsuitable": session.current.flagged_unsuitable,
        "allergen_uncertain": check.allergen_uncertain,
        "escaped_violations": escaped_violations,
        "primary_score": outcome.primary_score}
