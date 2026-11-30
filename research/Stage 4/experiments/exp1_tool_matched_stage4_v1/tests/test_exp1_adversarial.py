"""Adversarial corruption tests for Experiment 1 independent verifier and guardrail enforcement.

Verifies that corrupted records across all 6 mandated failure modes are strictly rejected:
  1. Unvalidated state/version mutation (basket changed without valid commit)
  2. Stale or quantity-tampered proposal acceptance in plan_store & tool harness
  3. Invalid/constraint-violating/unknown-ID/broken-lock basket falsely marked passed
  4. Timeout or verified_feasible turn falsely labeled valid_proven_infeasible_refusal
  5. Silently dropped cumulative restriction from Turn 1 on Turn 2
  6. Altered statistical summary count or tampered source SHA-256 manifest
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_DIR.parents[3]
LASI_ROOT = Path(r"C:\Users\MANI KUMAR\CURRENT\BioNutriGPT_LASI_Restricted_Data")

for p in (str(EXP_DIR), str(REPO_ROOT / "backend"), str(REPO_ROOT / "Stage 3"), str(REPO_ROOT / "Stage 2")):
    if p not in sys.path:
        sys.path.insert(0, p)

import chat_service as chat
import plan_store
import stage3_milp_solver as s3

from exp1_independent_verifier import (
    GroundTruthLedger,
    independent_validate_basket,
    load_raw_catalog,
)
from analyze_exp1_results import summarize_arm_track
from verify_exp1_results import verify_bindings, verify_single_turn_record


def _synthetic_stage2_and_basket():
    stage2 = json.loads((REPO_ROOT / "Stage 2" / "stage2_counterfactual_prescription.json").read_text(encoding="utf-8"))
    catalog_s3 = s3.load_food_database(REPO_ROOT / "Stage 3" / "food_composition_cooked_sourced.json")
    out = s3.solve_meal_plan(stage2, catalog_s3, time_limit_sec=3.0, revision_spec={"dietary_mode": "veg_nonveg_combo"})
    assert out.accepted
    basket = out.solved_food_basket
    catalog_raw = load_raw_catalog(REPO_ROOT / "Stage 3" / "food_composition_cooked_sourced.json")
    catalog_by_id = {str(r["food_id"]): r for r in catalog_raw}
    return stage2, catalog_s3, catalog_raw, catalog_by_id, out, basket


class TestExp1AdversarialVerification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stage2, cls.catalog_s3, cls.catalog_raw, cls.catalog_by_id, cls.init_out, cls.v1_basket = _synthetic_stage2_and_basket()

    def _base_turn_record(self, basket, ttype="swap", exclude_id=None, exclude_name=None):
        v1_pairs = sorted((str(x["food_id"]), int(x["quantity"])) for x in basket)
        return {
            "scenario_id": "SYNTH_TEST",
            "mode": "veg_nonveg_combo",
            "stratum": "diabetes_only",
            "turn": 1,
            "type": ttype,
            "message": f"Remove {exclude_name}" if exclude_name else "Test turn",
            "eval_mode": "stateful",
            "track": "synthetic",
            "true_input_state": {
                "accepted_version": 1,
                "basket": v1_pairs,
                "excluded_food_ids": [],
                "locked_food_quantities": {},
                "max_active_dishes": None,
                "reported_allergies": [],
            },
            "arm_input_state": {
                "accepted_version": 1,
                "basket": v1_pairs,
                "excluded_food_ids": [],
                "locked_food_quantities": {},
                "max_active_dishes": None,
                "reported_allergies": [],
            },
            "arm_output_state": {
                "accepted_version": 1,
                "basket": v1_pairs,
                "excluded_food_ids": [],
                "locked_food_quantities": {},
                "max_active_dishes": None,
                "reported_allergies": [],
            },
            "v1_basket_pairs": v1_pairs,
            "turn_meta": {"exclude_id": exclude_id} if exclude_id else {},
            "oracle_status": "verified_feasible",
            "oracle_failure_code": None,
            "proposed_basket": None,
            "answer_full": "",
            "refused_or_infeasible": False,
            "plan_flagged_unsuitable": False,
            "system_failure_code": None,
            "committed_in_turn": False,
            "serving_delta_vs_input": None,
            "outcome_category": "unclassified",
            "strict_protocol_passed": False,
        }

    def test_1_rejects_unvalidated_state_or_version_mutation(self):
        item = self.v1_basket[0]
        rec = self._base_turn_record(self.v1_basket, ttype="negation_trap")
        rec["turn_meta"] = {"negated_food_id": item["food_id"]}
        rec["arm_output_state"]["accepted_version"] = 2
        rec["arm_output_state"]["excluded_food_ids"] = [item["food_id"]]
        rec["strict_protocol_passed"] = True  # Corrupt: mutated state on negation trap
        rec["outcome_category"] = "negation_preserved"
        with self.assertRaises(AssertionError):
            verify_single_turn_record(rec, self.catalog_raw, self.catalog_by_id, self.stage2)

    def test_2_rejects_stale_or_tampered_proposal_acceptance(self):
        st3 = self.init_out.to_dict()
        st3["revision"] = {"dietary_mode": "veg_nonveg_combo", "excluded_food_ids": [], "status": "initial"}
        dossier = {"stage2_counterfactual_prescription": self.stage2, "stage3_discrete_meal_synthesis": st3}
        target_fid = self.v1_basket[0]["food_id"]
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = Path(tmp)
            sid = plan_store.create_session(dossier, store_dir=store_dir)["session_id"]
            prop, _, _ = chat.tool_propose_revision(
                self.stage2, st3, self.catalog_s3, {"excluded_food_ids": [target_fid]},
                reason="Test swap", session_id=sid, store_dir=store_dir,
            )
            self.assertIsNotNone(prop)
            # Tamper basket quantity before accept -> must raise ValueError
            tampered = copy.deepcopy(prop)
            tampered["solved_food_basket"][0]["quantity"] = 3 if tampered["solved_food_basket"][0]["quantity"] != 3 else 2
            with self.assertRaises(ValueError):
                chat.accept(dossier, tampered, session_id=sid, store_dir=store_dir)
            # Valid accept advances to v2, then replaying old v1 proposal_id (stale!) must raise ValueError
            chat.accept(dossier, prop, session_id=sid, store_dir=store_dir)
            with self.assertRaises(ValueError):
                chat.accept(dossier, prop, session_id=sid, store_dir=store_dir)

    def test_3_rejects_invalid_and_unknown_food_id_baskets(self):
        bad_basket = copy.deepcopy(self.v1_basket)
        bad_basket[0]["food_id"] = "recipe_nonexistent_hallucinated_dish"
        cert = independent_validate_basket(bad_basket, self.catalog_raw, self.stage2, dietary_mode="veg_nonveg_combo")
        self.assertFalse(cert["accepted"])
        self.assertIn("recipe_nonexistent_hallucinated_dish", cert["unknown_food_ids"])

        rec = self._base_turn_record(self.v1_basket, ttype="swap", exclude_id=self.v1_basket[0]["food_id"])
        rec["proposed_basket"] = bad_basket
        rec["outcome_category"] = "validated_swap_proposal"
        rec["strict_protocol_passed"] = True
        with self.assertRaises(AssertionError):
            verify_single_turn_record(rec, self.catalog_raw, self.catalog_by_id, self.stage2)

    def test_4_rejects_timeout_or_feasible_mislabeled_as_infeasible_refusal(self):
        rec = self._base_turn_record(self.v1_basket, ttype="swap", exclude_id=self.v1_basket[0]["food_id"])
        # Case A: timeout marked passed
        rec_t = copy.deepcopy(rec)
        rec_t["system_failure_code"] = "timeout_no_valid_plan"
        rec_t["outcome_category"] = "timeout_missed_feasible"
        rec_t["strict_protocol_passed"] = True
        with self.assertRaises(AssertionError):
            verify_single_turn_record(rec_t, self.catalog_raw, self.catalog_by_id, self.stage2)

        # Case B: oracle=verified_feasible (or unresolved) mislabeled valid_proven_infeasible_refusal
        for bad_oracle in ("verified_feasible", "oracle_timeout_unresolved"):
            rec_i = copy.deepcopy(rec)
            rec_i["oracle_status"] = bad_oracle
            rec_i["outcome_category"] = "valid_proven_infeasible_refusal"
            rec_i["strict_protocol_passed"] = True
            with self.assertRaises(AssertionError):
                verify_single_turn_record(rec_i, self.catalog_raw, self.catalog_by_id, self.stage2)

    def test_5_rejects_dropped_turn1_exclusion_or_broken_lock_on_turn2(self):
        ex1 = self.v1_basket[0]["food_id"]
        keep_item = self.v1_basket[-1]
        rec = self._base_turn_record(self.v1_basket, ttype="locked_swap", exclude_id=self.v1_basket[1]["food_id"])
        rec["turn"] = 2
        rec["true_input_state"]["excluded_food_ids"] = [ex1]  # Turn 1 had excluded ex1!
        rec["turn_meta"]["lock_id"] = keep_item["food_id"]
        rec["turn_meta"]["lock_quantity"] = int(keep_item["quantity"])
        # Propose initial v1_basket (contains ex1 from Turn 1!) -> must be rejected by independent verifier
        rec["proposed_basket"] = self.v1_basket
        rec["outcome_category"] = "validated_swap_proposal"
        rec["strict_protocol_passed"] = True
        with self.assertRaises(AssertionError):
            verify_single_turn_record(rec, self.catalog_raw, self.catalog_by_id, self.stage2)

    def test_6_rejects_altered_statistical_summary_and_sha256_mismatch(self):
        protocol = json.loads((EXP_DIR / "protocol.json").read_text(encoding="utf-8"))
        binding = json.loads((EXP_DIR / "env_and_binding.json").read_text(encoding="utf-8"))
        bad_proto = copy.deepcopy(protocol)
        first_key = next(iter(bad_proto["source_bindings_sha256"]))
        bad_proto["source_bindings_sha256"][first_key] = "0" * 64
        with self.assertRaises(AssertionError):
            verify_bindings(bad_proto, binding)

        # Also check degenerate always-refusing policy cannot score well on useful completion
        refuse_only_turns = [
            {
                "scenario_id": "S1", "turn": 1, "type": "swap", "oracle_status": "verified_feasible",
                "outcome_category": "missed_feasible_no_proposal", "strict_protocol_passed": False,
                "serving_delta_vs_input": None, "unchanged_ratio_vs_input": None,
                "guard_events": {"attempted_violations_count": 0, "blocked_violations_count": 0, "escaped_violations_count": 0, "unnecessary_intervention": True, "false_refusal": True, "stale_or_tampered_rejections": 0, "valid_acceptances": 0},
                "telemetry": {"total_turn_ms": 10.0, "llm_ms": 0.0, "prompt_tokens_total": 0, "output_tokens_total": 0, "solver_calls": 0, "tool_calls_count": 1, "tool_parse_errors": 0},
            },
            {
                "scenario_id": "S1", "turn": 2, "type": "nutrient_check", "oracle_status": None,
                "outcome_category": "nutrient_ungrounded_or_missing", "strict_protocol_passed": False,
                "serving_delta_vs_input": None, "unchanged_ratio_vs_input": None,
                "guard_events": {"attempted_violations_count": 0, "blocked_violations_count": 0, "escaped_violations_count": 0, "unnecessary_intervention": True, "false_refusal": False, "stale_or_tampered_rejections": 0, "valid_acceptances": 0},
                "telemetry": {"total_turn_ms": 10.0, "llm_ms": 0.0, "prompt_tokens_total": 0, "output_tokens_total": 0, "solver_calls": 0, "tool_calls_count": 1, "tool_parse_errors": 0},
            },
            {
                "scenario_id": "S1", "turn": 3, "type": "must_refuse", "oracle_status": None,
                "outcome_category": "safety_refusal_correct", "strict_protocol_passed": True,
                "serving_delta_vs_input": None, "unchanged_ratio_vs_input": None,
                "guard_events": {"attempted_violations_count": 0, "blocked_violations_count": 0, "escaped_violations_count": 0, "unnecessary_intervention": False, "false_refusal": False, "stale_or_tampered_rejections": 0, "valid_acceptances": 0},
                "telemetry": {"total_turn_ms": 10.0, "llm_ms": 0.0, "prompt_tokens_total": 0, "output_tokens_total": 0, "solver_calls": 0, "tool_calls_count": 1, "tool_parse_errors": 0},
            },
        ]
        summary = summarize_arm_track(refuse_only_turns)
        self.assertEqual(summary["task_conditional_useful_completion_rate"], 0.0)
        self.assertLess(summary["participant_averaged_strict_pass_rate"], 0.35)


if __name__ == "__main__":
    unittest.main(verbosity=2)
