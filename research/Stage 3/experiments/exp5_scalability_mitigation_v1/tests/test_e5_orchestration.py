"""Synthetic-only orchestration, replay and analysis tests; no E5 runs."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from e5_orchestration import (ExecutionGate,RequestKey,RequestMatrix,MODES,EVALUATION_ARMS,
    make_request_matrix,run_calibration,run_evaluation)
from e5_perturbation import make_u2_tensor,replay_u2
from e5_statistics import (CaseOutcome,holm_adjust,paired_adult_differences,
    primary_inference,select_calibration,validate_complete_records)
from e5_verifier import FullVerifier
from test_e5_audit import _fixture_stage_and_foods
from e5_solver_adapter import prepare_full_context


def test_request_counts_cohort_gate_and_no_execution():
    with pytest.raises(ValueError,match="independently verified"):
        make_request_matrix(range(20),range(100,200),e4_reserved_ids=None,
                            historical_excluded_ids=(),reservations_verified=False)
    matrix=make_request_matrix(range(20),range(100,200),e4_reserved_ids=(300,),
                               historical_excluded_ids=(400,),reservations_verified=True)
    assert len(matrix.calibration)==360 and len(matrix.evaluation)==3600
    assert matrix.maximum_calibration_solver_calls+matrix.maximum_evaluation_solver_calls==6000
    with pytest.raises(ValueError,match="cohort overlap"):
        make_request_matrix(range(20),range(100,200),e4_reserved_ids=(100,),
                            historical_excluded_ids=(),reservations_verified=True)
    closed=ExecutionGate(False,False,False,False,False)
    with pytest.raises(PermissionError):
        run_calibration(matrix,closed,lambda key:pytest.fail("executor invoked"),lambda key,r:None)
    with pytest.raises(PermissionError):
        run_evaluation(matrix,closed,lambda key:pytest.fail("executor invoked"),lambda key,r:None)


def test_shared_u2_replay_failure_inclusion_and_digest():
    stage,raw,basket=_fixture_stage_and_foods()
    context=prepare_full_context(stage,raw,"pure_vegetarian")
    verifier=FullVerifier(context.foods,stage,"pure_vegetarian")
    tensor=make_u2_tensor(tuple(context.foods),tuple(verifier._specs()),frozen_seed=12,draws=3)
    a=replay_u2(verifier,basket,tensor,require_200=False)
    b=replay_u2(verifier,basket,tensor,require_200=False)
    assert a==b and 0<=a.survival<=1 and a.total_draws==3
    invalid=replay_u2(verifier,{"f0":1},tensor,require_200=False)
    assert invalid.survival==0 and invalid.passed_draws==0
    with pytest.raises(ValueError,match="digest mismatch"):
        replay_u2(verifier,basket,replace(tensor,digest="0"*64),require_200=False)


def test_complete_failure_inclusive_records_and_adult_level_statistics():
    keys=[RequestKey("evaluation",pid,mode,"Cmax_670",arm)
          for pid in (1,2) for mode in MODES for arm in EVALUATION_ARMS]
    matrix=RequestMatrix((),tuple(keys))
    survival={"full_A":.3,"full_C":.4,"reduced_C":.5,"adaptive_C":.6}
    records=[CaseOutcome(key,"accepted",True,survival[key.configuration],1.,5,2,"shared",1)
             for key in keys]
    validate_complete_records(matrix,records,"evaluation")
    diffs=paired_adult_differences(records,expected_adults=2)
    assert diffs.tolist()==pytest.approx([.2,.2])
    inference=primary_inference(diffs,seed=7,bootstrap_replicates=100,signflip_replicates=100)
    assert inference["mean_difference"]==pytest.approx(.2)
    assert inference["percentile_95ci"]==pytest.approx((.2,.2))
    failed=replace(records[0],status="deadline_exceeded",nominal_valid=False,u2_survival=0.)
    assert validate_complete_records(matrix,[failed,*records[1:]],"evaluation")
    with pytest.raises(ValueError,match="missing"):
        validate_complete_records(matrix,records[:-1],"evaluation")
    with pytest.raises(ValueError,match="draw"):
        validate_complete_records(matrix,[replace(records[0],draw_digest="other"),*records[1:]],"evaluation")


def test_deterministic_calibration_ties_and_holm():
    metrics={"fixed_80":(.4,.8,4.,5.,3.),"fixed_160":(.4,.9,4.,4.,2.),
             "adaptive_80_160_full":(.5,.8,4.,5.,3.),
             "adaptive_160_320_full":(.6,.7,4.,4.,2.)}
    assert select_calibration(metrics)==("fixed_160","adaptive_160_320_full")
    adjusted=holm_adjust({"a":.01,"b":.04,"c":.03})
    assert adjusted==pytest.approx({"a":.03,"b":.06,"c":.06})
