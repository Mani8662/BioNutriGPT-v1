"""Prepared two-call GPU smoke. Never enabled by the normal lightweight suite."""
import os
import json
from pathlib import Path
import sys
import pytest

pytestmark=pytest.mark.skipif(os.environ.get("E6_AUTHORIZE_QWEN_SMOKE")!="1",
    reason="synthetic Qwen smoke requires separate authorization; no GPU during E4")


def test_two_synthetic_readonly_interpretations(tmp_path):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from e6_execution_bindings import ROOT, preflight
    from e6_executor import Executor,Operation
    from e6_cohorts import CohortManifest,PhaseGate
    from e6_live_backends import NestedCallGuard
    config=json.loads(Path(os.environ["E6_SMOKE_CONFIG"]).read_text())
    check=preflight(config)
    allowed={"cohort_bundle missing or fingerprint mismatch","planning_bundle missing or fingerprint mismatch",
             "output_dir missing","historical_exclusions_verified","e4_reservations_verified",
             "cohort_manifests_verified","reference_contexts_verified"}
    assert not set(check["blockers"])-allowed
    for sub in ("backend","Stage 1","Stage 2","Stage 3","Stage 4"):
        sys.path.insert(0,str(ROOT/sub))
    import chat_interpreter
    from test_e6_revision_matrix_synthetic import _fixture
    _,catalog=_fixture()
    basket=[{"food_id":f.food_id,"name":f.name,"quantity":1} for f in catalog[:4]]
    ex=Executor(tmp_path/"smoke.jsonl","development",PhaseGate(True,True,True,True,"development"),
        CohortManifest("development",("synthetic",),"synthetic","synthetic"))
    def denied(*a,**k): raise AssertionError("smoke must never solve")
    try:
        for i,message in enumerate(("Tell me about food 0.","How much protein is in one serving of food 1?")):
            op=Operation("smoke"+str(i),"tool","controlled","synthetic","C","substitution",i)
            with NestedCallGuard(ex,op,denied,config):
                result=chat_interpreter.interpret(message,catalog,basket,{},[],{"DR1TPROT":"protein"},diagnostics=True)
            ex._append({"event":"smoke_interpretation","result":{k:repr(v) for k,v in result.items()}})
            assert result["status"]=="parsed",result
            assert result["request"].intent in {"describe","nutrient"}
        assert ex.ledger.counts["qwen"]==2
        assert ex.ledger.counts["tool"]<=4 and ex.ledger.milp_calls==0
    finally:ex.close()
