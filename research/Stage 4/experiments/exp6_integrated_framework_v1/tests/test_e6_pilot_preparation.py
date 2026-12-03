"""Static/mocked only: no model load, participant selection or optimization."""
from pathlib import Path
from dataclasses import replace
import ast
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from e6_execution_bindings import preflight, callable_identity
from e6_pilot_runner import PilotRunner
from e6_statistics import Outcome
from e6_cohorts import CohortManifest,PhaseGate
from e6_executor import Executor,Operation


def test_preflight_missing_inputs_stays_closed():
    report=preflight({})
    assert not report["ready"]
    assert report["pilot"]==dict(adults=1,controlled_replays=24,autonomous_dialogues=4,
                               turns=136,milp_max=69,qwen_max=340,tools_max=680)
    assert report["generation"]["max_new_tokens"]==220
    assert "planning_bundle missing or fingerprint mismatch" in report["blockers"]


def test_runner_preserves_initial_failures_and_all_denominators(tmp_path):
    manifest=CohortManifest("development",("synthetic",),"source","exclusions")
    ex=Executor(tmp_path/"trace.jsonl","development",PhaseGate(True,True,True,True,"development"),manifest)
    class Driver:
        initials=[]
        turn_calls=0
        def initial(self,pid,arm):
            self.initials.append(arm)
            return None
        def references(self,pid,scenarios,initial):
            assert initial is None
            return {(s.family,t):None for s in scenarios for t in range(len(s.actions))}
        def turn(self,*args):
            self.turn_calls+=1
            raise AssertionError("failed initial must not invoke router")
        def outcome(self,pid,arm,track,family,initial,state,traces):
            assert all(t["status"]=="initial_or_reference_failure" for t in traces)
            return Outcome(pid,arm,track,family,"failed","failed",False,0.,"shared",False,False,
                           initial_available=False,nominal_final_valid=False)
    driver=Driver(); records=PilotRunner(ex,driver).run(("synthetic",))
    assert driver.initials==["A","B"] and driver.turn_calls==0
    assert len(records)==28 and sum(r.track=="controlled" for r in records)==24
    assert sum(e["payload"]["event"]=="turn" for e in ex.events)==136
    assert all(r.primary_score==0 for r in records)
    ex.close()


def test_live_solver_actual_options_bound_to_reserved_budget(monkeypatch,tmp_path):
    from e6_live_backends import LiveBackends
    from test_e6_revision_matrix_synthetic import _fixture
    from e6_contracts import Restrictions
    import scipy.optimize
    from types import SimpleNamespace
    calls=[]
    def fake_milp(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(x=None,status=1,fun=None)
    monkeypatch.setattr(scipy.optimize,"milp",fake_milp)
    ex=Executor(tmp_path/"solver.jsonl","development",PhaseGate(True,True,True,True,"development"),
                CohortManifest("development",("synthetic",),"source","history"))
    backend=LiveBackends(ex,{})
    stage,catalog=_fixture()
    op=Operation("one","initial","autonomous","synthetic","B","substitution",0,1.25)
    result=backend.solve(op,stage,catalog,Restrictions(),{},frozenset())
    assert len(calls)==1 and calls[0]["options"]["time_limit"]==1.25
    assert result["backend"]["qualname"].endswith("fake_milp")
    assert result["input_digest"] and result["matrix_digest"] and ex.ledger.milp_calls==1
    with pytest.raises(ValueError): backend.solve(replace(op,operation_id="bad",solver_budget_seconds=6),stage,catalog,Restrictions(),{},frozenset())
    assert len(calls)==1
    ex.close()


def test_new_modules_compile_without_executing():
    root=Path(__file__).resolve().parents[1]
    for name in ("e6_live_backends.py","e6_execution_bindings.py","e6_production_driver.py",
                 "e6_pilot_runner.py","run_e6_pilot.py"):
        ast.parse((root/name).read_text(),filename=name)


def test_runner_optimizer_specific_clones_and_matched_reference_inputs(tmp_path):
    ex=Executor(tmp_path/"trace.jsonl","development",PhaseGate(True,True,True,True,"development"),
                CohortManifest("development",("synthetic",),"source","history"))
    class Driver:
        starts={}
        controlled=[]
        def initial(self,pid,arm): return {"optimizer":arm,"turns":0}
        def references(self,pid,scenarios,initial):
            assert initial["optimizer"]=="A"
            return {(s.family,t):{"optimizer":"reference","turns":t}
                    for s in scenarios for t in range(len(s.actions))}
        def turn(self,pid,arm,track,scenario,turn,state):
            if track=="autonomous" and arm not in self.starts:self.starts[arm]=dict(state)
            if track=="controlled":self.controlled.append((scenario.family,turn,dict(state)))
            state["turns"]+=1
            return state,{"status":"mocked"}
        def outcome(self,pid,arm,track,family,initial,state,traces):
            return Outcome(pid,arm,track,family,"accepted","failed",False,0.,"shared",False,False)
    driver=Driver(); PilotRunner(ex,driver).run(("synthetic",))
    assert driver.starts["A"]==driver.starts["C"]=={"optimizer":"A","turns":0}
    assert driver.starts["B"]==driver.starts["D"]=={"optimizer":"B","turns":0}
    assert len(driver.controlled)==68
    for family,turn,state in driver.controlled:
        assert state=={"optimizer":"reference","turns":turn}
    ex.close()
