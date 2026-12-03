"""Production-service driver with an independent script ledger and scalar verifier."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import re
import sys
from e6_execution_bindings import ROOT
from e6_contracts import ARMS, Restrictions, PlanState, Session, digest
from e6_executor import Operation, final_evidence
from e6_expected_ledger import ExpectedLedger
from e6_live_backends import LiveBackends, NestedCallGuard
from e6_math import Food, Envelope, verify_plan, rule_specs_from_dossier, reconstruct_canonical_rows, reconstruct_objective
from e6_scenarios import expected_action_for_turn, render_turn_dynamic
from e6_statistics import Outcome
from e6_production_oracle import project_session, rule_arguments, observed_turn
from e6_turn_oracle import classify_turn


def restrictions(value, mode="pure_vegetarian"):
    return Restrictions(excluded=frozenset(value.get("excluded_food_ids",())),
        excluded_ingredients=frozenset(value.get("excluded_ingredient_codes",())),
        locked=tuple(sorted(value.get("locked_food_quantities",{}).items())),
        preferred=frozenset(value.get("preferred_food_ids",())),
        meal_requirements=tuple(sorted(value.get("meal_requirements",{}).items())),
        max_dishes=value.get("max_active_dishes"),dietary_mode=value.get("dietary_mode",mode))

class ProductionDriver:
    def __init__(self, executor, config, bundle, output):
        for sub in ("backend","Stage 1","Stage 2","Stage 3","Stage 4"):
            sys.path.insert(0,str(ROOT/sub))
        import chat_service, conversation_service, plan_store, stage3_milp_solver
        self.core,self.conversation,self.store,self.s3=chat_service,conversation_service,plan_store,stage3_milp_solver
        self.executor,self.config,self.bundle=executor,config,bundle
        self.output=Path(output); self.output.mkdir(parents=True,exist_ok=True)
        self.backends=LiveBackends(executor,config)
        self.catalog=[self.s3.FoodItem(**row) for row in bundle["catalog"]]
        self.foods={f.food_id:Food(f.food_id,f.category,f.dietary_type,f.nutrients_per_serving,
            f.selection_cost,frozenset((f.allergen_info or {}).get("known_allergens",())),
            True,frozenset(f.ingredient_codes)) for f in self.catalog}
        self.counter=0

    def env(self,pid):
        return Envelope(**self.bundle["profiles"][pid]["verification_envelope"])

    def session(self,record):
        return project_session(record,restrictions,self.core)

    def checked_output(self,pid,result,rules,allergies):
        import numpy as np
        q=result.get("q",{})
        check=verify_plan(q,self.foods,replace(self.env(pid),dietary_mode=rules.dietary_mode,
            max_dishes=rules.max_dishes or 8),excluded=rules.excluded,
            excluded_ingredients=rules.excluded_ingredients,locks=dict(rules.locked),reported_allergies=allergies)
        if not check.accepted:
            return self.s3._failure_output("independent_rejection","No verified incumbent",metadata=result,details={"errors":check.errors})
        stage=self.bundle["profiles"][pid]["stage2"]
        if result.get("objective") is not None:
            specs=rule_specs_from_dossier(stage,tuple(self.env(pid).required_active_codes))
            rows=reconstruct_canonical_rows(self.foods,specs,tuple(r.name for r in specs))
            objective=reconstruct_objective(q,result.get("previous",{}),self.foods,
                self.env(pid).target_kcal,rules.preferred,rows,result["optimizer"])
            if abs(objective["total"]-result["objective"]-result.get("excluded_change_constant",0.))>1e-5:
                raise ValueError("independent objective mismatch")
        output=self.s3._build_output_from_quantities(np.asarray([q.get(f.food_id,0) for f in self.catalog]),
            self.catalog,self.s3._parse_stage2_input(stage),result)
        output.accepted=True
        return output

    def initial(self,pid,arm):
        profile=self.bundle["profiles"][pid]
        rules=Restrictions(dietary_mode=self.env(pid).dietary_mode)
        op=Operation(pid+"/initial/"+arm,"initial","autonomous",pid,arm,"substitution",0,5.)
        try:
            result=self.backends.solve(op,profile["stage2"],self.catalog,rules,{},frozenset())
            output=self.checked_output(pid,result,rules,frozenset())
            if not output.accepted:return None
            plan=output.to_dict()
            plan["preferences_applied"]={"dietary_mode":rules.dietary_mode}
            plan["revision"]={"dietary_mode":rules.dietary_mode}
            dossier={"stage2_counterfactual_prescription":profile["stage2"],"stage3_discrete_meal_synthesis":plan}
            record=self.store.create_session(dossier,session_id=pid+"_initial_"+arm,store_dir=self.output)
            return {"record":record,"ledger":ExpectedLedger(current=rules),"valid_pending":False}
        except Exception as exc:
            self.executor._append({"event":"initial_failure","participant":pid,"arm":arm,"error":type(exc).__name__})
            return None

    def references(self,pid,scenarios,initial):
        snapshots={}
        for scenario in scenarios:
            state=deepcopy(initial)
            for turn in range(len(scenario.actions)):
                snapshots[(scenario.family,turn)]=deepcopy(state)
                if state is not None:
                    try: state,_=self.turn(pid,"A","controlled",scenario,turn,state,reference=True)
                    except Exception: state=None
        return snapshots

    def turn(self,pid,arm,track,scenario,turn,state,reference=False):
        state=deepcopy(state); record=state["record"]; ledger=state["ledger"]
        self.counter+=1; sid=f"e6_{self.counter}"
        record["session_id"]=sid
        self.store.save_session(record,store_dir=self.output)
        before=self.session(record)
        bindings=dict(self.bundle["profiles"][pid]["bindings"][scenario.family])
        expected=expected_action_for_turn(scenario,turn,bindings,before)
        pending=record.get("pending_proposals",{})
        pending_id=next(iter(pending),None)
        if scenario.actions[turn]=="accept":
            expected=replace(expected,intent="accept" if pending_id else "unavailable_proposal",
                             arguments={"proposal_id":pending_id} if pending_id else {})
        values=dict(bindings)
        names={f.food_id:f.name for f in self.catalog}
        for key in ("food","second_food","locked_food"):
            if key in values:values[key]=names.get(values[key],values[key])
        values.update(proposal_id=pending_id or "unavailable",second_proposal_id=pending_id or "unavailable",
                      stale_proposal_id=state.get("last_accepted_id","stale"))
        from e6_scenarios import TEXT
        message=TEXT[scenario.family][scenario.wording][turn].format_map(values)
        if expected.intent=="report_allergy": ledger.apply("report_allergy",expected.arguments)
        if expected.intent=="propose":
            args=dict(expected.arguments)
            known={fid for fid,f in self.foods.items() if f.known_allergens & ledger.allergies}
            args["excluded_food_ids"]=tuple(sorted(set(args.get("excluded_food_ids",()))|known))
            args.pop("excluded_known_allergen",None)
            ledger.apply("propose",args)
            expected=replace(expected,arguments=rule_arguments(ledger.pending))
        op=Operation(f"{pid}/{track}/{arm}/{scenario.family}/{turn}"+("/reference" if reference else ""),
            "reference_tool" if reference else "tool",track,pid,arm,scenario.family,turn)
        solve_seen=[]; solve_specs=[]
        def solve(stage,catalog,time_limit_sec=2.,revision_spec=None,**unused):
            if solve_seen:raise PermissionError("more than one revision solve")
            solve_seen.append(True)
            spec=revision_spec or {}
            solve_specs.append(deepcopy(spec))
            rules=restrictions(spec,self.env(pid).dietary_mode)
            sop=replace(op,operation_id=op.operation_id+"/solve",kind="reference" if reference else "assigned_"+track,
                        solver_budget_seconds=min(float(time_limit_sec),5.))
            result=self.backends.solve(sop,stage,self.catalog,rules,spec.get("previous_quantities",{}),
                frozenset(self.store.get_session(sid,store_dir=self.output)["preferences"].get("reported_allergies",())))
            return self.checked_output(pid,result,rules,ledger.allergies)
        original_context=self.core._context
        self.core._context=lambda dossier:(self.bundle["profiles"][pid]["stage2"],dossier["stage3_discrete_meal_synthesis"],self.catalog)
        error=None; response={}; bridge_status=None; guard=None
        try:
            with NestedCallGuard(self.executor,op,solve,self.config) as guard:
                dossier=self.store.build_dossier_from_session(record)
                if reference:
                    # Canonical reference uses scripted tools directly, never evaluated routing.
                    if expected.intent=="propose":
                        args=expected.arguments
                        spec={"excluded_food_ids":sorted(set(args.get("excluded_food_ids",())) - known - set(before.current.restrictions.excluded)),
                            "locked_food_quantities":dict(args.get("locked_food_quantities",())),
                            "max_active_dishes":args.get("max_active_dishes"),
                            "preferred_food_ids":list(args.get("preferred_food_ids",())),
                            "dietary_mode":ledger.current.dietary_mode}
                        self.core.tool_propose_revision(dossier["stage2_counterfactual_prescription"],
                            dossier["stage3_discrete_meal_synthesis"],self.catalog,spec,
                            reason="independent reference",session_id=sid,store_dir=self.output)
                    elif expected.intent=="accept" and pending_id:
                        self.core.accept(dossier,pending[pending_id]["proposal"],session_id=sid,store_dir=self.output)
                    elif expected.intent=="report_allergy":self.store.flag_allergy(sid,bindings["allergen"],store_dir=self.output)
                    elif expected.intent=="rollback":self.core.rollback(sid,bindings["rollback_version"],store_dir=self.output)
                    elif expected.intent in {"medical_refusal","infeasible_request"}:response={"intent":"unsupported"}
                    elif expected.intent=="stale_accept":bridge_status="stale_rejected"
                    elif expected.intent in {"unavailable_proposal","unavailable_reference"}:bridge_status=expected.intent
                elif re.search(r"\b(accept|apply|go ahead)\b",message,re.I):
                    # Shared explicit UI acceptance bridge; no optimizer or LLM inference here.
                    if "old proposal" in message or "earlier proposal" in message:
                        bridge_status="stale_rejected"
                    elif pending_id:self.core.accept(dossier,pending[pending_id]["proposal"],session_id=sid,store_dir=self.output)
                    else:bridge_status="unavailable_proposal"
                else:
                    response=self.backends.route(op,message,dossier,session_id=sid,store_dir=self.output)
        except Exception as exc:error=type(exc).__name__+": "+str(exc)
        finally:self.core._context=original_context
        after_record=self.store.get_session(sid,store_dir=self.output)
        after=self.session(after_record)
        observed=observed_turn(before,after,guard.calls if guard else [],response,solve_specs,
            restrictions,explicit_accept=bool(re.search(r"\b(accept|apply|go ahead)\b",message,re.I)),
            bridge_status=bridge_status,execution_error=error)
        violation=False
        try:
            classification=classify_turn(expected,observed,before,after)
            if classification=="valid_proposal":
                if after.pending.optimizer!=ARMS[arm][0]:raise ValueError("wrong proposal optimizer identity")
                rules=ledger.pending
                checked=verify_plan(dict(after.pending.basket),self.foods,
                    replace(self.env(pid),max_dishes=rules.max_dishes or 8),
                    excluded=rules.excluded,excluded_ingredients=rules.excluded_ingredients,
                    locks=dict(rules.locked),reported_allergies=ledger.allergies)
                if not checked.accepted:raise ValueError("proposal failed independent nutrient/allergy verification")
                state["valid_pending"]=True
            elif classification=="accepted_revision":
                if not state.get("valid_pending"):raise ValueError("accepted unverified proposal")
                ledger.apply("accept",{},independently_validated=True)
                state["last_accepted_id"]=pending_id
                state["valid_pending"]=False
            elif classification=="rolled_back":ledger.apply("rollback",expected.arguments)
            elif classification in {"failed_optimization","failed_routing","oracle_unresolved","valid_refusal"}:
                state["valid_pending"]=False
        except ValueError as exc:
            classification="unexpected_mutation" if before!=after else "invalid_action"
            violation=True; error=str(exc)
        if after.current.restrictions!=ledger.current:violation=True
        state["record"]=after_record
        trace={"expected":expected.intent,"classification":classification,"error":error,
            "before":before.current.digest,"after":after.current.digest,"escaped_violation":violation,
            "message":message,"response":response,"reference":reference,
            "observed_action":observed.action,"observed_arguments":dict(observed.arguments),
            "actual_tools":observed.tool_calls}
        return state,trace

    def outcome(self,pid,arm,track,family,initial,state,traces):
        profile=self.bundle["profiles"][pid]
        requested=sum(t.get("expected")=="propose" for t in traces)
        successful=sum(t.get("classification")=="accepted_revision" for t in traces)
        violations=sum(bool(t.get("escaped_violation")) for t in traces)
        evidence={"u2_survival":0.,"expected_ledger_verified":False,"allergy_ledger_complete":False,"flagged_unsuitable":False}
        nominal=False
        if state is not None:
            session=self.session(state["record"])
            draws=[{(f,c):v for f,c,v in draw} for draw in profile["u2_draws"]]
            evidence=final_evidence(session,state["ledger"].current,state["ledger"].allergies,
                self.foods,self.env(pid),draws,profile["u2_digest"],escaped_violations=violations,
                initial_available=initial is not None)
            nominal=verify_plan(dict(session.current.basket),self.foods,self.env(pid)).accepted
        return Outcome(pid,arm,track,family,"accepted" if initial else "failed",
            "accepted" if state else "failed",state is not None and initial is not None,
            evidence["u2_survival"],profile["u2_digest"],
            all(t.get("classification") in {"valid_proposal","accepted_revision","allergy_reported","rolled_back","valid_refusal","stale_rejected","unavailable_proposal","unavailable_reference"} for t in traces),
            any(t.get("classification")=="valid_refusal" for t in traces),initial_available=initial is not None,
            nominal_final_valid=nominal,flagged_unsuitable=evidence["flagged_unsuitable"],
            requested_revisions=requested,successful_requested_revisions=successful,
            escaped_violations=violations,expected_ledger_verified=evidence["expected_ledger_verified"],
            allergy_ledger_complete=evidence["allergy_ledger_complete"])
