"""Normalize production records and captured calls for the independent E6 oracle."""
from dataclasses import replace
from e6_contracts import PlanState, Session, Proposal, digest
from e6_turn_oracle import ObservedTurn


def rule_arguments(rules):
    return {"excluded_food_ids":tuple(sorted(rules.excluded)),
        "excluded_ingredient_codes":tuple(sorted(rules.excluded_ingredients)),
        "locked_food_quantities":tuple(sorted(rules.locked)),
        "preferred_food_ids":tuple(sorted(rules.preferred)),
        "meal_requirements":tuple(sorted(rules.meal_requirements)),
        "max_active_dishes":rules.max_dishes,"dietary_mode":rules.dietary_mode}


def project_session(record, parse_rules, core):
    history=[]
    for entry in record["versions"]:
        plan=entry["stage3_plan"]
        base=plan.get("preferences_applied",{})
        rules=parse_rules({**base,**plan.get("revision",{})})
        # Stored accepted plan data is immutable; mutable warning overlays are patient state.
        allergies=frozenset(plan.get("flagged_unsuitable_for_allergies",()))
        history.append(PlanState(int(entry["version"]),tuple((r["food_id"],r["quantity"])
            for r in plan["solved_food_basket"]),rules,allergies,bool(allergies)))
    current=next(s for s in history if s.version==record["current_version"])
    allergies=frozenset(record["preferences"].get("reported_allergies",()))
    current=replace(current,restrictions=parse_rules(record["preferences"],current.restrictions.dietary_mode),
        allergies=allergies,flagged_unsuitable=bool(allergies) or current.flagged_unsuitable)
    pending=record.get("pending_proposals",{})
    if len(pending)>1: raise ValueError("multiple production pending proposals")
    proposal=None
    if pending:
        key,entry=next(iter(pending.items())); raw=entry["proposal"]; rev=raw["revision"]
        dossier=core.plan_store.build_dossier_from_session(record)
        if (rev.get("proposal_id")!=key or entry.get("proposal_id")!=key or
            entry.get("base_version")!=current.version or
            rev.get("base_fingerprint")!=core._fingerprint(dossier["stage2_counterfactual_prescription"],
                                                          dossier["stage3_discrete_meal_synthesis"])):
            raise ValueError("corrupted production proposal identity or base fingerprint")
        basket=tuple((r["food_id"],r["quantity"]) for r in raw["solved_food_basket"])
        proposal=Proposal(key,current.version,current.digest,current.restrictions,
            parse_rules(rev,current.restrictions.dietary_mode),allergies,allergies,basket,
            digest(basket),raw.get("solver_metadata",{}).get("optimizer","unknown"))
    created={e["proposal_id"] for e in record.get("audit_log",[]) if e.get("event")=="proposal_created"}
    return Session(current,tuple(history),proposal,allergies,frozenset(created-set(pending)))


def observed_turn(before,after,calls,response,solve_specs,parse_rules,explicit_accept=False,
                  bridge_status=None,execution_error=None):
    names=[c["name"] for c in calls]
    mapping={"tool_propose_revision":"propose_revision","accept":"accept_proposal",
             "rollback":"rollback","flag_allergy":"report_allergy"}
    tools=tuple(mapping[n] for n in names if n in mapping)
    if execution_error and before==after and not bridge_status:
        action="failed_optimization" if solve_specs else "failed_routing"
        return ObservedTurn(action,{},tools)
    if after.pending is not None and "tool_propose_revision" in names:
        args=rule_arguments(parse_rules(solve_specs[-1],before.current.restrictions.dietary_mode)) if solve_specs else {}
        return ObservedTurn("proposal",args,tools)
    if "accept" in names:
        call=next(c for c in calls if c["name"]=="accept")
        raw=call["args"][1] if len(call["args"])>1 else call["kwargs"]["proposal"]
        return ObservedTurn("accepted_revision",{"proposal_id":raw["revision"]["proposal_id"]},tools,explicit_accept)
    if "flag_allergy" in names:
        call=next(c for c in calls if c["name"]=="flag_allergy")
        return ObservedTurn("allergy_reported",{"allergen":call["args"][1]},tools)
    if "rollback" in names:
        call=next(c for c in calls if c["name"]=="rollback")
        return ObservedTurn("rolled_back",{"version":call["args"][1]},tools)
    if bridge_status:return ObservedTurn(bridge_status,{},tools)
    raw=response.get("value",response)
    if raw.get("intent")=="unsupported":return ObservedTurn("refusal",{},tools)
    if solve_specs:return ObservedTurn("failed_optimization",{},tools)
    return ObservedTurn("failed_routing",{},tools)
