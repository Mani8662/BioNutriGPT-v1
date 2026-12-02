"""One historical development case only; never reads locked E4 evaluation records."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(ROOT/"Stage 3"))
import stage3_milp_solver as s3
from e4_solvers import solve_e4_case
from e4_independent import verify_basket,canonical_rules,reconstruct_objective

def main():
    dev_path=ROOT/"research/Stage 3/experiments/exp2_robust_margin_milp_v1/calib_cases_LOCAL.json"
    cases=json.loads(dev_path.read_text(encoding="utf-8"))
    stage2=cases[0]["stage2_input"]
    foods=s3.load_food_database()
    food_rows=json.loads((ROOT/"Stage 3/food_composition_cooked_sourced.json").read_text(encoding="utf-8"))
    names={"A":"arm_a_nominal_current","B":"arm_b_nominal_target_aware",
           "C":"arm_c_margin_aware_robust","D":"arm_d_hard_box_4p5kcal_5pctnutr",
           "E":"arm_e_single_tier_u2","F":"arm_f_hard_u2",
           "G":"arm_g_light_robust_adapted","H":"arm_h_multitier_without_bottleneck"}
    rows={}
    for short,name in names.items():
        x=solve_e4_case(stage2,foods,"veg_nonveg_combo",name,time_limit_sec=0.5)
        rows[short]={k:x.get(k) for k in ("accepted","failure_code","solver_status_code","selected_origin",
            "milp_call_count","variable_count","constraint_count","solve_wall_ms","total_wall_ms",
            "reference_objective")}
        if x["accepted"]:
            rows[short]["independent_objective_a"]=verify_basket(x["basket"],food_rows,stage2,
                "veg_nonveg_combo")["objective_a"]
            by_id={f["food_id"]:f for f in food_rows}
            selected=[by_id[b["food_id"]] for b in x["basket"]]
            q=[b["quantity"] for b in x["basket"]]
            rules=canonical_rules(stage2,selected)
            assert all(sum(a*n for a,n in zip(r["a"],q)) <= r["b"]+1e-4 for r in rules)
            rows[short]["independent_canonical_rows_checked"]=len(rules)
            if short in {"A","C","D","E","F","G","H"}:
                rows[short]["independent_objective"]=reconstruct_objective(short,
                    rows[short]["independent_objective_a"],rules,q)
                rows[short]["solver_objective"]=x.get("solver_objective")
        if short=="G":
            rows[short]["reference_reused"]=x.get("reference_reused")
    out=HERE/"dev_smoke"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True,exist_ok=False)
    (out/"result.json").write_text(json.dumps({"scope":"one historical E2 calibration case; development smoke only",
        "solver_time_limit_per_call_s":.5,"results":rows},indent=2),encoding="utf-8")
    print(json.dumps({"output":str(out),"results":rows},indent=2))

if __name__=="__main__":main()
