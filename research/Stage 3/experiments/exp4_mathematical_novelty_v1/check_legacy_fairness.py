"""Small development-only structural parity check against immutable E2 arms A-D."""
import json
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path[:0]=[str(HERE),str(ROOT/"Stage 3"),str(ROOT/"research/Stage 3/experiments/exp2_robust_margin_milp_v1")]
import stage3_milp_solver as s3
from exp2_solvers import solve_exp2_arm
from e4_solvers import solve_e4_arm

def main():
    cases=json.loads((ROOT/"research/Stage 3/experiments/exp2_robust_margin_milp_v1/calib_cases_LOCAL.json").read_text(encoding="utf-8"))
    st=cases[0]["stage2_input"]; foods=s3.load_food_database()
    arms=["arm_a_nominal_current","arm_b_nominal_target_aware","arm_c_margin_aware_robust",
          "arm_d_hard_box_4p5kcal_5pctnutr"]
    out={}
    for arm in arms:
        opts={"lambda_base":100.,"eta":.25,"time_limit_sec":.2}
        old=solve_exp2_arm(st,foods,"veg_nonveg_combo",arm,**opts)
        new=solve_e4_arm(st,foods,"veg_nonveg_combo",arm,**opts)
        keys=("variable_count","constraint_count")
        assert all(old[k]==new[k] for k in keys),(arm,old,new)
        out[arm]={k:new[k] for k in keys}
    print(json.dumps({"status":"pass","scope":"one historical E2 calibration case; structural dimensions only",
                      "results":out},indent=2))

if __name__=="__main__":main()
