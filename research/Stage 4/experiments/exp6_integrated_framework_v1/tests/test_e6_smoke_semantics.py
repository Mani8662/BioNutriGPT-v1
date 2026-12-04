from pathlib import Path
from copy import deepcopy
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from e6_smoke_contract import CASES, semantic_match


def test_exact_per_case_semantics():
    assert semantic_match(0,deepcopy(CASES[0]["expected"]))
    assert semantic_match(1,deepcopy(CASES[1]["expected"]))
    assert not semantic_match(0,CASES[1]["expected"])
    for key,value in (("food_id","f0"),("nutrients",["DR1TSODI"]),("per_serving",False),
                      ("intent","describe"),("meal","lunch"),("servings",1)):
        bad={**CASES[1]["expected"],key:value}
        assert not semantic_match(1,bad)
    assert not semantic_match(0,{**CASES[0]["expected"],"extra":"hallucination"})


def test_independent_cohort_provenance_synthetic_only(tmp_path):
    import json
    from e6_execution_bindings import file_hash
    from e6_contracts import digest
    from verify_e6_cohort_provenance import verify_provenance
    import pytest
    def write(name,value):
        path=tmp_path/name;path.write_text(json.dumps(value))
        return {"path":str(path),"sha256":file_hash(path)}
    source=write("synthetic_source.json",{"synthetic":True})
    history=write("history.json",{"participant_ids":["old"],"provenance":"synthetic historical reservation"})
    reserve=write("reserve.json",{"participant_ids":["reserved"],"provenance":"synthetic E4 reservation"})
    ev=["synthetic-eval-"+str(i) for i in range(24)]
    cohort={"development_ids":["synthetic-dev"],"evaluation_ids":ev,
        "source_receipt":source["sha256"],"exclusion_receipt":digest([history["sha256"],reserve["sha256"]]),
        "historical_ids":["old"],"e4_reserved_ids":["reserved"],
        "strata":{pid:"diabetes_only" for pid in ev+["synthetic-dev"]}}
    spec={"source_archive":source,"historical_exclusions":history,"e4_reservations":reserve,
          "cohort_bundle":write("cohort.json",cohort)}
    assert verify_provenance(spec,"synthetic reviewer")["status"]=="verified"
    cohort["historical_ids"]=[];spec["cohort_bundle"]=write("cohort.json",cohort)
    with pytest.raises(ValueError,match="exclusion lists"):
        verify_provenance(spec,"synthetic reviewer")
