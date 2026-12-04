from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit_e6_source_inventory import lasi_ids,audit


def test_identity_namespaces_never_equate_numeric_ids():
    obj={'lasi_prim_key':'00123','nested':[{'SEQN':123},{'lasi_prim_key':'123'}]}
    assert lasi_ids(obj)=={'00123','123'}
    assert lasi_ids({'SEQN':123,'eval_seqns_sorted':[123]})==set()


@pytest.mark.parametrize('value',[123,'',' 123','123 '])
def test_ambiguous_source_identity_fails(value):
    with pytest.raises(ValueError):lasi_ids({'lasi_prim_key':value})


def test_restricted_output_refuses_escape_or_overwrite(tmp_path):
    root=tmp_path/'restricted';root.mkdir()
    with pytest.raises(ValueError):audit(root,tmp_path/'public')
    assert not (tmp_path/'public').exists()
    out=root/'existing';out.mkdir()
    with pytest.raises(FileExistsError):audit(root,out)
