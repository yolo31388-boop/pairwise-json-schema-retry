import pytest
import ai.jsonparse as mod

CASES = [
    ("jsp_block_extract", (1,)),
    ("jsp_default_fill", (1,)),
    ("jsp_strict_escape", (1,)),
    ("jsp_retry_harden", (1,)),
    ("jsp_raw_expand", (1,)),
    ("jsp_copyable", (1,)),
    ("load_jsonparse", (1,)),
    ("build_jsonparse", (1,)),
    ("render_jsonparse", (1,)),
    ("validate_jsonparse", (1,)),
    ("metrics_jsonparse", (1,)),
    ("audit_jsonparse", (1,)),
    ("fallback_jsonparse", (1,)),
    ("determinism_jsonparse", (1,)),
    ("replay_jsonparse", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
