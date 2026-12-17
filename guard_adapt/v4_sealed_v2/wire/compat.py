from ..runtime import OUT,CODE,digest,read,write,initialize_libraries
from ..runner import compat as prior

def record():
    return dict(previous_sha256=digest(OUT/"runtime_bindings_receipt.json"),
                engineering="Decode the shape-zero NumPy RPC string exactly as the frozen LIBERO loader does before checking the same registered row and renderer role. Add paper panels that render the registered estimates.",
                first_reset_completed=False,
                additions={p.name:digest(p) for p in sorted((CODE/"wire").glob("*.py"))})

def validate():
    prior.validate()
    assert read(OUT/"wire_compatibility_receipt.json")==record()

if __name__=="__main__":
    initialize_libraries()
    prior.validate()
    assert not list((OUT/"base").glob("*/episode-*.json")) and not list((OUT/"streams").glob("*/*/seed-*/deployed-*.json"))
    from .test_rpc import test_wire_roles
    test_wire_roles()
    write(OUT/"wire_compatibility_receipt.json",record(),once=True,readonly=True)
    print("Wire-form role checks passed")
