"""Attest the independent namespace used for numerical kernels before the first simulation."""
from pathlib import Path
import sys
from ..runtime import OUT,ROOT,DEV,CODE,digest,isolate,read,write,initialize_libraries
from ..registration import LOCK,PROTOCOL,RECEIPT


def record():
    lock=read(LOCK)
    files={}
    for p in sorted((CODE/"frozen").glob("*.py")):
        if p.name in ("runtime.py","__init__.py"):continue
        ref="guard_adapt/v4/"+p.name
        assert digest(p)==lock["sources"][ref]==digest(ROOT/ref)
        files[ref]=digest(p)
    return dict(purpose="Use byte-identical frozen computational modules under the sealed package with its dedicated output guard. The old Dev package initializer correctly refused writes to the new root. No simulation or outcome existed at correction.",
                registered_protocol_sha256=digest(PROTOCOL),unseal_receipt_sha256=digest(RECEIPT),numerical_sha256=files,
                additions={str(p.relative_to(CODE)):digest(p) for d in ("frozen","runner") for p in sorted((CODE/d).glob("*.py"))})


def validate():
    assert read(OUT/"runtime_bindings_receipt.json")==record()


if __name__=="__main__":
    isolate()
    assert not list((OUT/"base").glob("*/episode-*.json")) and not list((OUT/"streams").glob("*/*/seed-*/deployed-*.json"))
    initialize_libraries()
    from ..frozen import fast_eval
    from . import streams
    assert "guard_adapt.v4" not in sys.modules
    try:(DEV/"bindings-write-denied").open("xb")
    except PermissionError:pass
    else:raise AssertionError("Wrong output boundary")
    write(OUT/"runtime_bindings_receipt.json",record(),once=True,readonly=True)
    print("Frozen kernel hashes and sealed-only output boundary verified")
