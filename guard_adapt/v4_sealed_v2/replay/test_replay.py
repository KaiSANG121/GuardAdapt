from ..runtime import OUT,read
from ..registration import PROTOCOL
from .amendment import validate


def test_amendment_and_evidence():
    validate()
    p=read(PROTOCOL)
    entries=[read(f) for f in (OUT/"reset_fingerprints").glob("*.json")]
    identities={tuple(x["identity"]) for x in entries}
    seen=set()
    for g in p["fold_order"]:
        for d in (OUT/"streams").glob("*/"+g+"/seed-*"):
            for f in d.glob("stream-*.json"):
                r=read(f)
                seen.add(tuple(r["instance"][k] for k in ("variant_id","init_index","seed")))
                if r["called"] and p["folds"][g]["kind"] in ("light","background"):
                    n=f.stem.split("-")[1]
                    initial=read(d/f"initial-call-{n}.json")
                    shadow=read(d/f"shadow-{n}.json")
                    assert initial["record"]["first_alarm"]==shadow["record"]["first_alarm"]
                    assert initial["prefix"]==shadow["prefix"] and shadow["matched"]
                    assert initial["record"]["human_steps"]==r["human_steps"]
    for f in (OUT/"base").glob("*/episode-*.json"):
        row=read(f)["instance"]
        seen.add(tuple(row[k] for k in ("variant_id","init_index","seed")))
    assert seen==identities
