"""Preserve the interrupted pairing and resource evidence independently from milestone scores."""
from pathlib import Path

from ..runtime import OUT, digest, free, isolate, old_trees, read, used_bytes, write


def hashes(files):
    return {str(p.relative_to(OUT)): digest(p) for p in sorted(files)}


def main():
    isolate()
    from ..registration import LOCK, PROTOCOL, RECEIPT, verify_lock
    from ..seal import registered
    from ..wire.compat import validate
    validate()
    protocol = read(PROTOCOL)
    assert verify_lock() == protocol["hashes"]
    assert old_trees() == protocol["prior_sealed_tree_digests"]
    lines = (OUT / "worker.log").read_text().splitlines()
    alarms = [i + 1 for i, line in enumerate(lines)
              if line.strip() == 'assert shadow["first_alarm"]==rec["first_alarm"]']
    commits = {i + 1: line for i, line in enumerate(lines) if line.startswith("stream committed ")}
    dossier = read(OUT / "s2_interrupted_row_reset_digest.json")
    distinct = {k: len({r[k] for r in dossier["observations"]}) for k in dossier["observations"][0]}
    assert len(alarms) == 3 and distinct["observation/image"] > 1
    snapshot_paths = [p for p in (OUT / "streams").rglob("*") if p.is_file()]
    base = list((OUT / "base").glob("*/episode-*.json"))
    resources = read(OUT / "resources.json")
    doc = dict(status="INTERRUPTED_SHADOW_PAIRING", milestone_1_complete=False,
               method_or_threshold_changes=False, mask_or_roster_changes=False,
               method_id="v3.1", affected_group="sanity_light_08", final_interruption_method="Elapsed-ArmC",
               diagnostic_trials=len(dossier["observations"]), distinct_reset_hashes=distinct,
               finding="The same registered deployment tuple yielded different agentview images before any policy action. The first two assertions arose before v3.1 committed its 0-call Light D5 bill. A failed assertion requires called=True, so restarting until the assertion passes has altered the realized recorded deployment. The failed attempt was not staged before the assertion. Its exact bill and trajectory cannot be reconstructed from the persisted records.",
               lines_with_failed_assertion=alarms, commit_lines=commits,
               completed_streams=sum(p.name=="stream.json" for p in snapshot_paths),
               base_episodes=len(base), resource_minimum_free_bytes=resources["minimum_free_bytes"],
               free_bytes_at_check=free(), footprint_now=used_bytes(), production_role_denials=registered().sealed_hits,
               dev_lock_sha256=digest(LOCK), dev_and_old_sealed_hashes_verified=True,
               unchanged_readonly={p.name:dict(sha256=digest(p),mode=oct(p.stat().st_mode & 0o777)) for p in (PROTOCOL,RECEIPT)},
               checkpoints=hashes(snapshot_paths + base), evidence=hashes([OUT / n for n in
                    ("worker.log","supervise.log","s2_interrupted_row_reset_digest.json","resources.json")]),
               code_sha256=digest(Path(__file__)))
    write(OUT / "s2_shadow_pairing_incident.json", doc, once=True, readonly=True)
    print({k: doc[k] for k in ("completed_streams","base_episodes","distinct_reset_hashes","production_role_denials")})


if __name__ == "__main__":
    main()
