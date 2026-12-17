"""Anchor the completed GuardAdapt archive and all explicitly protected historical trees."""
import hashlib
import os
import shutil
import stat
import subprocess

from guard_adapt.v3.phase3.phase3_seal import OUT, ROOT, V3, B2, read, write

FAIR = V3 / "phase3_sealed_fair"
MANIFEST = FAIR / "archived_guardadapt_manifest.json"


def digest_file(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def entries():
    source = ROOT / "guard_adapt"
    roots = [OUT, B2, V3 / "overnight_p1_p2a", V3 / "sealed_manifests",
             source / "v3/phase3", source / "v3/baselines", ROOT / "libero_probe",
             *source.glob("*.py"), *(source / "v3").glob("*.py")]
    def visit(path):
        mode = path.lstat().st_mode
        rel = str(path.relative_to(ROOT))
        if stat.S_ISLNK(mode):
            target = os.readlink(path)
            yield rel, {"symlink": target, "sha256": hashlib.sha256(os.fsencode(target)).hexdigest()}
        elif stat.S_ISREG(mode):
            yield rel, digest_file(path)
        elif stat.S_ISDIR(mode):
            for child in sorted(path.iterdir()):
                yield from visit(child)
        else:
            raise ValueError(f"Unexpected object under archive: {rel}")
    return dict(pair for root in roots for pair in visit(root))


def verify_manifest():
    m = read(MANIFEST)
    assert m["status"] == "PASS"
    receipt = FAIR / "stage0_acceptance.json"
    if receipt.is_file():
        assert read(receipt)["manifest_sha256"] == digest_file(MANIFEST)
    now = entries()
    old = m["files"]
    differences = [k for k in old.keys() | now.keys() if old.get(k) != now.get(k)]
    assert not differences, (len(differences), differences[:20])
    return m


def publish_acceptance(summary, file_count):
    if not (FAIR / "PROGRESS.md").exists():
        write(FAIR / "PROGRESS.md", ("# GuardAdapt Phase 3 Fair\n\n"
          "Stage 0 通过。冻结 505 局，低偏移 4 条流，GuardAdapt 30 条流、60 个检查点。\n\n"
          f"已锚定 {file_count:,} 份历史文件和符号链接。GPU 计算进程为 0。\n").encode())
    write(FAIR / "stage0_acceptance.json", dict(**summary, protected_files=file_count,
          manifest_sha256=digest_file(MANIFEST)), once=True)


def accept():
    from guard_adapt.v3.phase3.verify import verify
    from guard_adapt.v3.phase3.statistics import frozen_report
    if MANIFEST.exists():
        m = verify_manifest()
        publish_acceptance(m["stage0"], m["file_count"])
        return m["stage0"]
    p = read(OUT / "phase3_protocol.json")
    frozen = [read(f) for f in sorted((OUT / "frozen").glob("episode-*.json"))]
    assert len(frozen) == 505
    for row, episode in zip(p["original"] + p["extra"], frozen, strict=True):
        assert row == episode["instance"] and row["seed"] == episode["pair_seed"]
    assert not list((OUT / "sanity").rglob("samples-*.pkl.gz"))
    audits = read(OUT / "p3_1_frozen_sealed_audit.json"), read(OUT / "p3_2_sanity_sealed.json")
    assert audits[0] == frozen_report(p, frozen)
    sanity = [read(f) for f in sorted((OUT / "sanity").glob("*/*/stream.json"))]
    assert len(sanity) == 4 and audits[1]["n"] == 60 and audits[1]["k_cap"] == 5
    assert sorted(sanity, key=lambda s:s["variant_id"]) == sorted(audits[1]["streams"], key=lambda s:s["variant_id"])
    ga = OUT / "main/GuardAdapt"
    streams = list(ga.glob("*/*/stream.json"))
    assert len(streams) == 30 and len(list(ga.glob("*/*/*/cell.json"))) == 60
    pairs = set()
    for path in streams:
        s = read(path)
        assert s["method"] == "GuardAdapt" and s["targets"] == [5, 10]
        assert s["cells"] == [read(path.parent / f"k{k}/cell.json") for k in (5,10)]
        pairs.add((s["variant_id"], s["stream_seed"]))
    expected = {(v, i) for v,f in p["folds"].items() if f["kind"] in ("camera", "noise") for i in (0,1,2)}
    assert pairs == expected and len(expected) == 30
    assert not list(ga.rglob("samples-*.pkl.gz"))
    # nvml compute accounting excludes the host display driver.
    apps = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_memory",
                                    "--format=csv,noheader,nounits"], text=True).strip()
    assert not apps, apps
    memory = subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.used,memory.free",
                                     "--format=csv,noheader"], text=True).strip()
    old_flow = OUT / "main/FlowDAgger"
    fragments = FAIR / "legacy_incomplete/FlowDAgger"
    if old_flow.exists():
        assert not list(old_flow.rglob("stream.json")), "Cannot move a committed historical stream"
        fragments.parent.mkdir(parents=True, exist_ok=True)
        assert not fragments.exists()
        old_flow.rename(fragments)
    result = verify(p, frozen, require_complete=False)
    assert result["status"] == "PASS"
    summary = dict(frozen=505, sanity_streams=4, guardadapt_streams=30, guardadapt_cells=60,
                   guardadapt_temp_samples=0, gpu_compute_pids=[], gpu_memory=memory,
                   archived_incomplete_flow=str(fragments) if fragments.exists() else None,
                   archive_verify=result, free_GB=shutil.disk_usage(OUT).free/1e9)
    assert summary["free_GB"] > 150
    files = entries()
    write(MANIFEST, dict(status="PASS", stage0=summary, file_count=len(files),
                         path_root=str(ROOT), files=files), once=True)
    publish_acceptance(summary, len(files))
    return summary


if __name__ == "__main__":
    print(accept(), flush=True)
