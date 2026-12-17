"""Freeze the first attempt by directory rename under the original supervisor lock."""
import fcntl
import hashlib
import os
import tarfile

from ..runtime import OUT, digest, isolate, read, write

ARCHIVE = OUT / "attempt1_unseeded_archive"
MANIFEST = OUT / "s2_attempt1_archive.json"


def main():
    isolate()
    from ..wire.compat import validate
    validate()
    ARCHIVE.mkdir(exist_ok=True)
    with (OUT / "supervisor.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if MANIFEST.exists():
            assert digest(ARCHIVE / "base_and_streams.tar") == read(MANIFEST)["tar_sha256"]
            return
        incident = read(OUT / "s2_shadow_pairing_incident.json")
        docs = list(incident["evidence"]) + ["s2_shadow_pairing_incident.json"]
        for name in docs:
            data = (OUT / name).read_bytes()
            if name in incident["evidence"]:
                assert hashlib.sha256(data).hexdigest() == incident["evidence"][name]
            write(ARCHIVE / name, data, once=True, readonly=True)
        tar_path = ARCHIVE / "base_and_streams.tar"
        if not tar_path.exists():
            for name in ("base", "streams"):
                src, dst = OUT / name, ARCHIVE / name
                if not dst.exists():
                    assert src.is_dir()
                    src.rename(dst)
                assert not src.exists()
            paths = sorted(p for name in ("base","streams") for p in (ARCHIVE / name).rglob("*") if p.is_file())
            expected = {str(p.relative_to(ARCHIVE)):digest(p) for p in paths}
            for name, h in incident["checkpoints"].items():
                assert expected[name] == h
            write(ARCHIVE / "files.json", expected, once=True, readonly=True)
            staging = ARCHIVE / "base_and_streams.tar.tmp"
            with tarfile.open(staging, "w") as tar:
                for p in paths:
                    assert p.is_file() and not p.is_symlink()
                    tar.add(p, arcname=str(p.relative_to(ARCHIVE)), recursive=False)
            with staging.open("rb") as source:
                os.fsync(source.fileno())
            staging.chmod(0o444)
            staging.rename(tar_path)
        expected = read(ARCHIVE / "files.json")
        with tarfile.open(tar_path) as tar:
            members = tar.getmembers()
            assert len(members) == len(expected) and {x.name for x in members} == set(expected)
            for m in members:
                with tar.extractfile(m) as f:
                    assert hashlib.file_digest(f,"sha256").hexdigest() == expected[m.name]
        for name in ("base","streams"):
            tree = ARCHIVE / name
            if not tree.exists():
                continue
            for p in sorted(tree.rglob("*"), reverse=True):
                if p.is_dir():
                    p.rmdir()
                else:
                    assert digest(p) == expected[str(p.relative_to(ARCHIVE))]
                    p.unlink()
            tree.rmdir()
        write(MANIFEST, dict(archive=ARCHIVE.name, files_verified=len(expected),
              tar_sha256=digest(tar_path), index_sha256=digest(ARCHIVE/"files.json"),
              incident_files={n:digest(ARCHIVE/n) for n in docs}),once=True,readonly=True)
        print("Verified archive",len(expected),digest(tar_path),flush=True)

if __name__ == "__main__":
    main()
