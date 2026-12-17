"""Enforce GuardAdapt's sealed-instance policy before any episode is opened."""
import json
from functools import lru_cache
from numbers import Integral
from pathlib import Path

from p2c.gates.build_splits_v2 import sealed_keys, validate

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "outputs/p2c_gate_a/phase0/splits_v2.json"


class Seal:
    def __init__(self, manifest):
        if not __debug__:
            raise RuntimeError("GuardAdapt requires enabled Python assertions")
        validate(manifest)
        sealed = manifest["test_sealed"]
        nonclean_variants, clean_pairs = sealed_keys(manifest)
        self.sealed_clean_pairs = frozenset(clean_pairs)
        self.sealed_nonclean_variants = frozenset(nonclean_variants)
        self.sealed_instance_ids = frozenset(r["instance_id"] for r in sealed)
        self.clean_variants = frozenset(variant for variant, _ in self.sealed_clean_pairs)
        if self.clean_variants & self.sealed_nonclean_variants:
            raise ValueError("Ambiguous clean identity in sealed manifest")
        if len(self.sealed_instance_ids) != len(sealed):
            raise ValueError("Repeated sealed instance")
        for r in sealed:
            if r["instance_id"] != f'{r["variant_id"]}#init={r["init_index"]}':
                raise ValueError("Inconsistent sealed identity")
        self.manifest_sha256 = manifest["manifest_sha256"]

    def check(self, row):
        variant = row["variant_id"]
        idx = row["init_index"]
        suite, sep, name = variant.partition("/")
        if suite != "libero_10" or sep != "/" or not name or "/" in name or "#" in name:
            raise ValueError("Expected a canonical libero_10/<name> variant_id")
        if row.get("name", name) != name or row.get("suite", suite) != suite:
            raise ValueError("Variant and task metadata disagree")
        if isinstance(idx, bool) or not isinstance(idx, Integral) or idx < 0:
            raise ValueError("init_index must be a nonnegative integer")
        if row.get("init_state_id", idx) != idx:
            raise ValueError("init_index and init_state_id disagree")
        instance_id = f"{variant}#init={idx}"
        if row.get("instance_id", instance_id) != instance_id:
            raise ValueError("instance_id differs from the canonical variant/init pair")
        clean = row["perturbation_type"] == "clean"
        if clean != (variant in self.clean_variants):
            raise ValueError("Clean label disagrees with the canonical task identity")
        if clean:
            assert (variant, idx) not in self.sealed_clean_pairs, "sealed clean initialization"
        else:
            test_sealed = self.sealed_nonclean_variants
            assert variant not in test_sealed, "sealed perturbation variant"
        assert instance_id not in self.sealed_instance_ids, "sealed instance"


@lru_cache(maxsize=1)
def load_seal():
    return Seal(json.loads(SPLIT.read_text()))
