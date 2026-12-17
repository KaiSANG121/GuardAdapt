import unittest
from .phase3_seal import LeakageError, Phase3Seal, build, historical, key, read, ROOT

class AdmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=build()
        cls.g=Phase3Seal(cls.p)

    def test_disjoint(self):
        dev,_=historical()
        self.assertFalse(set(self.p["folds"]) & dev)
        for f in self.p["folds"].values():
            for row in f["main"]:
                self.g.require(row,"evaluate")
            for row in f["stream"]:
                self.g.require(row,"deploy")
                self.g.require(row,"train")
                with self.assertRaises(LeakageError):
                    self.g.require(row,"evaluate")

    def test_all_held_roles(self):
        for r in self.g.hold.values():
            for purpose in ("deploy","train","anchor","clean_replay"):
                with self.assertRaises(LeakageError):
                    self.g.require(r,purpose)

    def test_executable_boundaries(self):
        from unittest.mock import patch
        from . import streams
        with patch.object(streams, "registration", return_value=self.g):
            for row in self.g.hold.values():
                with self.assertRaises(LeakageError):
                    streams.deploy(None,row,"GuardAdapt",None,None)
                human,success=[],[]
                with self.assertRaises(LeakageError):
                    streams.append_training(row,([1],[2]),human,success)
                self.assertEqual((human,success),([],[]))

    def test_identity(self):
        r=next(iter(self.g.stream.values()))
        for bad in (dict(r,seed=0),dict(r,task="alias"),dict(r,init_index=True)):
            with self.assertRaises(LeakageError):
                self.g.require(bad,"deploy")

    def test_original_training_seal(self):
        from guard_adapt.clean_pools import sample_provenance
        from guard_adapt.v3.seal_v3 import SealV3
        rows=read(ROOT/"outputs/guard_adapt_gate0/pilot/clean_anchor_source.json")
        clean=sample_provenance(100)
        self.assertEqual(rows,clean)
        self.assertEqual(len(rows),100)
        for role,pool in (("anchor",rows),("clean_replay",clean)):
            for row in pool:
                self.g.require(row,role)
                SealV3.from_disk().assert_open(*key(row))
        self.assertEqual(SealV3.from_disk().sealed_hits,0)
