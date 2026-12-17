from collections import deque
import shutil
from unittest.mock import patch
from .phase3_seal import OUT, key, read, write
from .simulator import mode,registration

def evaluate(model, folder, rows, bridge):
    import torch
    from guard_adapt.v3 import paired_eval as pe
    from guard_adapt.v3.baselines.timelydagger_pca import Bridge
    from guard_adapt import screen_shifts_and_probe as screen
    from guard_adapt.pilot_data import ident
    g=registration()
    for row in rows:
        g.require(row,"evaluate")
    expected={key(r):(i,r) for i,r in enumerate(rows)}
    assert len(expected)==len(rows)
    records={}
    todo=[]
    for i,row in enumerate(rows):
        path=folder/f"episode-{i:03d}.json"
        if path.exists():
            rec=read(path)
            assert rec["instance"]==row and rec["instance_id"]==ident(row)
            records[key(row)]=rec
        else:
            todo.append(row)
    class Episode(screen._Episode):
        def __init__(self,model,row):
            super().__init__(model,row)
            self.bridge=Bridge(bridge.mean,bridge.basis)
            self.smooth=[]
        def advance(self,args):
            (a,z),lat=args
            self.smooth.append(self.bridge.step(z)[1])
            rec=super().advance(args)
            if rec is not None:
                rec.update(dd=self.risks,bridge=self.smooth,t=list(range(0,self.t,5)))
            return rec
    def commit(rec):
        k=key(rec["instance"])
        i,row=expected[k]
        g.require(row,"evaluate")
        assert row==rec["instance"] and k not in records
        assert len(rec["t"])==len(rec["dd"])==len(rec["bridge"])==rec["replans"]
        rec["instance_id"]=ident(row)
        rec["pair_seed"]=row["seed"]
        write(folder/f"episode-{i:03d}.json",rec)
        records[k]=rec
    with torch.no_grad(),mode("evaluate"),patch.object(screen,"_Episode",Episode),patch.object(screen,"OUT",OUT):
        screen.autonomous_many(pe._Lanes(model),todo,commit,batch_size=4)
    return [records[key(row)] for row in rows]
