"""Pure protocol and scoring checks. No network or robot dependencies."""
import contextlib, io, json, tempfile, unittest.mock
from pathlib import Path
import run

class Fake:
    def __init__(self):
        self.enabled=False
        self.count=1
    def health(self):
        return dict(status='ok', checkpoint=run.BASE, guardadapt_enabled=True, adapting=False,
                    merge_for_inference=True, action_horizon=20, update_count=self.count,
                    adapter_enabled=self.enabled, adapters_merged=self.enabled,
                    weight_mode='merged' if self.enabled else 'base_only')
    def set_adapter_mode(self, enabled, merge_for_inference, load_path=None):
        if load_path:
            self.count=next(n for p,_,n in run.MODELS.values() if str(p)==load_path)
        self.enabled=enabled
        return self.health()
for model in run.MODELS:
    with tempfile.TemporaryDirectory() as tmp, unittest.mock.patch.object(run,'verify'):
        out=Path(tmp)
        pair=run.Session(model,out)
        fake=Fake()
        with contextlib.redirect_stdout(io.StringIO()):
            for i,item in enumerate(pair.order,1):
                h=pair.select(fake,i)
                assert item['point']=='D10 D06 D03 D09 D01 D07 D04 D08 D02 D05'.split()[(i-1)//2]
                assert h['adapter_enabled']==(i in [2,4,5,7,9,11,14,16,18,19])
                data=pair.metadata(i,h)
                assert data['weight_verified']
                data.update(outcome='fail' if i in (7,13) else 'success',human_steps=0,guardadapt=False)
                path=out/f'clean_ep{i:02}_fake'/'meta.json'
                path.parent.mkdir()
                path.write_text(json.dumps(data))
                pair.record(data)
            pair.restore(fake)
            assert not fake.enabled and fake.count==1
        s=run.score(out, model)
        assert s['completed_pairs']==10 and s['base_success']==s['adapted_success']==9 and s['loss']==['D09'] and s['gain']==['D04']
        data['outcome']='abort'
        path.write_text(json.dumps(data))
        s=run.score(out,model)
        assert s['completed_pairs']==9 and s['incomplete']==['D05'] and s['delta_pp']==0
        data['outcome']='success'
        data['weight_verified']=False
        path.write_text(json.dumps(data))
        assert run.score(out,model)['incomplete']==['D05']
print('OK')
