"""Offline regression tests. No robot, camera devices, inference or service requests."""
import unittest,tempfile,json,contextlib,io
from pathlib import Path
import cv2
import run,cabinet

class Client:
    def health(self):
        return dict(run.BASE_EXPECTED,update_count=1)

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name)
        self.rows=run.plan()
        self.ref=cv2.imread(str(run.HERE/'clean.jpg'))
        self.h=Client().health()
        self.s=run.Session(self.folder,self.rows[:5],1)

    def test_gate(self):
        self.assertEqual(self.s.select(Client(),1),self.h)
        for k,v in [('adapting',True),('weight_mode','merged'),('adapter_enabled',True),
                    ('adapters_merged',True),('checkpoint','other')]:
            self.assertFalse(run.base({**self.h,k:v}))
        with self.assertRaises(SystemExit):
            run.Session(self.folder,self.rows[:5],9).select(Client(),1)
        self.assertTrue(self.s.check_start(1,[2040]*6,self.ref))
        self.assertFalse(self.s.check_start(2,[2040]*6,self.ref))
        self.assertFalse(self.s.metadata(1,dict(self.h,update_count=2))['weight_verified'])
        self.assertLess(cabinet.match(cv2.imread(str(run.HERE/'candidate.jpg')))[0],2)
        with self.assertRaises(SystemExit):
            self.s.check_start(1,[544]*6,self.ref)

    def test_stages(self):
        def save(s,i,label,attempt,j5=2040):
            folder=s.out/attempt
            folder.mkdir()
            s.observed=dict(ok=True)
            meta=dict(**s.metadata(i,self.h),mode='LIVE',checkpoint=run.BASE,guardadapt=False,
                had_handoff=False,human_steps=0,steps_executed=1,adapter_enabled=False,episode_dir=str(folder),
                fps=20,execute_steps=10,chunk_blend_steps=3,outcome=label)
            run.write_json(folder/'meta.json',meta)
            (folder/'trajectory.jsonl').write_text(json.dumps(dict(step=0,state=[j5]*6))+'\n')
            s.record(meta)
        with self.assertRaises(SystemExit):
            run.next_block(self.rows,{},'shift')
        for stage,n in zip(run.STAGES,[5,10,5]):
            done,_=run.history(self.folder,self.rows)
            block=run.next_block(self.rows,done,stage)
            self.assertEqual(len(block),n)
            args=run.launch_args(self.folder,block)
            self.assertEqual(args[args.index('--num-episodes')+1],str(n))
            self.assertNotIn('--guardadapt',args)
            dest=self.folder/stage
            dest.mkdir()
            s=run.Session(dest,block,1)
            if stage=='clean1':
                self.assertEqual([r['point'] for r in block],['P10','P03','P08','P01','P05'])
                with self.assertRaises(SystemExit):
                    save(s,1,'abort','void')
                self.assertEqual(run.history(self.folder,self.rows)[0],{})
            for i,r in enumerate(block,1):
                label='fail' if r['trial'] in (1,9,12) else 'success'
                save(s,i,label,str(i))
                d,_=run.history(self.folder,self.rows)
                if i<n:
                    self.assertEqual(run.next_block(self.rows,d,stage),block[i:])
                elif stage!='clean2':
                    with self.assertRaises(SystemExit):
                        run.next_block(self.rows,d,stage)
        self.assertFalse(run.next_block(self.rows,d))
        stats=run.score(self.folder,self.rows,True)
        self.assertEqual(stats['complete_pairs'],10)
        self.assertEqual(stats['Clean']['success'],9)
        self.assertEqual(stats['Shift_A']['success'],8)
        self.assertEqual(stats['clean_only_wins'],1)
        self.assertEqual(len(stats['excluded']),1)
        with self.assertRaises(SystemExit):
            save(s,1,'success','j5_fault',544)
        with self.assertRaises(SystemExit):
            run.history(self.folder,self.rows)

    def test_old_frames(self):
        raw=run.HERE.parent/'clean_pairs_analysis_20261214'/'raw'
        paths=sorted(raw.glob('*/frames/front_00000.jpg'))
        if not paths:
            self.skipTest('R2 archive is on Mac')
        self.assertEqual(len(paths),20)
        for i,p in enumerate(paths):
            point='P%02d'%[10,9,1,8,3,6,5,7,2,4][i//2]
            im=cv2.imread(str(p))
            self.assertGreaterEqual(cabinet.match(im)[0],2)
            result=[r['point'] for r in self.rows if r['scene']=='Clean' and cabinet.cube(im,r,self.rows)['ok']]
            self.assertEqual(result,[point])

if __name__=='__main__':
    with contextlib.redirect_stdout(io.StringIO()):
        unittest.main(verbosity=2)

