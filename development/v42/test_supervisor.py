"""Run from a restored, patched copy, using only temporary files and local CPU."""
import os
import sys
import tempfile
import subprocess
import json
from pathlib import Path
from unittest import TestCase, main, mock
# Use a test-only namespace to avoid executing production startup hooks.
import types
package=types.ModuleType("guard_adapt.v4")
package.__path__=[str(Path(__file__).resolve().parent/"guard_adapt/v4")]
sys.modules["guard_adapt.v4"]=package
from guard_adapt.v4 import v42_supervise as s


class Supervisor(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.t = 100
        self.cfg = dict(DEADLINE_EPOCH=500, WAIT_SECONDS=6, WORKER_SECONDS=25, MAX_ATTEMPTS=5)
        self.put('fast_eval_check', dict(status='PASS', selected_mode='P'))
        self.journal = self.out / 'v42_supervision.json'
        self.proc = mock.Mock(pid=99999, returncode=1)
        self.proc.poll.return_value = 1
        self.spawn = mock.Mock(return_value=self.proc)
        self.group = mock.Mock()
        self.gpu = mock.Mock(return_value='')
        self.busy = mock.Mock(return_value=False)
        def sleep(n):
            self.t += n
        patch = mock.patch.multiple(s, OUT=self.out, busy=self.busy, disk=lambda:10**12,
            write=lambda p,d:p.write_text(json.dumps(d)),
            subprocess=mock.Mock(Popen=self.spawn, check_output=self.gpu, STDOUT=-2,
                                 TimeoutExpired=subprocess.TimeoutExpired),
            os=mock.Mock(killpg=self.group, environ={}),
            time=mock.Mock(monotonic=lambda:self.t, time=lambda:self.t, sleep=sleep))
        patch.start()
        self.addCleanup(patch.stop)

    def put(self, name, row):
        (self.out/(name+'.json')).write_text(json.dumps(row))

    def test_bad_limit(self):
        s.os.environ.update({'GA_'+k:str(v) for k,v in self.cfg.items()})
        self.assertEqual(s.limits(), self.cfg)
        s.os.environ['GA_WAIT_SECONDS']='0'
        with self.assertRaises(ValueError): s.limits()

    def test_stale_run(self):
        self.put('v42_progress', {})
        with self.assertRaises(RuntimeError): s.supervise(self.cfg)
        self.spawn.assert_not_called()

    def test_expired(self):
        with self.assertRaises(TimeoutError): s.supervise(dict(self.cfg,DEADLINE_EPOCH=99))
        self.spawn.assert_not_called()

    def test_busy(self):
        self.busy.return_value=True
        with self.assertRaises(TimeoutError): s.supervise(self.cfg)
        self.assertEqual(self.t,106)
        self.spawn.assert_not_called()
        self.group.assert_not_called()

    def test_external_gpu_user(self):
        self.gpu.return_value='112233'
        with self.assertRaises(TimeoutError): s.supervise(self.cfg)
        self.spawn.assert_not_called()
        self.group.assert_not_called()

    def test_benchmark(self):
        self.put('fast_eval_check', dict(status='FAIL',selected_mode='P'))
        with self.assertRaises(RuntimeError): s.supervise(self.cfg)
        self.spawn.assert_not_called()

    def test_stop_and_hold(self):
        for status in ['STOP','HOLD']:
            self.put('phase_b_v42_seed0_gate',dict(status=status,phase_c_released=False,sealed_hits=0))
            s.supervise(self.cfg)
        self.spawn.assert_not_called()
        self.assertFalse(self.journal.exists())

    def test_inconsistent(self):
        self.put('phase_b_v42_seed0_gate',dict(status='HOLD',phase_c_released=True,sealed_hits=0))
        with self.assertRaises(ValueError): s.supervise(self.cfg)

    def test_existing_lock(self):
        for status in ['LOCKED','NO_GO']:
            self.put('guardadapt_v4_dev_lock',dict(status=status))
            s.supervise(self.cfg)
        self.spawn.assert_not_called()
        self.assertFalse(self.journal.exists())

    def failure(self, **kwargs):
        def launch(*args, **opts):
            self.put('v42_progress', kwargs)
            return self.proc
        return launch

    def test_noise(self):
        def noisy(*args, **kwargs):
            return self.failure(episode=1,free_bytes=self.t,minimum_free_bytes=self.t)()
        self.spawn.side_effect=noisy
        with self.assertRaises(RuntimeError): s.supervise(self.cfg)
        self.assertEqual(self.spawn.call_count,3)
        self.assertEqual(s.read(self.journal)['status'],'stopped')

    def test_cap_even_with_progress(self):
        def advancing(*args, **kwargs):
            return self.failure(episode=self.t)()
        self.spawn.side_effect=advancing
        with self.assertRaises(RuntimeError): s.supervise(self.cfg)
        self.assertEqual(self.spawn.call_count,5)

    def test_restart(self):
        self.put('v42_supervision',dict(status='retry',limits=self.cfg,attempts=5,consecutive=1,last={}))
        with self.assertRaises(RuntimeError): s.supervise(self.cfg)
        self.spawn.assert_not_called()

    def test_no_takeover(self):
        self.put('v42_supervision',dict(status='running',limits=self.cfg,pid=123))
        with self.assertRaises(RuntimeError): s.supervise(self.cfg)
        self.spawn.assert_not_called()
        self.group.assert_not_called()

    def test_timeout(self):
        self.proc.poll.return_value=None
        with self.assertRaises(TimeoutError): s.supervise(self.cfg)
        self.assertEqual(self.t,125)
        self.assertTrue(self.spawn.call_args.kwargs['start_new_session'])
        self.group.assert_called_once_with(self.proc.pid,s.signal.SIGTERM)

    def test_total_beats_worker(self):
        self.proc.poll.return_value=None
        with self.assertRaises(TimeoutError): s.supervise(dict(self.cfg,DEADLINE_EPOCH=104))
        self.assertEqual(self.t,104)
        self.assertEqual(self.spawn.call_count,1)

    def test_success(self):
        def complete(*a, **kw):
            self.put('guardadapt_v4_dev_lock',dict(status='LOCKED'))
            self.proc.returncode=0
            return self.proc
        self.spawn.side_effect=complete
        s.supervise(self.cfg)
        self.assertEqual(s.read(self.journal)['status'],'terminal')
        self.group.assert_not_called()

    def test_gpu_query_error(self):
        self.gpu.side_effect=subprocess.TimeoutExpired('nvidia-smi',1)
        with self.assertRaises(subprocess.TimeoutExpired): s.supervise(self.cfg)
        self.spawn.assert_not_called()

    def test_denial(self):
        self.put('phase_b_v42_seed0_gate',dict(status='PASS',phase_c_released=True,sealed_hits=1))
        with self.assertRaises(ValueError): s.supervise(self.cfg)
        self.spawn.assert_not_called()

    def test_escalation_only_to_owned_group(self):
        self.proc.poll.return_value=None
        self.proc.wait.side_effect=[subprocess.TimeoutExpired('dummy',10),-9]
        with self.assertRaises(TimeoutError): s.supervise(self.cfg)
        self.assertEqual(self.group.call_args_list,[
            mock.call(self.proc.pid,s.signal.SIGTERM), mock.call(self.proc.pid,s.signal.SIGKILL)])

    def test_local_child(self):
        # Spawn only a disposable, isolated CPU sleeper.
        worker=subprocess.Popen([sys.executable,'-I','-S','-c','import time;time.sleep(30)'],
                                start_new_session=True)
        try:
            with mock.patch.object(s,'os',os):
                s.stop_owned(worker)
            self.assertIsNotNone(worker.poll())
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.wait()

if __name__ == '__main__':
    main()
