"""Dev holdout evaluation at fixed numerical batch shape, without monitor features."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import gc
import hashlib
from pathlib import Path

from .runtime import OUT, configure, read, write

WIDTH = 8
RAM_RESERVE = 20 * 1024**3


def available_ram():
    with Path("/proc/meminfo").open() as stream:
        for line in stream:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable missing")


def source_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _trim_idle(active, next_row=None, limit=WIDTH):
    """Idle renderers of a different engine count against the worker cap too."""
    from guard_adapt import env_loader as loader
    keep = None
    if next_row is not None:
        engine = "original" if next_row["perturbation_type"] == "clean" else "plus"
        keep = (engine, "episode")
    idle = loader._available
    allowance = max(0, limit - active - int(keep is not None and not idle.get(keep)))
    if available_ram() < RAM_RESERVE + 2 * 1024**3:
        allowance = min(allowance, int(bool(idle.get(keep))))
    for key in sorted(idle, key=lambda k: k == keep):
        while idle[key] and sum(map(len, idle.values())) > allowance:
            loader._reap(idle[key].pop())


class Episode:
    def __init__(self, row):
        from guard_adapt.env_loader import VisualEnv
        from guard_adapt.v3.paired_eval import check
        check(row)
        self.row = row
        self.env = VisualEnv(row)
        self.t = 0

    def __enter__(self):
        self.env.__enter__()
        try:
            self.obs = self.env.reset()
            return self
        except BaseException:
            self.env.__exit__(None, None, None)
            raise

    def __exit__(self, *args):
        return self.env.__exit__(*args)

    def seed(self):
        from guard_adapt.screen_shifts_and_probe import stable_seed
        return stable_seed("policy", self.row["seed"], self.t)

    def advance(self, prediction):
        from guard_adapt.pilot_data import ident
        from guard_adapt.screen_shifts_and_probe import HORIZON
        actions, tap = prediction
        assert tap is None
        self.obs, success, advanced = self.env.step_chunk(actions[:5])
        self.t += advanced
        if success or self.t >= HORIZON:
            return dict(instance=self.row, instance_id=ident(self.row), seed=self.row["seed"],
                        success=success, steps=self.t, sealed_hits=configure().sealed_hits)


def predict(policy, observations, seeds, micro):
    """Only the final partial microbatch is padded. No empty microbatch is run."""
    if micro != 4 or not 0 < len(observations) == len(seeds) <= WIDTH:
        raise ValueError("Expected one to eight seeded observations and fixed micro 4")
    predictions = []
    for start in range(0, len(seeds), micro):
        obs = list(observations[start:start + micro])
        draws = list(seeds[start:start + micro])
        n = len(obs)
        obs.extend([obs[-1]] * (micro - n))
        draws.extend([draws[-1]] * (micro - n))
        part = policy.predict_many(obs, draws, monitor=False)
        assert len(part) == micro
        predictions.extend(part[:n])
    return predictions


def _validate(record, row):
    from guard_adapt.pilot_data import ident
    assert record["instance"] == row and record["instance_id"] == ident(row)
    assert record.get("seed", record["instance"]["seed"]) == row["seed"]
    assert type(record["success"]) is bool and 0 < record["steps"] <= 520 and record["sealed_hits"] == 0


class _Buffer:
    def __init__(self):
        self.live = {}
        self.advancing = {}


def _run_buffers(model, rows, pending, width, stats, commit):
    """Only the main thread runs policy inference. Other buffers may be stepping."""
    capacity = min(4, width)
    buffers = [_Buffer() for _ in range(2 if width == 8 else 1)]
    cursor = 0
    with ExitStack() as handles, ThreadPoolExecutor(max_workers=width) as pool:
        while cursor < len(pending) or any(b.live for b in buffers):
            for b in buffers:
                for i, future in b.advancing.items():
                    record = future.result()
                    if record is not None:
                        b.live.pop(i)[1].close()
                        commit(i, record)
                b.advancing.clear()
                while cursor < len(pending) and len(b.live) < capacity:
                    i = pending[cursor]
                    total_active = sum(len(buf.live) for buf in buffers)
                    _trim_idle(total_active, rows[i], limit=width)
                    if available_ram() < RAM_RESERVE + 2 * 1024**3:
                        raise MemoryError("Host RAM reserve insufficient for another renderer")
                    handle = ExitStack()
                    handles.callback(handle.close)
                    ep = handle.enter_context(Episode(rows[i]))
                    b.live[i] = (ep, handle)
                    cursor += 1
                    stats["peak_active"] = max(stats["peak_active"], total_active + 1)
                if not b.live:
                    continue
                ram = available_ram()
                stats["min_available_bytes"] = min(stats["min_available_bytes"], ram)
                if ram < RAM_RESERVE:
                    raise MemoryError("Host RAM reserve reached during rollout")
                eps = [ep for ep, handle in b.live.values()]
                obs = [ep.obs for ep in eps]
                seeds = [ep.seed() for ep in eps]
                if any(not f.done() for other in buffers if other is not b for f in other.advancing.values()):
                    stats["inferences_started_with_other_buffer_busy"] += 1
                actions = predict(model, obs, seeds, 4)
                b.advancing = {i: pool.submit(ep.advance, pred)
                               for (i, (ep, handle)), pred in zip(b.live.items(), actions, strict=True)}


def _evaluate(model, folder, roster, mode, *, state=None, recover=False, stats=None):
    from guard_adapt.pilot_data import ident
    from guard_adapt.v3.paired_eval import check
    import torch

    configure()
    rows = list(roster)
    records = {}
    files = [Path(folder) / f"episode-{i:03d}.json" for i in range(len(rows))]
    assert len({ident(row) for row in rows}) == len(rows)
    for i, row in enumerate(rows):
        check(row)
        if files[i].is_file():
            records[i] = read(files[i])
            _validate(records[i], row)
    if stats is None:
        stats = {}
    stats.update(peak_active=0, min_available_bytes=available_ram(), oom_retries=[],
                 inferences_started_with_other_buffer_busy=0, micro=4)
    def commit(i, record):
        _validate(record, rows[i])
        write(files[i], record)
        records[i] = record
        if state:
            state("holdout_episode", path=str(files[i]), n=len(records), total=len(rows))
    width = {"P":8, "C":4}[mode]
    while len(records) < len(rows):
        pending = [i for i in range(len(rows)) if i not in records]
        try:
            _run_buffers(model, rows, pending, width, stats, commit)
        except (torch.OutOfMemoryError, MemoryError) as err:
            if not recover or width <= 1:
                raise
            stats["oom_retries"].append(dict(width=width, micro=4, reason=str(err)))
        else:
            break
        from guard_adapt import env_loader
        env_loader._close_idle_workers()
        gc.collect()
        torch.cuda.empty_cache()
        width //= 2
    return [records[i] for i in range(len(rows))]


def evaluate(model, folder, roster, state=None):
    configure()
    receipt = read(OUT / "fast_eval_check.json")
    if receipt["status"] != "PASS" or receipt["source_sha256"] != source_hash():
        raise RuntimeError("Fast holdout evaluator requires a passing check for this source")
    mode = receipt["selected_mode"]
    selected = receipt["modes"][mode]
    if not (selected["pass"] and selected["action_max_abs"] == 0 and selected["steps_match_20"]
            and selected["success_matches_20"] == 20):
        raise RuntimeError("Selected evaluator lacks exact action, outcome, or step parity")
    return _evaluate(model, folder, roster, mode, state=state, recover=receipt["modes"]["C"]["pass"])
