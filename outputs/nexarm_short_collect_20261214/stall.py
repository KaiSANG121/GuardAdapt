"""Advisory trigger for short-collection episodes only. No commands or server changes."""
import numpy as np

# Two replan intervals. Use all observations so that a move and return isn't mistaken for rest.
FAST = dict(min_steps=60, window=20, arm_span=20, grip_span=50, ema_gain=0.02,
            grip_open_below=1600, progress_below=0.5,
            closing_from=1900, closing_grip_span=200, closing_arm_span=35)


def fast_stall(rows, chunks, state, mon):
    """Called before appending the current pre-handoff chunk. Record the decision inputs."""
    n = len(rows)
    w = FAST["window"]
    if n < FAST["min_steps"] or not mon.get("active") or len(chunks) < 2:
        return None
    start = chunks[-2]
    if start["step"] != n - w or start["phase"] != "pre" or chunks[-1]["step"] != n - 10:
        return None
    if not all(c["monitor"].get("active") for c in chunks[-2:]):
        return None
    poses = np.asarray([r["state"] for r in rows[-w:]] + [state], dtype=float)
    span = np.ptp(poses, axis=0)
    arm, grip = float(max(span[:5])), float(span[5])
    gain = float(mon["ema"] - start["monitor"]["ema"])
    # A steady grip while pulling and a pause near completion are normal.
    open_grip = bool(np.max(poses[:,5]) < FAST["grip_open_below"])
    still = open_grip and arm <= FAST["arm_span"] and grip <= FAST["grip_span"]
    # Grip changes near the handle while arm and task progress stall.
    closing = bool(np.max(poses[:,5]) >= FAST["closing_from"] and grip >= FAST["closing_grip_span"]
                   and arm <= FAST["closing_arm_span"])
    hit = (still or closing) and mon["ema"] < FAST["progress_below"] and gain <= FAST["ema_gain"]
    return dict(alarm=bool(hit), arm_span=arm, grip_span=grip, ema_gain=gain,
                open_grip=open_grip, closing_stall=closing)


def alarm_source(mon, fast):
    if mon["alarm"]:
        return "max_stall"
    if fast and fast["alarm"]:
        return "grip_stall" if fast.get("closing_stall") else "fast_stall"
    return None
