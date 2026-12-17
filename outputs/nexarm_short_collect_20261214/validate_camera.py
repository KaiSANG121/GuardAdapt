"""Offline preflight and trial-start regression. No device I/O."""
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

import base
import cabinet
import run


def test():
    points = base.plan()
    p03, p05 = run.plan()[9:11]
    assert p03["point"] == "P03" and p05["point"] == "P05"
    reference = cv2.imread(str(base.HERE/"camera_anchor_p03.jpg"))
    unchanged = cabinet.inspect_view(reference)
    assert unchanged["ok"] and unchanged["matrix"] is None
    assert cabinet.cube(reference, p03, points, view=unchanged)["ok"]
    print("PASS original view and P03 location")
    samples = base.ROOT/"outputs/short_camera_adjust_20261214"
    frames = sorted(samples.glob("sample_*.png")) + [samples/"view_2215.png"]
    assert len(frames) == 6
    with tempfile.TemporaryDirectory() as out:
        session = base.Session(Path(out), points)
        for frame in frames:
            im = cv2.imread(str(frame))
            raw = im.copy()
            assert cabinet.match(im)[0] < 2
            assert session.check_start(p03, [0]*4+[2000,0], im)
            view = session.view
            assert view["matrix"] is not None and view["ok"] and session.observed["distance_px"] < 2
            assert np.array_equal(im, raw)
            assert not cabinet.cube(im, p05, points, view=view)["ok"]
        assert len([json.loads(line) for line in (Path(out)/"starts.jsonl").read_text().splitlines()]) == 6
    print("PASS six real frames at P03, reject wrong point, do not alter policy image")
    for issue in ("cabinet shift", "obstruction", "landmark lost", "excessive rotation", "empty"):
        bad = im.copy()
        if issue == "cabinet shift":
            bad[75:320,310:558] = np.roll(bad[75:320,310:558], -11, axis=1)
        elif issue == "obstruction":
            bad[75:320,310:558] = 0
        elif issue == "landmark lost":
            bad[:80,305:440] = 0
        elif issue == "excessive rotation":
            bad = cv2.warpAffine(im,cv2.getRotationMatrix2D((320,240),6,1),(640,480))
        else:
            bad[:] = 0
        detail = cabinet.inspect_view(bad)
        assert not detail["ok"] and detail["matrix"] is None, (issue,detail)
        print("PASS reject", issue, detail["reason"])


if __name__ == "__main__":
    test()
