"""One-shot boat run. Compare each hidden block as it arrives, releasing it before the next."""
import hashlib
import json
import os
from pathlib import Path
import threading

import numpy as np

from analysis import stats
from i16e_inputs import FOLDERS, OUT, inputs, v, w4_short
from i16e_convert import WORK, FINAL, capacity
from w4_screen import save_csv, save_json, read_csv

SHORT = WORK / "short_boat_i16e"
OBS = Path("../observer")
ROWS = np.arange(8) * 584 // 7
SEGMENTS = {"text": slice(0, 91), "audio": slice(91, 165), "video": slice(165, 585)}
FIFO = SHORT / "hidden.f32"


def norms(x, ref):
    x, ref = x.astype(float, copy=False), ref.astype(float, copy=False)
    delta = x-ref
    sq = lambda t: float(np.einsum("i,i", t.ravel(), t.ravel()))
    a, b, d = sq(x), sq(ref), sq(delta)
    dot = float(np.einsum("i,i", x.ravel(), ref.ravel()))
    assert np.isfinite(a+b+d+dot) and b > 0 and a > 0
    peak = int(np.abs(delta).argmax())
    return dict(sum_sq=a, ref_sq=b, diff_sq=d, dot=dot, rel=(d/b)**.5,
                cos=dot/(a*b)**.5, rms_ratio=(a/b)**.5, maximum=float(abs(delta.flat[peak])), peak=peak)


def split_hidden(step, block, method, x, ref):
    at = dict(step=step, block=block, method=method)
    segs = [dict(**at, segment=name, **norms(x[sl], ref[sl])) for name, sl in SEGMENTS.items()]
    for row in segs:
        row["peak"] += SEGMENTS[row["segment"]].start*5376
    total = {k: sum(r[k] for r in segs) for k in ("sum_sq", "ref_sq", "diff_sq", "dot")}
    a, b, d, dot = total.values()
    peak = max(segs, key=lambda r: r["maximum"])
    for row in segs:
        row["fraction"] = row["diff_sq"]/d if d else 0.
    return dict(**at, **total, rel=(d/b)**.5, cos=dot/(a*b)**.5, rms_ratio=(a/b)**.5,
                maximum=peak["maximum"], peak=peak["peak"]), segs


def consume(stream, base, sample):
    digest = hashlib.sha256()
    shape = w4_short.SHAPE
    data = np.empty(shape[2:], dtype="<f4")
    ref = np.empty_like(data)
    hidden, segments = [], []
    with stream, base, sample:
        for step in range(8):
            for block in range(50):
                assert stream.readinto(data) == base.readinto(ref) == data.nbytes
                digest.update(data)
                if step == block == 0:
                    data.tofile(SHORT / "585-w4-output")
                if block in (38, 39):
                    data[ROWS].tofile(sample)
                row, parts = split_hidden(step, block, "I16E", data, ref)
                hidden.append(row)
                segments.extend(parts)
        assert not stream.read(1) and not base.read(1)
    save_json(SHORT/"stream.json", dict(sha256=digest.hexdigest(), bytes=400*data.nbytes,
                                       block_bytes=data.nbytes, hidden=hidden, segments=segments))


def render():
    from run import monitor
    model = json.loads((OUT/"model.json").read_text())
    observer = json.loads((OBS/"observer.json").read_text())
    before = json.loads((OUT/"preflight_before.json").read_text())
    assert not SHORT.exists() and not (WORK/"render.started").exists()
    assert v.sha(FINAL) == model["sha256"] and v.sha(OBS/"tela") == observer["binary"]
    assert before["prompt"] == v.sha(w4_short.PROMPT) and inputs.knots == before["knots"]
    assert len(read_csv(OUT/"bench.csv")) == 60
    assert json.loads((OUT/"tests.json").read_text())["pre_render_pass"]
    args = inputs.args("boat", 4, False, True)
    args[args.index("--checkpoint")+1] = str(FINAL.resolve())
    args[args.index("--prompt")+1] = "@" + str(w4_short.PROMPT)
    assert "--ref" not in args and args[-1] == "-o"
    cmd = [str((OBS/"tela").resolve()), *args, str((SHORT/"short.mp4").resolve())]
    free = capacity()
    os.environ.pop("CALIBRATION", None)
    os.environ.update(CAPTURE=str(SHORT.resolve()), DETAIL="1")
    SHORT.mkdir(mode=0o700)
    os.mkfifo(FIFO, 0o600)
    expected = stats(FOLDERS["W8"])[0]["inputs"]
    assert len(expected) == 21
    with os.fdopen(os.open(FIFO, os.O_RDONLY | os.O_NONBLOCK), "rb") as pipe, (
            FOLDERS["W8"]/"hidden.f32").open("rb") as base, (SHORT/"h38_39.f32").open("xb") as sample:
        keeper = os.open(FIFO, os.O_WRONLY)
        os.set_blocking(pipe.fileno(), True)
        thread = threading.Thread(target=consume, args=(pipe, base, sample))
        thread.start()
        try:
            save_json(WORK/"render.started", cmd)
            wall = monitor(cmd, SHORT)
        finally:
            os.close(keeper)
            thread.join()
    assert stats(SHORT)[0]["inputs"] == expected
    stream = json.loads((SHORT/"stream.json").read_text())
    assert len(stream["hidden"]) == 400 and len(stream["segments"]) == 1200
    done = dict(command=cmd, wall=wall, free_before=free, free_after=capacity(), observer=observer,
                hidden_sha256=stream["sha256"], stream_bytes=stream["bytes"],
                files={p.name: v.sha(p) for p in SHORT.iterdir() if p.is_file()})
    save_json(WORK/"render.completed", done)
    save_json(OUT/"render.json", done)
    print(wall, flush=True)


if __name__ == "__main__":
    render()
