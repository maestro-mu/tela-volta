"""Screen original RGB frames for fixed columns, local ridges and drifting steam marks."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import maximum_filter1d

GAPS = (2, 5, 12, 24)
THRESHOLD = {"frame": 3, "local": 12, "steam": 24}
CHANNELS = ("Y", "R-G", "B-G")
RATIO = 0.60
HEIGHT = 1152
WIDTH = 640


def opponent(rgb):
    r, g, b = np.moveaxis(rgb.astype(np.float32), 2, 0)
    return np.stack((.299*r+.587*g+.114*b, r-g, b-g), axis=-1)


def ridge(a, gap):
    # Preserve a column only if the centre is on the same side of both flanks.
    out = np.zeros_like(a)
    mid = a[:, gap:-gap]
    out[:, gap:-gap] = (np.maximum(0, mid-np.maximum(a[:, :-2*gap], a[:, 2*gap:])) -
                        np.maximum(0, np.minimum(a[:, :-2*gap], a[:, 2*gap:])-mid))
    return out


def score(d, threshold):
    median = np.median(d, axis=0)
    same = np.mean(np.where(median >= 0, d >= threshold/2, d <= -threshold/2), axis=0)
    return np.where(same >= RATIO, median, 0), same


def signals(rgb):
    assert rgb.shape == (HEIGHT, WIDTH, 3)
    z = opponent(rgb[1::3])
    output = {}
    for kind in THRESHOLD:
        output[kind] = np.zeros((6, WIDTH), dtype=np.float32)

    def record(kind, d, gap, height, step, start):
        # Every column retains the strongest qualified window and channel.
        size = THRESHOLD[kind]
        total = (len(d)-height)//step+1
        view = np.lib.stride_tricks.sliding_window_view(d, height, axis=0)[::step]
        m, share = score(np.moveaxis(view, -1, 0), size)
        assert len(m) == total
        ix = abs(m).transpose(1,0,2).reshape(WIDTH,-1).argmax(1)
        win, ch = divmod(ix, d.shape[-1])
        cols = np.arange(WIDTH)
        values = m[win, cols, ch]
        selected = abs(values)>abs(output[kind][0])
        details = np.array([values, share[win, cols, ch], np.full(WIDTH, gap),
                            ch, start+win*step*3, start+win*step*3+height*3])
        output[kind][:, selected] = details[:, selected]

    for gap in GAPS:
        d = ridge(z, gap)
        record("frame", d, gap, len(d), len(d), 0)
        record("local", d, gap, 32, 16, 0)
        if gap in (5, 12):
            roi = d[40:176, :, :1]
            drift = np.concatenate([maximum_filter1d(s*roi, 25, axis=1, mode="constant")
                                    for s in (1, -1)], axis=2)
            drift[:, :160] = 0
            drift[:, 480:] = 0
            record("steam", drift, gap, 20, 4, 120)
    steam = output["steam"]
    steam[0,steam[3]==1] *= -1
    steam[3] = 0
    return output


def spans(mask):
    changes = np.diff(np.r_[False,mask,False].astype(np.int8))
    return list(zip(np.flatnonzero(changes==1).tolist(), (np.flatnonzero(changes==-1)-1).tolist()))


def selftest():
    y, x = np.indices((HEIGHT, WIDTH))
    flat = np.repeat((95+x//32)[:,:,None], 3, axis=2).astype("u1")
    seen = {}
    for t in range(10):
        frame = flat.copy()
        if 2 <= t <= 7:
            frame[:, 101:104] += 12
        if 1 <= t <= 4:
            frame[:, 330:339] -= 17
        frame[:,500:502,0] += 18
        frame[:,500:502,1] -= 9
        frame[620:794,200:205] += 30
        frame[:,535+t*6:] += 38
        for yy in range(375,465):
            xx = 275 + round(8*np.sin(yy/10))
            frame[yy, xx:xx+4] += 60
        s = signals(frame)
        full = np.where(abs(s["frame"][0]) >= THRESHOLD["frame"])[0]
        for col in full:
            seen.setdefault(int(col),[]).append(t)
        assert not any(535 <= c for c in full)
        assert abs(s["local"][0,202]) >= 25 and abs(s["steam"][0,275]) >= 45
    assert seen == {**{i:list(range(2,8)) for i in range(101,104)},
                    **{i:list(range(1,5)) for i in range(330,339)}, **{i:list(range(10)) for i in (500,501)}}
    blank = signals(flat)
    assert not any((abs(val[0])>=THRESHOLD[k]).any() for k,val in blank.items())
    import hashlib
    doc = dict(detector_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), thresholds=THRESHOLD,
               gaps=GAPS, ratio=RATIO, expected_recovered=seen, moving_step_full=0, rectangle_full=0,
               rectangle_local=True, zigzag_local=True, blank=0)
    Path("evidence/detector.json").write_text(json.dumps(doc, indent=2)+"\n")
    print("synthetic checks passed", doc["detector_sha256"])


if __name__ == "__main__":
    selftest()
