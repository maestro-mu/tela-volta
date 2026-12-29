"""Same native pixels and playback gain for W8, A, B and I16E. Private files only."""
import json
import os

import numpy as np

from i16e_compare import ALL, OLD, OUT, WORK
from w4_screen import save_json
from inputs import sha

os.environ["REVIEW"] = str(WORK)
from media import ff, inspect


def audio(path):
    raw = ff("-i", path, "-map", "0:a", "-f", "f32le", "-")
    sound = np.frombuffer(raw, "<f4").reshape(-1, 2).astype(float)
    levels = []
    for channel in sound.T:
        rms = lambda a: float(np.mean(a*a)**.5)
        levels.append(dict(rms=rms(channel), peak=float(abs(channel).max()), clips=int((abs(channel) >= 1).sum()),
                           first_100ms_rms=rms(channel[:3200]), first_100ms_peak=float(abs(channel[:3200]).max()),
                           silent_100ms=[i//3200 for i in range(0, len(channel)-3199, 3200)
                                         if rms(channel[i:i+3200]) < .001]))
    return levels


def run():
    src = {name: (folder/"short.mp4").resolve() for name, folder in ALL.items()}
    dst = WORK/"comparison"
    dst.mkdir(mode=0o700)
    old = json.loads((OLD/"media.json").read_text())
    doc = {}
    for name, path in src.items():
        data = inspect(path, short=True)
        if name != "I16E":
            previous = old[dict(W8="w8", A="old", B="new")[name]]
            assert all(data[k] == previous[k] for k in ("sha256", "pcm", "rgb"))
        data["levels"] = audio(path)
        doc[name] = data
    args = [s for path in src.values() for s in ("-i", path)]
    ordered = "".join(f"[{i}:v]" for i in range(4))
    selected = r"select=eq(n\,0)+eq(n\,5)+eq(n\,10)+eq(n\,15)+eq(n\,21)"
    for filename, crop in (("native", ""), ("crop", ",crop=160:112:80:40")):
        filters = ";".join(f"[{i}:v]{selected}{crop},tile=5x1[v{i}]" for i in range(4))
        stack = "".join(f"[v{i}]" for i in range(4))+"vstack=4"
        ff(*args, "-filter_complex", filters+";"+stack, "-frames:v", "1", dst/(filename+".png"))
    ff(*args, "-filter_complex", ordered+"hstack=4", "-an", "-c:v", "libx264", "-crf", "0",
       "-frames:v", "22", dst/"motion.mp4")
    ff(*args, "-filter_complex", "".join(f"[{i}:a]" for i in range(4))+"concat=n=4:v=0:a=1",
       "-vn", "-c:a", "pcm_s16le", dst/"same-gain.wav")
    save_json(OUT/"media.json", dict(methods=doc, files={p.name: sha(p) for p in sorted(dst.iterdir())}))


if __name__ == "__main__":
    run()
