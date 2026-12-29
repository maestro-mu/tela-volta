"""Measure preselected mug regions and recover intervals for each narrow bright component."""
from pathlib import Path
import sys

import numpy as np

from i16e_full_inputs import DATA, OUT, read, save, sha
from i16e_full_screen import ff, WIDTH, HEIGHT
from i16e_stripes import opponent, ridge, spans

# x ranges from the original controls. No assumption that a new movie has any lines.
WINDOW = [(80,106),(110,135),(140,160)]
WAVES = [(215,270),(290,345),(365,425)]


def intervals(mask):
    runs = spans(mask)
    return dict(frames=int(mask.sum()), rate=float(mask.mean()), runs=runs,
                longest=max((r-l+1 for l,r in runs), default=0))


def wave_stats(traces, lo, hi):
    inside = [r for r in traces if lo<=r["x"]<hi and r["y0"]<490 and r["y1"]>=350]
    mask = np.zeros(141, bool)
    for r in inside:
        mask[r["frame"]] = True
    row = dict(x_range=[lo,hi], **intervals(mask))
    if inside:
        row.update(x0=min(r["x0"] for r in inside),x1=max(r["x1"] for r in inside),
                   y0=min(r["y0"] for r in inside),y1=max(r["y1"] for r in inside),
                   width=float(np.median([r["width"] for r in inside])),
                   strongest=max(inside,key=lambda r:r["contrast"]))
    return row


def window_stats(a, path, lo, hi):
    t,x = np.unravel_index(abs(a[:,0,lo:hi]).argmax(), (len(a),hi-lo))
    t,x=int(t),int(x)+lo
    value, support, gap, ch, _, _ = a[t,:,x].tolist()
    row = dict(x_range=[lo,hi], signed_peak=value)
    if abs(value) < 3:
        return row
    sign = np.sign(value)
    mask = sign*a[:,0,x]>=3
    l,r = next((l,r) for l,r in spans(sign*a[t,0]>=3) if l<=x<=r)
    raw = ff("-i",path,"-vf",f"select=eq(n\\,{t})","-frames:v","1","-pix_fmt","rgb24","-f","rawvideo","-")
    frame = np.frombuffer(raw,np.uint8).reshape(HEIGHT,WIDTH,3)
    d = ridge(opponent(frame),int(gap))[:,x,int(ch)]
    row.update(t=t,x=x,x0=l,x1=r,width=r-l+1,channel=int(ch),gap=int(gap),support=support,
               bins_96px=np.median(d.reshape(12,-1),1).tolist(),**intervals(mask))
    return row


def measure(case, method):
    f = DATA/(case+"_"+method)
    meta = read(f/"media.json")
    a = np.load(f/"frame.npy")
    traces = read(f/"traces.json")
    return dict(window=[window_stats(a,meta["path"],l,h) for l,h in WINDOW],
                waves=[wave_stats(traces,l,h) for l,h in WAVES])


if __name__=="__main__":
    controls = read(OUT/"inputs.json")["controls"]
    items = {case:list(v) for case,v in controls.items() if case.startswith("mug")}
    if sys.argv[1]=="before":
        assert not (OUT/"regions.json").exists()
        save(OUT/"regions.json", dict(source=sha(Path(__file__)), window=WINDOW, waves=WAVES,
             old={c:{m:measure(c,m) for m in methods} for c,methods in items.items()}))
    else:
        case = sys.argv[1]
        assert case in items and read(OUT/"regions.json")["source"]==sha(Path(__file__))
        save(OUT/case/"regions.json",measure(case,"I16E"))
