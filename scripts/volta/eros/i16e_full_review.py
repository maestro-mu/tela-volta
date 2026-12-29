"""Produce local full-size review panels and numeric screening summaries from verified originals."""
import json
from pathlib import Path
import subprocess as sp
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from i16e_full_inputs import CASES, OUT, DATA, REVIEW, read, save, sha
from i16e_full_screen import frames, FRAMES, THRESHOLD, CHANNELS, spans, audio
from i16e_full_tables import write
from media import ff

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
LABEL = ImageFont.truetype(FONT, 18)
NAMES = ("W8","A","B","I16E")


def candidates(case, m, key, a):
    # One row per qualifying x and direction. Width is measured on the peak frame.
    response = a[:,0]
    for x in range(640):
        for sign in (1,-1):
            values = sign*response[:,x]
            active = values >= THRESHOLD[key]
            periods = spans(active)
            if not periods:
                continue
            t = int(values.argmax())
            value, support, gap, channel, y0,y1 = a[t,:,x].tolist()
            left, right = next((l,r) for l,r in spans(sign*response[t]>=THRESHOLD[key]) if l<=x<=r)
            yield dict(case=case,method=m,kind=key,x=x,peak_frame=t,value=value,channel=CHANNELS[int(channel)],
                       y0=int(y0),y1_exclusive=int(y1),gap=int(gap),support=support,
                       x0=left,x1=right,width=right-left+1,frames=int(active.sum()),rate=float(active.mean()),
                       longest=max(r-l+1 for l,r in periods),periods=" ".join(f"{l}-{r}" for l,r in periods))


def strongest(a, key):
    t, x = np.unravel_index(abs(a[:,0]).argmax(),a[:,0].shape)
    active = abs(a[:,0])>=THRESHOLD[key]
    value, share, gap, ch, lo, hi = a[t,:,x].tolist()
    return dict(t=int(t),x=int(x),value=value,channel=CHANNELS[int(ch)],support=share,gap=int(gap),
                y0=int(lo),y1=int(hi),qualifying_frames=int(active.any(1).sum()),
                qualifying_columns=int(active.any(0).sum()),peak_occurrences=int(active[:,x].sum()))


def compare_video(paths, dest):
    identity = {m:{"path":str(path), "sha256":sha(path)} for m,path in paths.items()}
    manifest = dest.with_suffix(".json")
    if dest.exists():
        assert read(manifest) == dict(inputs=identity, sha256=sha(dest))
    inputs = [v for path in paths.values() for v in ("-i",path)]
    parts = []
    for j, m in enumerate(paths):
        label = m+("   /   regular" if dest.parent.name==CASES[1] and m in ("W8","I16E") else "")
        parts.append(f"[{j}:v]pad=640:1200:0:48:color=0x09101b,drawtext=fontfile={FONT}:"
                     f"text='{label}':fontcolor=white:fontsize=23:x=18:y=10[v{j}]")
    f = ";".join(parts)+";"+"".join(f"[v{j}]" for j in range(len(paths)))+f"hstack=inputs={len(paths)}[out]"
    if not dest.exists():
        ff(*inputs,"-filter_complex",f,"-map","[out]","-an","-c:v","libx264","-crf","14","-preset","fast",
           "-threads","4","-pix_fmt","yuv420p","-movflags","+faststart",dest)
    result = json.loads(sp.check_output(["ffprobe","-v","error","-show_streams","-of","json",dest]))
    v, = result["streams"]
    assert (v["width"],v["height"],v["nb_frames"],v["avg_frame_rate"])==(640*len(paths),1200,"141","24/1")
    ff("-i",dest,"-f","null","-")
    if not manifest.exists():
        save(manifest,dict(inputs=identity,sha256=sha(dest)))
    wav = dest.with_name("same_gain.wav")
    silence = bytes(16000*2*4)
    chunks = [ff("-i",path,"-map","0:a","-f","f32le","-") for path in paths.values()]
    if not wav.exists():
        sp.run(["ffmpeg","-v","error","-xerror","-n","-f","f32le","-ar","32000","-ac","2","-i","-",
                "-c:a","pcm_f32le",wav],input=silence.join(chunks),check=True)
    assert ff("-i",wav,"-f","f32le","-")==silence.join(chunks)


def panel(images, dest):
    w,h = next(iter(images.values())).size
    canvas = Image.new("RGB",(len(images)*w,h+36),"#09101b")
    draw = ImageDraw.Draw(canvas)
    for j,(m,img) in enumerate(images.items()):
        canvas.paste(img,(j*w,36))
        draw.text((j*w+10,6),m,font=LABEL,fill="white")
    canvas.save(dest)


def build(case):
    methods = list(NAMES) if case==CASES[1] else ["W8","A","I16E"]
    d = REVIEW/case
    out = OUT/case
    out.mkdir(exist_ok=True)
    media, summary, paths, rows, lines = {}, {}, {}, [], []
    for m in methods:
        f = DATA/(case+"_"+m)
        media[m] = read(f/"media.json")
        movie = Path(media[m]["path"])
        assert sha(movie)==media[m]["sha256"]
        if case==CASES[1] and m in ("W8","I16E"):
            regular = read(OUT/(case+"_"+m+"_normal.json"))
            check = regular["media"]
            assert check["sha256"] == sha(Path(regular["path"]))
            same = {k:media[m][k]==check[k] for k in ("sha256","pcm","rgb")}
            q = audio(Path(regular["path"]))
            same["pts"] = q["pts_sha"]==media[m]["pts_sha"] and q["time_base"]==media[m]["time_base"]
            media[m]["regular_match"] = same
            if not (same["rgb"] and same["pcm"] and same["pts"]):
                raise ValueError(f"{case} {m} needs separate regular and observed reviews: {same}")
            movie = Path(regular["path"])
        paths[m] = movie
        for ch, v in enumerate(media[m]["channels"]):
            v["db_w8"] = float(20*np.log10(v["rms"]/media["W8"]["channels"][ch]["rms"]))
        summary[m] = {}
        for key in THRESHOLD:
            a = np.load(f/(key+".npy"))
            rows.extend(candidates(case,m,key,a))
            summary[m][key] = strongest(a,key)
        for r in read(f/"traces.json"):
            lines.append(dict(method=m,**r))
    write(out/"stripes.csv", rows, ("case method kind x peak_frame value channel y0 y1_exclusive "
                                    "gap support x0 x1 width frames rate longest periods").split())
    if lines:
        write(out/"strokes.csv",lines)
    save(out/"media.json",media)
    save(out/"peaks.json",summary)
    compare_video(paths,d/"compare_silent.mp4")
    crops = {}
    for m in methods:
        for k,peak in summary[m].items():
            if not peak["qualifying_frames"]:
                continue
            x = min(320,max(0,peak["x"]-160))
            y = min(768,max(0,(peak["y0"]+peak["y1"])//2-192))
            crops[m+"_"+k] = [peak["t"],x,y,320,384]
    if case.startswith("mug"):
        for t in (0, 5, 17, 24, 35, 39, 70, 120, 140):
            crops["steam_"+str(t)] = [t,160,120,320,408]
        for t in (24,120):
            crops["window_"+str(t)] = [t,0,0,272,1152]
    panels = {t:{} for t in FRAMES}
    details = {k:{} for k in crops}
    for m, path in paths.items():
        intro = Image.new("RGB",(6*320,6*408))
        labels = ImageDraw.Draw(intro)
        for t,frame in enumerate(frames(path)):
            img = Image.fromarray(frame)
            if t in panels:
                panels[t][m] = img
            for k,(n,x,y,w,h) in crops.items():
                if n==t:
                    details[k][m] = img.crop((x,y,x+w,y+h))
            if t<36:
                x,y = t%6*320,t//6*408
                box = (160,144,480,528) if case.startswith("mug") else (160,384,480,768)
                intro.paste(img.crop(box),(x,y+24))
                labels.text((x+6,y),f"{m}    {t:03}",font=LABEL,fill="white")
        intro.save(d/(m+"_intro.png"))
    for t,images in panels.items():
        panel(images,d/f"frame_{t:03}.png")
    for k,images in details.items():
        panel(images,d/f"crop_{k}.png")
    for k in THRESHOLD:
        panel({m:Image.open(d/(m+"_"+k+".png")) for m in methods}, d/f"heat_{k}.png")
    report = dict(order=methods, inputs={m:str(p) for m,p in paths.items()}, crops=crops,
                  files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(d.iterdir())})
    save(out/"review.json",report)
    print(case,report["files"]["compare_silent.mp4"])


if __name__=="__main__":
    build(sys.argv[1])
